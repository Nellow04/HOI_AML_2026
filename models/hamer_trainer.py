"""Part 2B HaMeR Fine-Tuning Trainer on DexYCB (Colab T4 16 GB VRAM safe).

Implements:
  - `fp16` AMP + `GradScaler` + ViT gradient checkpointing + gradient accumulation
  - Configurable fine-tuning scope (`partial_vit` [default for T4], `decoder_only`, `full`)
  - Differentiable 3D/2D camera-space + root-relative DexYCB supervision (`HaMeRFineTuneLoss`)
  - Disconnect-proof atomic checkpointing (`hamer_ft_last.pth` & `hamer_ft_best.pth`) + `--resume`
  - Weights & Biases logging with automatic `p2_hamer_` run-name prefix and git commit tracking
  - Strict Lab 4 hygiene: trains on `train`, selects best checkpoint on `val`, NEVER touches `test`!
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from eval import (
    evaluate_hamer_loader,
    format_table1_markdown,
    reconstruct_gt_hand_batch,
    resolve_index_path,
)
from models.hamer_wrapper import HaMeRWrapper


# ==============================================================================
# Multi-Term Differentiable HaMeR Fine-Tuning Loss (Meters + Calibrated 2D)
# ==============================================================================

class HaMeRFineTuneLoss(nn.Module):
    """Supervises global & wrist-relative 3D hand joints/vertices, 2D projection, and MANO betas."""

    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        img_w: int = 640,
        img_h: int = 480,
    ) -> None:
        super().__init__()
        defaults = {
            "joints_3d_cam": 1.0,
            "joints_3d_rel": 2.0,
            "verts_3d_cam": 1.0,
            "verts_3d_rel": 2.0,
            "joints_2d": 0.5,
            "betas": 0.001,
        }
        if weights:
            for k, v in weights.items():
                defaults[str(k)] = float(v)
        self.weights = defaults
        self.img_w = float(img_w)
        self.img_h = float(img_h)

    def forward(
        self,
        pred_out: Mapping[str, Any],
        gt_verts: torch.Tensor,
        gt_joints_3d: torch.Tensor,
        gt_joints_2d: torch.Tensor,
        intrinsics: torch.Tensor,
        gt_betas: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_verts = pred_out["pred_hand_verts"].float()
        pred_joints = pred_out["pred_hand_joints"].float()
        pred_betas = pred_out["pred_mano_params"]["betas"].float()

        gt_v = gt_verts.to(device=pred_verts.device, dtype=torch.float32)
        gt_j = gt_joints_3d.to(device=pred_joints.device, dtype=torch.float32)
        gt_j2d = gt_joints_2d.to(device=pred_joints.device, dtype=torch.float32)
        K = intrinsics.to(device=pred_joints.device, dtype=torch.float32)
        gt_b = gt_betas.to(device=pred_betas.device, dtype=torch.float32)

        # 1) Global camera-space 3D losses (directly reduce MPVPE / MPJPE / AUC)
        loss_j3d_cam = F.smooth_l1_loss(pred_joints, gt_j, beta=0.01)
        loss_v3d_cam = F.smooth_l1_loss(pred_verts, gt_v, beta=0.01)

        # 2) Wrist-relative 3D losses (directly reduce RRJ / PAJ / RRV / PAV)
        pred_wrist = pred_joints[:, 0:1, :]
        gt_wrist = gt_j[:, 0:1, :]
        loss_j3d_rel = F.l1_loss(pred_joints - pred_wrist, gt_j - gt_wrist)
        loss_v3d_rel = F.l1_loss(pred_verts - pred_wrist, gt_v - gt_wrist)

        # 3) Calibrated full-image 2D reprojection loss (masked to valid in-bounds GT joints)
        z_safe = pred_joints[..., 2:3].clamp(min=0.05)
        uvw = torch.einsum("bij,bnj->bni", K, pred_joints)
        pred_uv = uvw[..., :2] / z_safe  # (B, 21, 2) pixels

        scale_wh = pred_uv.new_tensor([self.img_w, self.img_h]).view(1, 1, 2)
        pred_uv_norm = pred_uv / scale_wh
        gt_uv_norm = gt_j2d / scale_wh

        valid_2d = (
            torch.isfinite(gt_j2d[..., 0])
            & torch.isfinite(gt_j2d[..., 1])
            & (gt_j2d[..., 0] >= 0.0)
            & (gt_j2d[..., 0] < self.img_w)
            & (gt_j2d[..., 1] >= 0.0)
            & (gt_j2d[..., 1] < self.img_h)
        )
        if valid_2d.any():
            diff_2d = F.smooth_l1_loss(pred_uv_norm, gt_uv_norm, beta=0.02, reduction="none").mean(dim=-1)
            loss_j2d = diff_2d[valid_2d].mean()
        else:
            loss_j2d = pred_joints.new_tensor(0.0)

        # 4) Mild MANO shape regularization
        loss_betas = F.mse_loss(pred_betas, gt_b)

        w = self.weights
        total = (
            w["joints_3d_cam"] * loss_j3d_cam
            + w["joints_3d_rel"] * loss_j3d_rel
            + w["verts_3d_cam"] * loss_v3d_cam
            + w["verts_3d_rel"] * loss_v3d_rel
            + w["joints_2d"] * loss_j2d
            + w["betas"] * loss_betas
        )

        scalars = {
            "loss": float(total.detach().item()),
            "loss_joints_3d_cam": float(loss_j3d_cam.detach().item()),
            "loss_joints_3d_rel": float(loss_j3d_rel.detach().item()),
            "loss_verts_3d_cam": float(loss_v3d_cam.detach().item()),
            "loss_verts_3d_rel": float(loss_v3d_rel.detach().item()),
            "loss_joints_2d": float(loss_j2d.detach().item()),
            "loss_betas": float(loss_betas.detach().item()),
        }
        return total, scalars


# ==============================================================================
# Optimizer, Scheduler, Checkpointing & W&B Helpers
# ==============================================================================

def configure_hamer_trainable_scope(
    model: HaMeRWrapper,
    finetune_mode: str = "partial_vit",
    unfreeze_last_n_blocks: int = 4,
    gradient_checkpointing: bool = True,
    drop_path_rate: float | None = None,
) -> Tuple[int, int]:
    """Configure frozen/unfrozen ViT-H layers + activation checkpointing for T4 16 GB VRAM.

    Returns `(trainable_params, total_params)`.
    """
    mode = finetune_mode.lower()
    if mode == "decoder_only":
        model.set_backbone_frozen(True, unfreeze_last_n_blocks=0)
    elif mode == "partial_vit":
        model.set_backbone_frozen(True, unfreeze_last_n_blocks=max(1, int(unfreeze_last_n_blocks)))
    elif mode == "full":
        model.set_backbone_frozen(False, unfreeze_last_n_blocks=0)
    else:
        raise ValueError(f"Unknown finetune_mode '{finetune_mode}'. Choose from decoder_only, partial_vit, full.")

    for p in model.mano_head.parameters():
        p.requires_grad_(True)
    if model.mano is not None:
        for p in model.mano.parameters():
            p.requires_grad_(False)

    model.set_gradient_checkpointing(bool(gradient_checkpointing))
    if drop_path_rate is not None:
        model.set_drop_path_rate(float(drop_path_rate))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def build_hamer_optimizer(
    model: HaMeRWrapper,
    lr_head: float = 1e-4,
    lr_backbone: float = 1e-5,
    weight_decay: float = 1e-4,
) -> torch.optim.AdamW:
    """Build AdamW with differential LRs (head vs unfrozen ViT) and LayerNorm/bias WD exclusion."""
    no_decay_tokens = ("bias", "norm", "pos_embed", "pos_embedding")

    def _split_decay(named_params: Iterable[Tuple[str, nn.Parameter]]):
        decay, no_decay = [], []
        for name, param in named_params:
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or any(tok in name for tok in no_decay_tokens):
                no_decay.append(param)
            else:
                decay.append(param)
        return decay, no_decay

    head_decay, head_no_decay = _split_decay(model.mano_head.named_parameters())
    bb_decay, bb_no_decay = _split_decay(model.backbone.named_parameters())

    param_groups = []
    if head_decay:
        param_groups.append({"params": head_decay, "lr": float(lr_head), "weight_decay": float(weight_decay), "group": "head"})
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": float(lr_head), "weight_decay": 0.0, "group": "head_nd"})
    if bb_decay:
        param_groups.append({"params": bb_decay, "lr": float(lr_backbone), "weight_decay": float(weight_decay), "group": "backbone"})
    if bb_no_decay:
        param_groups.append({"params": bb_no_decay, "lr": float(lr_backbone), "weight_decay": 0.0, "group": "backbone_nd"})

    if not param_groups:
        raise RuntimeError("No trainable parameters found in HaMeRWrapper.")
    return torch.optim.AdamW(param_groups)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 1,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Epoch-level linear warmup + cosine decay scheduler."""
    total_e = max(int(total_epochs), 1)
    warm_e = max(min(int(warmup_epochs), total_e - 1), 0)
    min_r = float(min_lr_ratio)

    def _lr_lambda(epoch_idx: int) -> float:
        if warm_e > 0 and epoch_idx < warm_e:
            return float(epoch_idx + 1) / float(warm_e + 1)
        progress = float(epoch_idx - warm_e) / float(max(total_e - warm_e, 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def extract_hamer_trainable_state_dict(model: HaMeRWrapper) -> Dict[str, torch.Tensor]:
    """Export portable `backbone.*` and `mano_head.*` weights compatible with `HaMeRWrapper`."""
    sd: Dict[str, torch.Tensor] = {}
    for k, v in model.backbone.state_dict().items():
        sd[f"backbone.{k}"] = v.detach().cpu()
    for k, v in model.mano_head.state_dict().items():
        sd[f"mano_head.{k}"] = v.detach().cpu()
    return sd


def save_hamer_checkpoint(
    path: Path | str,
    model: HaMeRWrapper,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_metric: float,
    best_metric_name: str,
    val_metrics: Mapping[str, float] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a disconnect-proof Part 2B checkpoint (`last.pth` or `best.pth`)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(dst.suffix + ".tmp")

    payload: Dict[str, Any] = {
        "model_state_dict": extract_hamer_trainable_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metric": float(best_metric),
        "best_metric_name": str(best_metric_name),
        "val_metrics": dict(val_metrics) if val_metrics is not None else {},
    }
    if extra_meta:
        payload["meta"] = dict(extra_meta)

    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(dst))
    return dst


def load_hamer_resume_checkpoint(
    resume_path: Path | str,
    model: HaMeRWrapper,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
) -> Tuple[int, int, float]:
    """Restore model, optimizer, scheduler, and AMP scaler state from a saved `last.pth`."""
    p = Path(resume_path)
    if not p.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")

    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    model.load_weights_from_state_dict(sd, strict=True)

    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    start_epoch = int(ckpt.get("epoch", -1)) + 1
    global_step = int(ckpt.get("global_step", 0))
    best_metric = float(ckpt.get("best_metric", float("inf")))
    return start_epoch, global_step, best_metric


def ensure_p2_wandb_run_name(run_name: str | None, finetune_mode: str, seed: int) -> str:
    """Enforce Track 2 W&B naming prefix `p2_hamer_`."""
    prefix = "p2_hamer_"
    if run_name:
        return run_name if run_name.startswith(prefix) else f"{prefix}{run_name}"
    return f"{prefix}{finetune_mode}_s{seed}"


def _get_git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


# ==============================================================================
# Core Epoch & Full Fine-Tuning Loop (Unit-Testable on Synthetic DataLoaders)
# ==============================================================================

def train_one_epoch_hamer(
    model: HaMeRWrapper,
    train_loader: DataLoader,
    gt_mano_layer: Any,
    criterion: HaMeRFineTuneLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    epoch: int,
    global_step: int,
    grad_accum_steps: int = 1,
    grad_clip_norm: float = 1.0,
    log_every_steps: int = 50,
    max_batches: int | None = None,
    wandb_run: Any = None,
) -> Tuple[Dict[str, float], int]:
    """Run one fine-tuning epoch with AMP, gradient accumulation, and grad clipping."""
    model.train()
    accum = max(int(grad_accum_steps), 1)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer.zero_grad(set_to_none=True)
    running: Dict[str, float] = {}
    num_steps_epoch = 0

    total_batches = min(len(train_loader), max_batches) if max_batches else len(train_loader)
    pbar = tqdm(enumerate(train_loader), total=total_batches, desc=f"Train Epoch {epoch + 1}")

    for batch_idx, batch in pbar:
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        crop_meta = batch["crop_meta"].to(device, non_blocking=True)
        intrinsics = batch["intrinsics"].to(device, non_blocking=True)
        is_left = batch["is_left_hand"].to(device, non_blocking=True)
        gt_joints_3d = batch["hand_joints_3d"].to(device, non_blocking=True)
        gt_joints_2d = batch["hand_joints_2d"].to(device, non_blocking=True)
        gt_betas = batch["mano_betas"].to(device, non_blocking=True)

        gt_verts_np, _ = reconstruct_gt_hand_batch(
            gt_mano_layer,
            batch["mano_pose"],
            batch["mano_trans"],
            batch["mano_betas"],
            batch["is_left_hand"],
        )
        gt_verts = torch.from_numpy(gt_verts_np).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred_out = model.predict_hand(images, crop_meta, intrinsics, is_left)
            loss, scalars = criterion(
                pred_out=pred_out,
                gt_verts=gt_verts,
                gt_joints_3d=gt_joints_3d,
                gt_joints_2d=gt_joints_2d,
                intrinsics=intrinsics,
                gt_betas=gt_betas,
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss detected at epoch={epoch}, step={batch_idx}: {scalars}")

        scaled_loss = loss / float(accum)
        scaler.scale(scaled_loss).backward()

        is_last = (batch_idx + 1) >= total_batches
        if ((batch_idx + 1) % accum == 0) or is_last:
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if wandb_run is not None and log_every_steps > 0 and (global_step % log_every_steps == 0):
                log_payload = {f"train/{k}": v for k, v in scalars.items()}
                log_payload["train/lr_head"] = float(optimizer.param_groups[0]["lr"])
                bb_groups = [g for g in optimizer.param_groups if str(g.get("group", "")).startswith("backbone")]
                if bb_groups:
                    log_payload["train/lr_backbone"] = float(bb_groups[0]["lr"])
                wandb_run.log(log_payload, step=global_step)

        for k, v in scalars.items():
            running[k] = running.get(k, 0.0) + v
        num_steps_epoch += 1
        pbar.set_postfix(loss=f"{scalars['loss']:.4f}", j3d=f"{scalars['loss_joints_3d_cam']*1000:.1f}mm")

    avg = {k: (v / max(num_steps_epoch, 1)) for k, v in running.items()}
    return avg, global_step


def run_hamer_training_loop(
    model: HaMeRWrapper,
    train_loader: DataLoader,
    val_loader: DataLoader,
    gt_mano_layer: Any,
    output_dir: Path | str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    epochs: int = 10,
    finetune_mode: str = "partial_vit",
    unfreeze_last_n_blocks: int = 4,
    gradient_checkpointing: bool = True,
    drop_path_rate: float | None = None,
    lr_head: float = 1e-4,
    lr_backbone: float = 1e-5,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 1,
    min_lr_ratio: float = 0.05,
    grad_accum_steps: int = 2,
    grad_clip_norm: float = 1.0,
    loss_weights: Mapping[str, float] | None = None,
    img_w: int = 640,
    img_h: int = 480,
    ckpt_prefix: str = "hamer_ft",
    keep_best_metric: str = "val/mpvpe",
    resume_path: Path | str | None = None,
    log_every_steps: int = 50,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    wandb_run: Any = None,
) -> Dict[str, Any]:
    """Execute the full Part 2B fine-tuning lifecycle with Drive checkpointing & resume."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = out_dir / f"{ckpt_prefix}_last.pth"
    best_ckpt_path = out_dir / f"{ckpt_prefix}_best.pth"

    trainable, total = configure_hamer_trainable_scope(
        model,
        finetune_mode=finetune_mode,
        unfreeze_last_n_blocks=unfreeze_last_n_blocks,
        gradient_checkpointing=gradient_checkpointing,
        drop_path_rate=drop_path_rate,
    )
    print(
        f"[hamer_trainer] finetune_mode={finetune_mode} | unfreeze_last_n_blocks={unfreeze_last_n_blocks} | "
        f"grad_ckpt={gradient_checkpointing} | drop_path_rate={drop_path_rate} | "
        f"trainable={trainable / 1e6:.2f}M / {total / 1e6:.2f}M params"
    )

    criterion = HaMeRFineTuneLoss(weights=loss_weights, img_w=img_w, img_h=img_h)
    optimizer = build_hamer_optimizer(model, lr_head=lr_head, lr_backbone=lr_backbone, weight_decay=weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=min_lr_ratio
    )
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    start_epoch = 0
    global_step = 0
    best_metric = float("inf")
    if resume_path:
        start_epoch, global_step, best_metric = load_hamer_resume_checkpoint(
            resume_path, model, optimizer, scheduler, scaler
        )
        print(
            f"[hamer_trainer] Resumed from {resume_path} -> starting at epoch {start_epoch + 1}/{epochs} "
            f"(global_step={global_step}, best {keep_best_metric}={best_metric:.3f})"
        )

    if wandb_run is not None:
        wandb_run.config.update(
            {
                "git_commit": _get_git_commit_hash(),
                "hamer_finetune_mode": finetune_mode,
                "hamer_unfreeze_last_n_blocks": unfreeze_last_n_blocks,
                "hamer_gradient_checkpointing": gradient_checkpointing,
                "hamer_drop_path_rate": drop_path_rate,
                "hamer_trainable_params": trainable,
                "hamer_total_params": total,
            },
            allow_val_change=True,
        )

    metric_key_map = {
        "val/mpvpe": "MPVPE",
        "val/mpjpe": "MPJPE",
        "val/rrv": "RRV",
        "val/rrj": "RRJ",
        "val/pav": "PAV",
        "val/paj": "PAJ",
    }
    target_val_key = metric_key_map.get(keep_best_metric.lower(), "MPVPE")
    history = []

    for epoch in range(start_epoch, int(epochs)):
        train_stats, global_step = train_one_epoch_hamer(
            model=model,
            train_loader=train_loader,
            gt_mano_layer=gt_mano_layer,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_dtype=amp_dtype,
            epoch=epoch,
            global_step=global_step,
            grad_accum_steps=grad_accum_steps,
            grad_clip_norm=grad_clip_norm,
            log_every_steps=log_every_steps,
            max_batches=max_train_batches,
            wandb_run=wandb_run,
        )

        val_metrics, _ = evaluate_hamer_loader(
            model=model,
            loader=val_loader,
            gt_mano_layer=gt_mano_layer,
            device=device,
            amp_dtype=amp_dtype,
            collect_preds=False,
            max_batches=max_val_batches,
            desc=f"Val Epoch {epoch + 1}",
        )

        scheduler.step()

        cur_val = float(val_metrics.get(target_val_key, float("inf")))
        is_best = np.isfinite(cur_val) and (cur_val < best_metric)
        if is_best:
            best_metric = cur_val

        extra_meta = {
            "finetune_mode": finetune_mode,
            "unfreeze_last_n_blocks": unfreeze_last_n_blocks,
            "git_commit": _get_git_commit_hash(),
        }
        save_hamer_checkpoint(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best_metric=best_metric,
            best_metric_name=keep_best_metric,
            val_metrics=val_metrics,
            extra_meta=extra_meta,
        )
        if is_best:
            save_hamer_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                best_metric_name=keep_best_metric,
                val_metrics=val_metrics,
                extra_meta=extra_meta,
            )

        row_md = format_table1_markdown([{"model": f"HaMeR (ep {epoch + 1})", **val_metrics}])
        print(
            f"\n[Epoch {epoch + 1}/{epochs}] train_loss={train_stats['loss']:.4f} | "
            f"{keep_best_metric}={cur_val:.2f} mm (best={best_metric:.2f} mm{' *NEW BEST*' if is_best else ''})\n"
            f"{row_md}\n"
        )

        if wandb_run is not None:
            wb_epoch = {
                "epoch": epoch + 1,
                **{f"train_epoch/{k}": v for k, v in train_stats.items()},
                "val/mpvpe": val_metrics["MPVPE"],
                "val/rrv": val_metrics["RRV"],
                "val/pav": val_metrics["PAV"],
                "val/aucv": val_metrics["AUCV"],
                "val/mpjpe": val_metrics["MPJPE"],
                "val/rrj": val_metrics["RRJ"],
                "val/paj": val_metrics["PAJ"],
                "val/aucj": val_metrics["AUCJ"],
                "val/best_metric": best_metric,
            }
            wandb_run.log(wb_epoch, step=global_step)

        history.append({"epoch": epoch + 1, "train": train_stats, "val": val_metrics, "is_best": is_best})

    return {
        "best_metric": best_metric,
        "best_ckpt_path": str(best_ckpt_path),
        "last_ckpt_path": str(last_ckpt_path),
        "history": history,
    }


# ==============================================================================
# High-Level Entrypoint Called by `train.py --task hamer`
# ==============================================================================

def train_hamer_from_config(
    cfg: Dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    resume: str | None = None,
    index_path: str | None = None,
    finetune_mode: str | None = None,
    unfreeze_last_n_blocks: int | None = None,
    drop_path_rate: float | None = None,
    ckpt_prefix: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    lr_head: float | None = None,
    lr_backbone: float | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    wandb_run: Any = None,
) -> Dict[str, Any]:
    """Build DexYCB train/val loaders, instantiate HaMeRWrapper, and run Part 2B fine-tuning."""
    from data.dexycb_dataset import DexYCBHOIDataset
    from utils.mano_utils import DexYCBManoLayer

    paths = cfg["resolved_paths"]
    ds_cfg = cfg["dataset"]
    hw = cfg["hardware"]
    hamer_cfg = cfg.get("hamer", {})
    tr_cfg = cfg.get("training", {})
    ckpt_cfg = cfg.get("checkpointing", {})

    resolved_index = resolve_index_path(cfg, explicit_path=index_path)

    # Strictly train + val only (Lab 4 hygiene: NEVER touch test during training!)
    train_bs = int(batch_size or tr_cfg.get("batch_size") or hw["batch_size"])
    val_bs = int(hw.get("eval_batch_size", hw["batch_size"]))
    num_workers = int(hw.get("num_workers", 2))
    pin_mem = bool(hw.get("pin_memory", True)) and device.type == "cuda"
    persist = bool(hw.get("persistent_workers", True)) and num_workers > 0

    train_ds = DexYCBHOIDataset(
        index_path=resolved_index,
        split="train",
        dexycb_dir=paths["dexycb_dir"],
        calibration_dir=paths["calibration_dir"],
        crop_size=int(ds_cfg.get("crop_size", 256)),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        canonical_right_hand=True,  # Required for HaMeR
        aug_cfg=ds_cfg.get("augmentation"),
    )
    val_ds = DexYCBHOIDataset(
        index_path=resolved_index,
        split="val",
        dexycb_dir=paths["dexycb_dir"],
        calibration_dir=paths["calibration_dir"],
        crop_size=int(ds_cfg.get("crop_size", 256)),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        canonical_right_hand=True,
        aug_cfg=None,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
        drop_last=False,
    )

    ft_mode = str(finetune_mode or hamer_cfg.get("finetune_mode", "partial_vit"))
    n_unfreeze = int(
        unfreeze_last_n_blocks
        if unfreeze_last_n_blocks is not None
        else hamer_cfg.get("unfreeze_last_n_blocks", 4)
    )
    grad_ckpt = bool(hamer_cfg.get("gradient_checkpointing", True))
    resolved_dpr = (
        float(drop_path_rate)
        if drop_path_rate is not None
        else (
            float(hamer_cfg["finetune_drop_path_rate"])
            if hamer_cfg.get("finetune_drop_path_rate") is not None
            else None
        )
    )
    resolved_prefix = str(ckpt_prefix or tr_cfg.get("ckpt_prefix", "hamer_ft"))

    # Load pretrained HaMeR weights as initialization (or infer exact arch from `resume` checkpoint)
    model = HaMeRWrapper(
        ckpt_dir=paths["hamer_ckpt_dir"],
        mano_dir=paths["mano_dir"],
        device=device,
        freeze_backbone=(ft_mode == "decoder_only"),
        checkpoint_path=resume,
        load_weights=True,
        gradient_checkpointing=grad_ckpt,
        strict_load=bool(hamer_cfg.get("strict_load", True)),
    )
    gt_mano = DexYCBManoLayer(mano_dir=paths["mano_dir"], device=device)

    print(
        f"[hamer_trainer] DexYCB train={len(train_ds)} frames (bs={train_bs}), "
        f"val={len(val_ds)} frames (bs={val_bs}) | output_dir={paths['output_dir']}"
    )

    return run_hamer_training_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        gt_mano_layer=gt_mano,
        output_dir=paths["output_dir"],
        device=device,
        amp_dtype=amp_dtype,
        epochs=int(epochs or tr_cfg.get("epochs", 10)),
        finetune_mode=ft_mode,
        unfreeze_last_n_blocks=n_unfreeze,
        gradient_checkpointing=grad_ckpt,
        drop_path_rate=resolved_dpr,
        lr_head=float(lr_head or tr_cfg.get("lr_head", 1e-4)),
        lr_backbone=float(lr_backbone or tr_cfg.get("lr_backbone", 1e-5)),
        weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
        warmup_epochs=int(tr_cfg.get("warmup_epochs", 1)),
        min_lr_ratio=float(tr_cfg.get("min_lr_ratio", 0.05)),
        grad_accum_steps=int(grad_accum_steps or tr_cfg.get("grad_accum_steps") or hw.get("grad_accum_steps", 1)),
        grad_clip_norm=float(tr_cfg.get("grad_clip_norm", 1.0)),
        loss_weights=tr_cfg.get("loss_weights"),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        ckpt_prefix=resolved_prefix,
        keep_best_metric=str(ckpt_cfg.get("keep_best_metric", "val/mpvpe")),
        resume_path=resume,
        log_every_steps=int(tr_cfg.get("log_every_steps", 50)),
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
        wandb_run=wandb_run,
    )
