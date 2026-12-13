"""Part 4 — ContactNet training: class-imbalance ablation + Val threshold sweep (Track 4).

Standalone entrypoint (does not touch Track 3's `train.py`):

    python -m models.contact_trainer --config configs/contact_net.yaml --profile colab_t4 \
        --hoi-checkpoint /content/drive/MyDrive/HOI_AML_2026/checkpoints/hoi_mvp.pth \
        --loss-type weighted_bce --run-name wbce

`train_contact(cfg, args)` can also be called from `train.py --task contact` with the same args.

Design notes
------------
* The HOINet is frozen, so with augmentation disabled its features are deterministic. With
  `contact.cache_features: true` (default) we run the frozen HOINet ONCE over Train + Val, cache
  `shared_feat (N, 512)`, `geo_feat (N, 7 + P)`, `obj_class_idx` and `contact_mask (N, 778)`,
  and train the head for many epochs in seconds -> every ablation row of Table 3 is cheap.
  `cache_features: false` trains on online-augmented images (ViT-H forward at every step).
* Model selection and the threshold tau sweep are done on `val` only; `test` is refused here
  (Lab 4 hygiene — the single final test evaluation is `eval.py --task contact --split test`).
* Checkpoints store only the contact head (`ContactNet.trainable_state_dict()`), plus optimizer,
  scheduler, AMP scaler and epoch for `--resume`.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from models.contact_net import (
    ContactLoss,
    ContactNet,
    build_contact_loss,
    build_contact_model,
    compute_pos_weight_from_masks,
)
from utils.metrics import compute_contact_metrics

W_AND_B_PREFIX = "p4_contact_"
DEFAULT_THRESHOLDS: Tuple[float, ...] = tuple(round(0.1 + 0.05 * i, 2) for i in range(17))  # 0.10 .. 0.90


# ==============================================================================
# Threshold sweep (Val only)
# ==============================================================================

def sweep_contact_thresholds(
    probs: np.ndarray,
    gt: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    select_metric: str = "f1",
) -> Dict[str, Any]:
    """Evaluate Precision / Recall / F1 / IoU for every tau and return the best one.

    Metrics are micro-averaged over all (frame, vertex) pairs, exactly like `eval.py`.
    """
    if select_metric not in {"f1", "iou"}:
        raise ValueError(f"select_metric must be 'f1' or 'iou', got '{select_metric}'")
    rows: List[Dict[str, float]] = []
    for tau in thresholds:
        m = compute_contact_metrics(probs, gt, threshold=float(tau))
        rows.append({"threshold": float(tau), **m})
    best = max(rows, key=lambda r: (r[select_metric], -abs(r["threshold"] - 0.5)))
    return {"per_threshold": rows, "best": dict(best), "select_metric": select_metric}


# ==============================================================================
# Feature cache (frozen HOINet run once)
# ==============================================================================

class ContactFeatureDataset(Dataset):
    """In-memory dataset of cached frozen-HOINet features (one dict per frame)."""

    def __init__(self, cache: Mapping[str, torch.Tensor]) -> None:
        self.cache = {k: v for k, v in cache.items() if isinstance(v, torch.Tensor)}
        lengths = {k: v.shape[0] for k, v in self.cache.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Inconsistent cache lengths: {lengths}")
        self.n = next(iter(lengths.values()))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.cache.items()}


@torch.no_grad()
def build_feature_cache(
    model: ContactNet,
    loader: Iterable[Mapping[str, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
    with_geo: bool = True,
) -> Dict[str, torch.Tensor]:
    """Run the frozen HOINet once over `loader` and stack features + targets on CPU."""
    model.eval()
    chunks: Dict[str, List[torch.Tensor]] = {}
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        crop_meta = batch["crop_meta"].to(device, non_blocking=True)
        obj_idx = batch["obj_class_idx"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            side = batch["is_left_hand"].to(device) if "is_left_hand" in batch else None
            feats = model.extract_features(image, crop_meta, obj_idx, need_geo=with_geo, is_left_hand=side)
        entry = {
            "shared_feat": feats["shared_feat"].float().cpu(),
            "obj_class_idx": batch["obj_class_idx"].long().cpu(),
            "contact_mask": batch["contact_mask"].to(torch.uint8).cpu(),
        }
        if "geo_feat" in feats:
            entry["geo_feat"] = feats["geo_feat"].float().cpu()
        if "row_id" in batch:
            entry["row_id"] = batch["row_id"].long().cpu()
        for k, v in entry.items():
            chunks.setdefault(k, []).append(v)
    if not chunks:
        raise RuntimeError("Feature cache is empty (no batches).")
    return {k: torch.cat(v, dim=0) for k, v in chunks.items()}


# ==============================================================================
# Forward / epoch helpers (work on image batches OR cached-feature batches)
# ==============================================================================

def _forward_contact_batch(model: ContactNet, batch: Mapping[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    obj_idx = batch["obj_class_idx"].to(device, non_blocking=True) if "obj_class_idx" in batch else None
    if "shared_feat" in batch:
        geo = batch["geo_feat"].to(device, non_blocking=True) if "geo_feat" in batch else None
        return model.forward_from_features(batch["shared_feat"].to(device, non_blocking=True), obj_idx, geo)
    image = batch["image"].to(device, non_blocking=True)
    crop_meta = batch["crop_meta"].to(device, non_blocking=True)
    side = batch["is_left_hand"].to(device, non_blocking=True) if "is_left_hand" in batch else None
    return model(image, crop_meta, obj_idx, is_left_hand=side)["contact_logits"]


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int = 1, min_lr_ratio: float = 0.05
) -> torch.optim.lr_scheduler.LambdaLR:
    total_e = max(int(total_epochs), 1)
    warm_e = max(min(int(warmup_epochs), total_e - 1), 0)

    def _lr_lambda(epoch_idx: int) -> float:
        if warm_e > 0 and epoch_idx < warm_e:
            return float(epoch_idx + 1) / float(warm_e + 1)
        progress = min(max(float(epoch_idx - warm_e) / float(max(total_e - warm_e, 1)), 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def train_one_epoch_contact(
    model: ContactNet,
    loader: Iterable[Mapping[str, torch.Tensor]],
    criterion: ContactLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    grad_clip_norm: float | None = 1.0,
    max_batches: int | None = None,
    wandb_run: Any = None,
    global_step: int = 0,
    log_every_steps: int = 50,
) -> Tuple[Dict[str, float], int]:
    model.train()  # HOINet stays in eval() thanks to ContactNet.train override
    sums: Dict[str, float] = {}
    n_batches = 0
    params = model.trainable_parameters()
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        target = batch["contact_mask"].to(device, non_blocking=True).float()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = _forward_contact_batch(model, batch, device)
        loss, comps = criterion(logits, target)  # fp32 outside autocast
        scaler.scale(loss).backward()
        if grad_clip_norm:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, float(grad_clip_norm))
        scaler.step(optimizer)
        scaler.update()

        global_step += 1
        n_batches += 1
        sums["loss"] = sums.get("loss", 0.0) + float(loss.detach())
        for k, v in comps.items():
            sums[k] = sums.get(k, 0.0) + v
        if wandb_run is not None and log_every_steps > 0 and global_step % log_every_steps == 0:
            wandb_run.log({"train/loss_step": float(loss.detach()), "lr": optimizer.param_groups[0]["lr"]}, step=global_step)
    return {k: v / max(n_batches, 1) for k, v in sums.items()}, global_step


@torch.no_grad()
def evaluate_contact_split(
    model: ContactNet,
    loader: Iterable[Mapping[str, torch.Tensor]],
    criterion: ContactLoss | None,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    select_metric: str = "f1",
    max_batches: int | None = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Val loss + metrics at tau=0.5 + full tau sweep. Returns (summary, probs, gt)."""
    model.eval()
    probs_l: List[np.ndarray] = []
    gt_l: List[np.ndarray] = []
    loss_sum, n = 0.0, 0
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        target = batch["contact_mask"].to(device, non_blocking=True).float()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = _forward_contact_batch(model, batch, device)
        if criterion is not None:
            loss, _ = criterion(logits, target)
            loss_sum += float(loss)
            n += 1
        probs_l.append(torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32))
        gt_l.append(target.cpu().numpy().astype(np.uint8))
    probs = np.concatenate(probs_l, axis=0)
    gt = np.concatenate(gt_l, axis=0)
    sweep = sweep_contact_thresholds(probs, gt, thresholds, select_metric=select_metric)
    at05 = compute_contact_metrics(probs, gt, threshold=0.5)
    best = sweep["best"]
    summary: Dict[str, Any] = {
        "loss": loss_sum / max(n, 1) if criterion is not None else float("nan"),
        **{f"{k}@0.5": v for k, v in at05.items()},
        "best_threshold": best["threshold"],
        **{f"{k}_best": best[k] for k in ("precision", "recall", "f1", "iou")},
        "pred_pos_ratio@best": float((probs >= best["threshold"]).mean()),
        "gt_pos_ratio": float(gt.mean()),
        "sweep": sweep["per_threshold"],
        "num_samples": int(probs.shape[0]),
    }
    return summary, probs, gt


# ==============================================================================
# Checkpointing (head-only, atomic, disconnect-proof)
# ==============================================================================

def save_contact_checkpoint(
    path: Path | str,
    model: ContactNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_metric: float,
    best_threshold: float,
    val_metrics: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    payload = {
        "model_state_dict": model.trainable_state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metric": float(best_metric),
        "best_threshold": float(best_threshold),
        "val_metrics": {k: v for k, v in (val_metrics or {}).items() if k != "sweep"},
        "val_sweep": list((val_metrics or {}).get("sweep", [])),
        "meta": dict(meta or {}),
    }
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(dst))
    return dst


def load_contact_resume_checkpoint(
    path: Path | str,
    model: ContactNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
) -> Tuple[int, int, float, float]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    scaler.load_state_dict(ckpt["scaler_state_dict"])
    return (
        int(ckpt.get("epoch", -1)) + 1,
        int(ckpt.get("global_step", 0)),
        float(ckpt.get("best_metric", -1.0)),
        float(ckpt.get("best_threshold", 0.5)),
    )


# ==============================================================================
# Full loop (unit-testable on dummy loaders)
# ==============================================================================

def run_contact_training_loop(
    model: ContactNet,
    train_loader: Iterable[Mapping[str, torch.Tensor]],
    val_loader: Iterable[Mapping[str, torch.Tensor]],
    criterion: ContactLoss,
    device: torch.device,
    ckpt_dir: Path | str,
    *,
    amp_dtype: torch.dtype | None = None,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 1,
    min_lr_ratio: float = 0.05,
    grad_clip_norm: float | None = 1.0,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    select_metric: str = "f1",
    resume: str | Path | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    log_every_steps: int = 50,
    wandb_run: Any = None,
    meta: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    model.to(device)
    params = model.trainable_parameters()
    if not params:
        raise RuntimeError("ContactNet has no trainable parameters.")
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    scheduler = build_warmup_cosine_scheduler(optimizer, epochs, warmup_epochs, min_lr_ratio)
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    ckpt_dir = Path(ckpt_dir)
    last_path, best_path = ckpt_dir / "contact_last.pth", ckpt_dir / "contact_best.pth"
    start_epoch, global_step, best_metric, best_tau = 0, 0, -1.0, 0.5
    if resume:
        start_epoch, global_step, best_metric, best_tau = load_contact_resume_checkpoint(
            resume, model, optimizer, scheduler, scaler
        )
        if verbose:
            print(f"[contact] Resumed from {resume} at epoch {start_epoch} (best {select_metric}={best_metric:.4f})")

    history: List[Dict[str, Any]] = []
    val_summary: Dict[str, Any] = {}
    for epoch in range(start_epoch, int(epochs)):
        train_stats, global_step = train_one_epoch_contact(
            model, train_loader, criterion, optimizer, scaler, device, amp_dtype,
            grad_clip_norm=grad_clip_norm, max_batches=max_train_batches,
            wandb_run=wandb_run, global_step=global_step, log_every_steps=log_every_steps,
        )
        scheduler.step()
        val_summary, _, _ = evaluate_contact_split(
            model, val_loader, criterion, device, amp_dtype,
            thresholds=thresholds, select_metric=select_metric, max_batches=max_val_batches,
        )
        score = float(val_summary[f"{select_metric}_best"])
        is_best = score > best_metric
        if is_best:
            best_metric, best_tau = score, float(val_summary["best_threshold"])

        ckpt_kwargs = dict(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch,
            global_step=global_step, best_metric=best_metric, best_threshold=best_tau,
            val_metrics=val_summary, meta=meta,
        )
        save_contact_checkpoint(last_path, **ckpt_kwargs)
        if is_best:
            save_contact_checkpoint(best_path, **ckpt_kwargs)

        row = {"epoch": epoch, **{f"train/{k}": v for k, v in train_stats.items()},
               **{f"val/{k}": v for k, v in val_summary.items() if k != "sweep"}}
        history.append(row)
        if verbose:
            print(
                f"[contact] ep {epoch + 1}/{epochs} | train_loss={train_stats.get('loss', float('nan')):.4f} | "
                f"val_loss={val_summary['loss']:.4f} | F1@0.5={val_summary['f1@0.5']:.4f} | "
                f"best tau={val_summary['best_threshold']:.2f}: P={val_summary['precision_best']:.4f} "
                f"R={val_summary['recall_best']:.4f} F1={val_summary['f1_best']:.4f} IoU={val_summary['iou_best']:.4f}"
                + (" *" if is_best else "")
            )
        if wandb_run is not None:
            log = {**row, "lr": optimizer.param_groups[0]["lr"], "val/best_so_far": best_metric}
            try:
                import wandb

                sweep_rows = [[r["threshold"], r["precision"], r["recall"], r["f1"], r["iou"]] for r in val_summary["sweep"]]
                log["val/tau_sweep"] = wandb.Table(columns=["tau", "precision", "recall", "f1", "iou"], data=sweep_rows)
            except Exception:
                pass
            wandb_run.log(log, step=global_step)

    return {
        "best_metric": best_metric,
        "best_threshold": best_tau,
        "select_metric": select_metric,
        "last_ckpt_path": str(last_path),
        "best_ckpt_path": str(best_path),
        "history": history,
        "final_val": val_summary,
    }


# ==============================================================================
# Config-driven entrypoint
# ==============================================================================

def ensure_p4_wandb_run_name(run_name: str | None, contact_cfg: Mapping[str, Any], seed: int) -> str:
    if run_name:
        return run_name if run_name.startswith(W_AND_B_PREFIX) else f"{W_AND_B_PREFIX}{run_name}"
    parts = [str(contact_cfg.get("loss_type", "bce"))]
    if str(contact_cfg.get("loss_type")) == "weighted_bce":
        parts.append(str(contact_cfg.get("loss", {}).get("pos_weight_mode", "scalar")))
    if contact_cfg.get("use_obj_embedding"):
        parts.append("emb")
    if contact_cfg.get("use_rel_pose"):
        parts.append("relpose")
    return f"{W_AND_B_PREFIX}{'_'.join(parts)}_s{seed}"


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _apply_cli_overrides(cfg: Dict[str, Any], args: Any) -> Dict[str, Any]:
    c = cfg.setdefault("contact", {})
    t = c.setdefault("training", {})
    g = lambda name: getattr(args, name, None)  # noqa: E731
    if g("hoi_checkpoint"):
        c["hoi_checkpoint"] = g("hoi_checkpoint")
    if g("loss_type"):
        c["loss_type"] = g("loss_type")
    if g("pos_weight_mode"):
        c.setdefault("loss", {})["pos_weight_mode"] = g("pos_weight_mode")
    if g("use_obj_embedding") is not None:
        c["use_obj_embedding"] = bool(g("use_obj_embedding"))
    if g("use_rel_pose") is not None:
        c["use_rel_pose"] = bool(g("use_rel_pose"))
    if g("no_cache"):
        c["cache_features"] = False
    for name in ("epochs", "batch_size", "lr"):
        if g(name) is not None:
            t[name] = g(name)
    return cfg


def feature_cache_tag(
    hoi_ckpt: str | Path | None,
    index_path: str | Path | None,
    contact_maps_path: str | Path | None,
    canonical_right_hand: bool,
    max_batches: int | None,
) -> str:
    """Cache file stem: HOINet name + mtime (an overwritten hoi_mvp.pth never reuses stale features),
    plus a short hash of the data sources, hand canonicalization and smoke-test batch cap."""
    import hashlib

    base = f"{Path(str(hoi_ckpt)).stem}_{int(Path(str(hoi_ckpt)).stat().st_mtime)}" if hoi_ckpt else "untrained_hoi"
    key = "|".join(str(x) for x in (index_path, contact_maps_path, bool(canonical_right_hand), max_batches))
    smoke = f"_smoke{int(max_batches)}" if max_batches else ""
    return f"{base}_{hashlib.sha1(key.encode()).hexdigest()[:8]}{smoke}"


def _resolve_pos_weight(contact_cfg: Mapping[str, Any], train_masks: torch.Tensor | None) -> float | torch.Tensor | None:
    if contact_cfg.get("loss_type") != "weighted_bce":
        return None
    loss_cfg = contact_cfg.get("loss", {})
    mode = str(loss_cfg.get("pos_weight_mode", "scalar"))
    pw = loss_cfg.get("pos_weight", "auto")
    if mode == "scalar" and isinstance(pw, (int, float)):
        return float(pw)
    if train_masks is None:
        if mode == "per_vertex":
            raise ValueError("pos_weight_mode=per_vertex needs Train contact masks (enable cache_features).")
        return None  # -> build_contact_loss falls back to (1 - prior) / prior
    return compute_pos_weight_from_masks(train_masks, mode=mode, max_weight=float(loss_cfg.get("pos_weight_max", 50.0)))


def train_contact(cfg: Dict[str, Any], args: Any) -> Dict[str, Any]:
    """Build data + frozen HOINet + ContactNet from config and run the Part 4 training loop.

    `args` is any namespace exposing (all optional): resume, index_path, contact_maps_path,
    hoi_checkpoint, loss_type, pos_weight_mode, use_obj_embedding, use_rel_pose, no_cache,
    epochs, batch_size, lr, run_name, no_wandb, wandb_offline, split, max_train_batches,
    max_val_batches.
    """
    split = getattr(args, "split", None) or "val"
    if split != "val":
        raise ValueError("ContactNet tuning uses --split val only. Run the final test ONCE via eval.py (Lab 4).")

    from data.dexycb_dataset import DexYCBHOIDataset
    from eval import resolve_contact_maps_path, resolve_index_path
    from utils.seed import get_amp_dtype, get_device, init_wandb, set_seed

    cfg = _apply_cli_overrides(cfg, args)
    contact_cfg = cfg["contact"]
    tr_cfg = contact_cfg.get("training", {})
    paths, ds_cfg, hw = cfg["resolved_paths"], cfg["dataset"], cfg["hardware"]

    seed = int(cfg.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device()
    amp_dtype = get_amp_dtype(hw["precision"], device)

    hoi_ckpt = contact_cfg.get("hoi_checkpoint")
    if hoi_ckpt and not Path(str(hoi_ckpt)).exists():
        raise FileNotFoundError(f"HOINet checkpoint not found: {hoi_ckpt} (pass --hoi-checkpoint or $HOI_CHECKPOINT)")

    index_path = resolve_index_path(cfg, explicit_path=getattr(args, "index_path", None))
    cm_path = resolve_contact_maps_path(cfg, explicit_path=getattr(args, "contact_maps_path", None), index_path=index_path)
    if cm_path is None:
        raise FileNotFoundError("contact_maps.npz not found (pass --contact-maps-path).")

    use_cache = bool(contact_cfg.get("cache_features", True))
    canonical = bool(ds_cfg.get("canonical_right_hand", False))  # must match the frozen HOINet

    def _ds(split_name: str, augment: bool) -> DexYCBHOIDataset:
        return DexYCBHOIDataset(
            index_path=index_path, split=split_name, dexycb_dir=paths["dexycb_dir"],
            calibration_dir=paths["calibration_dir"], crop_size=int(ds_cfg.get("crop_size", 256)),
            img_w=int(ds_cfg.get("image_width", 640)), img_h=int(ds_cfg.get("image_height", 480)),
            canonical_right_hand=canonical, aug_cfg=ds_cfg.get("augmentation") if augment else None,
            contact_maps_path=cm_path,
        )

    num_workers = int(hw.get("num_workers", 2))
    loader_kw = dict(num_workers=num_workers, pin_memory=bool(hw.get("pin_memory", True)) and device.type == "cuda",
                     persistent_workers=bool(hw.get("persistent_workers", True)) and num_workers > 0)
    eval_bs = int(hw.get("eval_batch_size", hw["batch_size"]))

    model = build_contact_model(cfg, device=device)
    run_name = ensure_p4_wandb_run_name(getattr(args, "run_name", None), contact_cfg, seed)
    max_tr, max_va = getattr(args, "max_train_batches", None), getattr(args, "max_val_batches", None)

    train_masks: torch.Tensor | None = None
    if use_cache:
        cache_dir = Path(contact_cfg.get("feature_cache_dir") or (Path(paths["output_dir"]) / "contact" / "feature_cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        caches = {}
        for split_name, cap in (("train", max_tr), ("val", max_va)):
            cpath = cache_dir / f"{feature_cache_tag(hoi_ckpt, index_path, cm_path, canonical, cap)}_{split_name}.pt"
            if cpath.exists():
                caches[split_name] = torch.load(str(cpath), map_location="cpu", weights_only=False)
                print(f"[contact] Loaded feature cache {cpath}")
            else:
                loader = DataLoader(_ds(split_name, augment=False), batch_size=eval_bs, shuffle=False, **loader_kw)
                print(f"[contact] Caching frozen HOINet features for '{split_name}' ({len(loader.dataset)} frames)...")
                caches[split_name] = build_feature_cache(model, loader, device, amp_dtype, max_batches=cap)
                torch.save(caches[split_name], str(cpath))
        train_masks = caches["train"]["contact_mask"]
        bs = int(tr_cfg.get("batch_size", 256))
        train_loader = DataLoader(ContactFeatureDataset(caches["train"]), batch_size=bs, shuffle=True, drop_last=False)
        val_loader = DataLoader(ContactFeatureDataset(caches["val"]), batch_size=max(bs, eval_bs), shuffle=False)
        max_tr = max_va = None  # caps already applied while caching
    else:
        img_bs = int(getattr(args, "batch_size", None) or hw["batch_size"])
        train_loader = DataLoader(_ds("train", augment=True), batch_size=img_bs, shuffle=True,
                                  drop_last=True, **loader_kw)
        val_loader = DataLoader(_ds("val", augment=False), batch_size=eval_bs, shuffle=False, **loader_kw)

    criterion = build_contact_loss(contact_cfg, pos_weight=_resolve_pos_weight(contact_cfg, train_masks))
    if criterion.loss_type == "weighted_bce":
        pw = criterion.pos_weight
        print(f"[contact] pos_weight: shape={tuple(pw.shape)} mean={float(pw.float().mean()):.3f}")

    ckpt_dir = Path(paths["output_dir"]) / str(contact_cfg.get("ckpt_subdir", "contact")) / run_name
    meta = {
        "run_name": run_name, "git_commit": _git_hash(), "hoi_checkpoint": str(hoi_ckpt),
        "hoi_checkpoint_mtime": int(Path(str(hoi_ckpt)).stat().st_mtime) if hoi_ckpt else None,
        "contact_cfg": {k: v for k, v in contact_cfg.items()}, "seed": seed,
    }
    run = init_wandb(cfg, run_name=run_name, enabled=not getattr(args, "no_wandb", False),
                     offline=bool(getattr(args, "wandb_offline", False)))
    try:
        if run is not None:
            run.config.update({"contact_meta": meta}, allow_val_change=True)
        result = run_contact_training_loop(
            model, train_loader, val_loader, criterion, device, ckpt_dir,
            amp_dtype=amp_dtype,
            epochs=int(tr_cfg.get("epochs", 30)),
            lr=float(tr_cfg.get("lr", 1e-3)),
            weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
            warmup_epochs=int(tr_cfg.get("warmup_epochs", 1)),
            min_lr_ratio=float(tr_cfg.get("min_lr_ratio", 0.05)),
            grad_clip_norm=tr_cfg.get("grad_clip_norm", 1.0),
            thresholds=[float(t) for t in contact_cfg.get("threshold_sweep", DEFAULT_THRESHOLDS)],
            select_metric=str(contact_cfg.get("select_metric", "f1")),
            resume=getattr(args, "resume", None),
            max_train_batches=max_tr,
            max_val_batches=max_va,
            log_every_steps=int(tr_cfg.get("log_every_steps", 50)),
            wandb_run=run,
            meta=meta,
        )
        if run is not None:
            run.summary.update({"best_metric": result["best_metric"], "best_threshold": result["best_threshold"]})
    finally:
        if run is not None:
            run.finish()
    print(
        f"[contact] Done | best val {result['select_metric']}={result['best_metric']:.4f} @ tau="
        f"{result['best_threshold']:.2f} | best ckpt: {result['best_ckpt_path']}"
    )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ContactNet (Part 4) on a frozen HOINet.")
    p.add_argument("--config", default="configs/contact_net.yaml")
    p.add_argument("--profile", default=None)
    p.add_argument("--resume", default=None, help="contact_last.pth to resume after a Colab disconnect.")
    p.add_argument("--hoi-checkpoint", default=None, help="Frozen HOINet weights (hoi_mvp.pth / hoi_best.pth).")
    p.add_argument("--index-path", default=None)
    p.add_argument("--contact-maps-path", default=None)
    p.add_argument("--split", default="val", choices=["val"], help="Model selection split (val only).")
    p.add_argument("--loss-type", default=None, choices=["bce", "weighted_bce", "focal_dice"])
    p.add_argument("--pos-weight-mode", default=None, choices=["scalar", "per_vertex"])
    p.add_argument("--use-obj-embedding", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-rel-pose", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--no-cache", action="store_true", help="Train on augmented images instead of cached features.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    from utils.config import load_config

    args = parse_args(argv)
    cfg = load_config(args.config, profile=args.profile)
    train_contact(cfg, args)


if __name__ == "__main__":
    main()
