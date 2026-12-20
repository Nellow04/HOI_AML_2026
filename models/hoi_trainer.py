"""Part 3 — HOI Training & Validation Engine (`HOINet`).

Keeps `train.py` slim (~100 lines) and conflict-free while Riccardo (Part 2) and
Francesco (Part 4) plug in their own trainers. Handles:
  - Optional pre-cached frozen ViT-H feature loading (`scripts/cache_vit_features.py`)
  - Disconnect-proof lightweight checkpoints (~50 MB: excludes frozen ViT-H & MANO)
  - AMP (`fp16`/`bf16`), gradient accumulation, gradient clipping, warmup + cosine LR
  - Validation strictly on `--split val` using `HOIMetricAccumulator` (Lab 4 hygiene)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.hoi_net import crop_meta_to_ray_rotmat
from models.mano_diff import rotmat_to_quat_torch
from utils.metrics import HOIMetricAccumulator

# Frozen submodules omitted from `.pth` checkpoints (saves ~2.5 GB per checkpoint on Drive)
_FROZEN_CKPT_PREFIXES = ("encoder.backbone.", "mano_layer.", "obj_rgb_encoder.backbone.")
_HAND_STAGE1_PREFIXES = ("encoder.", "hand_pose_head.", "hand_joints_head.", "hand_side_emb.")


class CachedFeatureDataset(Dataset):
    """Wraps `DexYCBHOIDataset` to attach pre-extracted frozen ViT-H features by `row_id`.

    When wrapping `DexYCBHOIDataset`, bypasses JPEG decoding & image transforms completely
    (since `HOINet` consumes `cached_vit_feat` directly), giving ~5-10x faster Colab epochs
    without modifying `data/dexycb_dataset.py`.
    """

    def __init__(self, base_dataset: Dataset, npz_path: Path | str, need_image: bool = False) -> None:
        self.base_dataset = base_dataset
        self.need_image = bool(need_image)
        with np.load(str(npz_path)) as data:
            self.features = np.array(data["features"])  # (N, 1280) float16
            row_ids = np.array(data["row_ids"], dtype=np.int64)
        self.row_to_idx = {int(rid): i for i, rid in enumerate(row_ids)}
        self._fast_dexycb = (not self.need_image) and all(
            hasattr(base_dataset, attr)
            for attr in ("records", "_get_intrinsics", "_get_betas", "dexycb_dir", "crops_dir", "img_w", "img_h", "canonical_right_hand")
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def _getitem_fast_dexycb(self, idx: int) -> Dict[str, Any]:
        import pandas as pd
        from data.transforms import build_crop_meta
        from utils.geometry import rotmat_to_quat_np

        ds = self.base_dataset
        row = ds.records.iloc[idx]
        rid = int(row["row_id"])
        if rid not in self.row_to_idx:
            raise KeyError(f"row_id={rid} missing from cached ViT features archive.")

        is_left = str(row["mano_side"]) == "left"
        flip_h = bool(ds.canonical_right_hand) and is_left
        K = ds._get_intrinsics(str(row["serial"]))
        betas = ds._get_betas(str(row["mano_calib"]))
        crop_meta = build_crop_meta(
            float(row["bbox_cx"]), float(row["bbox_cy"]), float(row["bbox_size"]),
            K, ds.img_w, ds.img_h, flipped=flip_h,
        )

        if ds.crops_dir is not None and "label_npz_rel_path" in row and pd.notna(row["label_npz_rel_path"]):
            label_path = ds.crops_dir / str(row["label_npz_rel_path"])
        else:
            label_path = ds.dexycb_dir / str(row["label_rel_path"])

        with np.load(str(label_path)) as labels:
            joint_3d = labels["joint_3d"].reshape(21, 3).astype(np.float32)
            joint_2d = labels["joint_2d"].reshape(21, 2).astype(np.float32)
            pose_m = labels["pose_m"].reshape(51).astype(np.float32)
            pose_y_all = labels["pose_y"]

        active_idx = int(row["ycb_grasp_ind"])
        pose_y_active = pose_y_all[active_idx].astype(np.float32) if pose_y_all.ndim == 3 else pose_y_all.astype(np.float32)
        obj_R, obj_t = pose_y_active[:, :3], pose_y_active[:, 3]
        obj_quat = rotmat_to_quat_np(obj_R, canonical_positive_w=True)

        hand_wrist = joint_3d[0]
        active_ycb_id = int(row["active_ycb_id"])
        return {
            "image": torch.empty(0),
            "cached_vit_feat": torch.from_numpy(self.features[self.row_to_idx[rid]].astype(np.float32)),
            "crop_meta": torch.from_numpy(crop_meta),
            "intrinsics": torch.from_numpy(K.copy()),
            "hand_joints_3d": torch.from_numpy(joint_3d),
            "hand_joints_3d_rel": torch.from_numpy((joint_3d - hand_wrist.reshape(1, 3)).astype(np.float32)),
            "hand_joints_2d": torch.from_numpy(joint_2d),
            "mano_pose": torch.from_numpy(pose_m[:48].copy()),
            "mano_trans": torch.from_numpy(pose_m[48:51].copy()),
            "mano_betas": torch.from_numpy(betas.copy()),
            "is_left_hand": torch.tensor(1 if is_left else 0, dtype=torch.long),
            "obj_id": torch.tensor(active_ycb_id, dtype=torch.long),
            "obj_class_idx": torch.tensor(active_ycb_id - 1, dtype=torch.long),
            "obj_rotmat": torch.from_numpy(obj_R.copy()),
            "obj_quat": torch.from_numpy(obj_quat),
            "obj_trans": torch.from_numpy(obj_t.copy()),
            "rel_trans": torch.from_numpy((obj_t - hand_wrist).astype(np.float32)),
            "row_id": torch.tensor(rid, dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._fast_dexycb:
            return self._getitem_fast_dexycb(idx)
        sample = self.base_dataset[idx]
        rid = int(sample["row_id"].item())
        if rid not in self.row_to_idx:
            raise KeyError(f"row_id={rid} missing from cached ViT features archive.")
        sample["cached_vit_feat"] = torch.from_numpy(self.features[self.row_to_idx[rid]].astype(np.float32))
        return sample


# ==============================================================================
# Lightweight Checkpoint Save / Resume (Disconnect-Proof for Google Colab)
# ==============================================================================

def extract_trainable_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Return CPU state_dict excluding frozen ViT-H backbone and frozen MANO weights."""
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith(_FROZEN_CKPT_PREFIXES)
    }


def save_hoi_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    best_metric: float,
    cfg: Dict[str, Any],
    val_metrics: Optional[Dict[str, float]] = None,
) -> None:
    """Atomically save trainable weights + full optimizer/scheduler/scaler state."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model_state_dict": extract_trainable_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "model_cfg": cfg.get("model", {}),
        "loss_cfg": cfg.get("loss", {}),
        "val_metrics": val_metrics or {},
    }
    # Google Drive FUSE creates duplicate files with identical names when
    # renaming `.tmp -> .pth` inside shared folders, causing DriveFS desyncs.
    # Overwriting in-place updates the single Drive file revision cleanly.
    if "/content/drive" in str(out_path).replace("\\", "/"):
        with out_path.open("wb") as f:
            torch.save(payload, f)
    else:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)


def load_hoi_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    map_location: torch.device | str = "cpu",
) -> Tuple[int, float]:
    """Restore trainable model weights and optional training state; returns `(start_epoch, best_metric)`."""
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    incomp = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if incomp.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {incomp.unexpected_keys}")
    bad_missing = [k for k in incomp.missing_keys if not k.startswith(_FROZEN_CKPT_PREFIXES)]
    if bad_missing:
        raise RuntimeError(f"Missing trainable checkpoint keys: {bad_missing}")

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return int(ckpt.get("epoch", 0)) + 1, float(ckpt.get("best_metric", float("inf")))


def init_hand_from_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    freeze_hand: bool = False,
    map_location: torch.device | str = "cpu",
) -> int:
    """Load Stage-1 encoder & hand-head weights into `HOINet` (and optionally freeze them)."""
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    hand_sd = {k: v for k, v in sd.items() if k.startswith(_HAND_STAGE1_PREFIXES) and not k.startswith(_FROZEN_CKPT_PREFIXES)}
    if not hand_sd:
        raise RuntimeError(f"No Stage-1 hand keys found in {path}")
    incomp = model.load_state_dict(hand_sd, strict=False)
    if incomp.unexpected_keys:
        raise RuntimeError(f"Unexpected Stage-1 hand keys: {incomp.unexpected_keys}")
    if freeze_hand and hasattr(model, "freeze_hand_modules"):
        model.freeze_hand_modules()
    return len(hand_sd)


# ==============================================================================
# Optimizer, Training Epoch, Validation Epoch & Main HOI Loop
# ==============================================================================

def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    total_epochs: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    tcfg = cfg.get("training", {})
    lr = float(tcfg.get("lr", 3.0e-4))
    min_lr = float(tcfg.get("min_lr", 1.0e-6))
    wd = float(tcfg.get("weight_decay", 1.0e-4))
    warmup = max(int(tcfg.get("warmup_epochs", 2)), 0)
    rgb_lr_mult = float(tcfg.get("obj_rgb_lr_mult", 0.35))

    head_params, rgb_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("obj_rgb_encoder."):
            rgb_params.append(p)
        else:
            head_params.append(p)
    if not head_params and not rgb_params:
        raise RuntimeError("No trainable parameters found in HOINet.")

    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    if rgb_params:
        param_groups.append({"params": rgb_params, "lr": lr * rgb_lr_mult})
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd)

    min_ratio = min_lr / max(lr, 1e-12)

    def _lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = min(max(epoch_idx - warmup, 0) / float(max(total_epochs - warmup, 1)), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def apply_gpu_inplane_aug(
    image: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    rot_deg: float = 0.0,
    scale_range: Tuple[float, float] = (1.0, 1.0),
    shift_frac: float = 0.0,
    p: float = 0.85,
    rotate_trans: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
    """Exact GPU-vectorized 3D-consistent in-plane rotation + scale/shift crop augmentation.

    Warps `image (B, 3, H, W)` around its center by random `(angle, scale, shift)` and applies
    the exact matching 3D rotation `R_aug = R_ray @ R_z(angle) @ R_ray^T` to the object pose
    targets (`obj_rotmat`, `obj_quat`, `rel_trans`, `obj_trans`).
    """
    s_lo, s_hi = float(scale_range[0]), float(scale_range[1])
    if rot_deg <= 0.0 and shift_frac <= 0.0 and abs(s_lo - 1.0) < 1e-6 and abs(s_hi - 1.0) < 1e-6:
        return image, batch, None

    bsz = image.shape[0]
    img_f = image.float()
    apply_mask = torch.rand(bsz, device=device) < float(p)
    if not bool(apply_mask.any()):
        return image, batch, None

    # Sample per-sample rotation angle (rad), zoom scale, and normalized shift
    max_rad = math.radians(max(float(rot_deg), 0.0))
    angles = (torch.rand(bsz, device=device) * 2.0 - 1.0) * max_rad
    angles = torch.where(apply_mask, angles, torch.zeros_like(angles))

    scales = torch.rand(bsz, device=device) * (s_hi - s_lo) + s_lo
    scales = torch.where(apply_mask, scales, torch.ones_like(scales))

    sf = max(float(shift_frac), 0.0)
    tx = (torch.rand(bsz, device=device) * 2.0 - 1.0) * sf
    ty = (torch.rand(bsz, device=device) * 2.0 - 1.0) * sf
    tx = torch.where(apply_mask, tx, torch.zeros_like(tx))
    ty = torch.where(apply_mask, ty, torch.zeros_like(ty))

    c = torch.cos(angles)
    s = torch.sin(angles)
    inv_s = 1.0 / scales.clamp(min=1e-4)

    # Inverse affine matrix (out -> in) matching forward 3D rotation R_z(+angle) in (+x right, +y down, +z forward)
    theta = torch.zeros(bsz, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = inv_s * c
    theta[:, 0, 1] = inv_s * s
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = -inv_s * s
    theta[:, 1, 1] = inv_s * c
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, img_f.size(), align_corners=False)
    warped = F.grid_sample(img_f, grid, mode="bilinear", padding_mode="zeros", align_corners=False).to(dtype=image.dtype)

    # Exact 3D rotation around the crop center ray: R_aug = R_ray @ R_z(angle) @ R_ray^T
    if max_rad <= 0.0:
        return warped, batch, None

    zeros = torch.zeros_like(c)
    ones = torch.ones_like(c)
    R_z = torch.stack(
        [
            torch.stack([c, -s, zeros], dim=-1),
            torch.stack([s, c, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )
    crop_meta = batch["crop_meta"].to(device=device, dtype=torch.float32)
    R_ray = crop_meta_to_ray_rotmat(crop_meta, bsz, device)
    R_aug = torch.bmm(torch.bmm(R_ray, R_z), R_ray.transpose(-1, -2))

    # Rotate object 3D GT targets consistently in a shallow batch copy
    aug_batch = dict(batch)
    gt_R = batch["obj_rotmat"].to(device=device, dtype=torch.float32)
    gt_R_aug = torch.bmm(R_aug, gt_R)
    gt_q_aug = rotmat_to_quat_torch(gt_R_aug, canonical_positive_w=True)
    aug_batch["obj_rotmat"] = gt_R_aug
    aug_batch["obj_quat"] = gt_q_aug

    if rotate_trans:
        gt_rel = batch["rel_trans"].to(device=device, dtype=torch.float32)
        gt_rel_aug = torch.bmm(R_aug, gt_rel.unsqueeze(-1)).squeeze(-1)
        gt_wrist = batch["hand_joints_3d"][:, 0].to(device=device, dtype=torch.float32)
        aug_batch["rel_trans"] = gt_rel_aug
        aug_batch["obj_trans"] = gt_wrist + gt_rel_aug
    return warped, aug_batch, R_aug


def _forward_batch(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    cached_feat_noise_std: float = 0.0,
    image_override: Optional[torch.Tensor] = None,
    aug_rotmat: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    cached = batch.get("cached_vit_feat")
    if image_override is not None:
        image = image_override
    else:
        raw_img = batch.get("image")
        has_img = raw_img is not None and raw_img.ndim == 4 and raw_img.numel() > 0
        image = raw_img.to(device, non_blocking=True) if has_img else None
    cached_t = cached.to(device, non_blocking=True) if cached is not None else None
    if cached_t is not None and model.training and cached_feat_noise_std > 0.0:
        feat_scale = cached_t.detach().float().std().clamp(min=1e-6)
        cached_t = cached_t + (cached_feat_noise_std * feat_scale) * torch.randn_like(cached_t)
    kw: Dict[str, Any] = dict(
        image=image,
        crop_meta=batch["crop_meta"].to(device, non_blocking=True),
        obj_class_idx=batch["obj_class_idx"].to(device, non_blocking=True),
        is_left_hand=batch["is_left_hand"].to(device, non_blocking=True),
        mano_betas=batch["mano_betas"].to(device, non_blocking=True),
        cached_vit_feat=cached_t,
    )
    if aug_rotmat is not None:
        kw["aug_rotmat"] = aug_rotmat
    return model(**kw)


def _step_optimizer(
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    params: list[torch.nn.Parameter],
    grad_clip_norm: float,
    use_fp16_scaler: bool,
) -> None:
    if use_fp16_scaler and scaler is not None:
        if grad_clip_norm > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    grad_accum_steps: int = 1,
    grad_clip_norm: float = 1.0,
    max_steps: Optional[int] = None,
    cached_feat_noise_std: float = 0.0,
    obj_aug_rot_deg: float = 0.0,
    obj_aug_scale_range: Tuple[float, float] = (1.0, 1.0),
    obj_aug_shift_frac: float = 0.0,
    obj_aug_p: float = 0.85,
    obj_aug_rotate_trans: bool = True,
) -> Dict[str, float]:
    """Run one training epoch with AMP, gradient accumulation, and clipping."""
    model.train()
    grad_accum = max(int(grad_accum_steps), 1)
    use_amp = amp_dtype is not None and device.type == "cuda"
    use_fp16_scaler = scaler is not None and use_amp and amp_dtype == torch.float16
    use_gpu_obj_aug = (
        obj_aug_rot_deg > 0.0
        or obj_aug_shift_frac > 0.0
        or abs(float(obj_aug_scale_range[0]) - 1.0) > 1e-6
        or abs(float(obj_aug_scale_range[1]) - 1.0) > 1e-6
    )

    optimizer.zero_grad(set_to_none=True)
    params = [p for p in model.parameters() if p.requires_grad]
    running: Dict[str, float] = {}
    num_batches = 0
    accum = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, batch in enumerate(pbar):
        if max_steps is not None and step >= max_steps:
            break

        img_override: Optional[torch.Tensor] = None
        aug_rotmat: Optional[torch.Tensor] = None
        eff_batch = batch
        if use_gpu_obj_aug:
            raw_img = batch.get("image")
            if raw_img is not None and raw_img.ndim == 4 and raw_img.numel() > 0:
                img_gpu = raw_img.to(device, non_blocking=True)
                img_override, eff_batch, aug_rotmat = apply_gpu_inplane_aug(
                    img_gpu,
                    batch,
                    device=device,
                    rot_deg=obj_aug_rot_deg,
                    scale_range=obj_aug_scale_range,
                    shift_frac=obj_aug_shift_frac,
                    p=obj_aug_p,
                    rotate_trans=obj_aug_rotate_trans,
                )

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            preds = _forward_batch(
                model,
                eff_batch,
                device,
                cached_feat_noise_std=cached_feat_noise_std,
                image_override=img_override,
                aug_rotmat=aug_rotmat,
            )
            total_loss, loss_dict = criterion(preds, eff_batch)
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Non-finite HOI training loss at step {step}: {loss_dict}")
            scaled = total_loss / float(grad_accum)

        if use_fp16_scaler and scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()

        accum += 1
        num_batches += 1
        for k, v in loss_dict.items():
            running[k] = running.get(k, 0.0) + v

        if accum == grad_accum:
            _step_optimizer(optimizer, scaler, params, grad_clip_norm, use_fp16_scaler)
            accum = 0
        pbar.set_postfix(loss=f"{loss_dict['total']:.4f}")

    if accum > 0:
        _step_optimizer(optimizer, scaler, params, grad_clip_norm, use_fp16_scaler)

    return {k: v / max(num_batches, 1) for k, v in running.items()}


@torch.no_grad()
def validate_hoi(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    ycb_cache: Any = None,
    compute_pd: bool = False,
    max_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate strictly on the Validation split using `HOIMetricAccumulator` (in mm)."""
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    acc = HOIMetricAccumulator()
    loss_sums: Dict[str, float] = {}
    num_batches = 0
    obj_bank_np = (
        criterion.obj_points_bank.detach().cpu().numpy()
        if getattr(criterion, "obj_points_bank", None) is not None
        else None
    )

    for step, batch in enumerate(tqdm(loader, desc="Val", leave=False)):
        if max_steps is not None and step >= max_steps:
            break

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            preds = _forward_batch(model, batch, device)
            _, loss_dict = criterion(preds, batch)

        num_batches += 1
        for k, v in loss_dict.items():
            loss_sums[k] = loss_sums.get(k, 0.0) + v

        gt_verts_np, pred_verts_np = None, None
        if getattr(model, "mano_layer", None) is not None and "hand_verts_3d" in preds:
            gt_v, _ = model.mano_layer(
                batch["mano_pose"].to(device),
                batch["mano_trans"].to(device),
                mano_betas=batch["mano_betas"].to(device),
                is_left_hand=batch["is_left_hand"].to(device),
            )
            gt_verts_np = gt_v.detach().cpu().numpy()
            pred_verts_np = preds["hand_verts_3d"].detach().cpu().numpy()

        pred_j = (
            preds["hand_joints_3d"].detach().cpu().numpy()
            if "hand_joints_3d" in preds
            else (preds["mano_trans"].unsqueeze(1) + preds["hand_joints_3d_rel"]).detach().cpu().numpy()
        )
        gt_j = batch["hand_joints_3d"].numpy()
        pR, pt = preds["obj_rotmat"].detach().cpu().numpy(), preds["obj_trans"].detach().cpu().numpy()
        gR, gt = batch["obj_rotmat"].numpy(), batch["obj_trans"].numpy()
        obj_ids = batch["obj_id"].numpy() if "obj_id" in batch else (batch["obj_class_idx"].numpy() + 1)

        for i in range(pred_j.shape[0]):
            if pred_verts_np is not None and gt_verts_np is not None:
                acc.update_hand(pred_verts_np[i], gt_verts_np[i], pred_j[i], gt_j[i], m_to_mm=True)

            ycb_id = int(obj_ids[i])
            pts = (
                ycb_cache.get_surface_points(ycb_id)
                if ycb_cache is not None
                else (obj_bank_np[max(0, min(ycb_id - 1, obj_bank_np.shape[0] - 1))] if obj_bank_np is not None else None)
            )
            obj_mesh = ycb_cache.get_mesh(ycb_id) if (ycb_cache is not None and compute_pd and pred_verts_np is not None) else None
            if pts is not None:
                acc.update_object(
                    pR[i], pt[i], gR[i], gt[i], pts, symmetric=False,
                    pred_hand_verts=pred_verts_np[i] if (compute_pd and pred_verts_np is not None) else None,
                    obj_mesh=obj_mesh, m_to_mm=True,
                )

    summary = acc.summarize()
    results = {f"loss_{k}": v / max(num_batches, 1) for k, v in loss_sums.items()}
    for m in ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ", "ADD", "PD"):
        val = summary.get(m, float("nan"))
        if not math.isnan(val):
            results[m.lower()] = float(val)
    if "mpvpe" in results and "add" in results:
        results["hoi_score"] = 0.5 * results["mpvpe"] + 0.5 * results["add"]
    return results


def run_hoi_training(
    cfg: Dict[str, Any],
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    output_dir: Path,
    resume_path: Optional[str] = None,
    epochs_override: Optional[int] = None,
    ckpt_prefix_override: Optional[str] = None,
    grad_accum_override: Optional[int] = None,
    ycb_cache: Any = None,
    wandb_run: Any = None,
    max_train_steps: Optional[int] = None,
    max_val_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full disconnect-proof HOI training loop with Drive checkpointing and W&B logging."""
    tcfg = cfg.get("training", {})
    hw = cfg.get("hardware", {})
    ckpt_cfg = cfg.get("checkpointing", {})

    total_epochs = int(epochs_override if epochs_override is not None else tcfg.get("epochs", 30))
    prefix = str(ckpt_prefix_override or tcfg.get("checkpoint_prefix", "hoi_best"))
    grad_accum = int(grad_accum_override if grad_accum_override is not None else hw.get("grad_accum_steps", 1))
    best_key = str(ckpt_cfg.get("keep_best_metric", "val/mpvpe")).replace("val/", "")
    eval_pd_every = int(tcfg.get("eval_pd_every", 5))
    cached_feat_noise_std = float(tcfg.get("cached_feat_noise_std", 0.0))
    obj_aug_rot_deg = float(tcfg.get("obj_aug_rot_deg", 0.0))
    sr = tcfg.get("obj_aug_scale_range", [1.0, 1.0])
    obj_aug_scale_range = (float(sr[0]), float(sr[1]))
    obj_aug_shift_frac = float(tcfg.get("obj_aug_shift_frac", 0.0))
    obj_aug_p = float(tcfg.get("obj_aug_p", 0.85))
    obj_aug_rotate_trans = not bool(cfg.get("model", {}).get("obj_trans_use_shared", False))

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, total_epochs=total_epochs)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    start_epoch, best_metric = 1, float("inf")
    if resume_path is not None:
        start_epoch, best_metric = load_hoi_checkpoint(
            resume_path, model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, map_location=device
        )
        print(f"[hoi_trainer] Resumed from {resume_path} -> epoch {start_epoch} (best {best_key}={best_metric:.3f})")

    last_path = output_dir / f"{prefix}_last.pth"
    best_path = output_dir / f"{prefix}.pth"
    history = []

    for epoch in range(start_epoch, total_epochs + 1):
        lr_now = float(optimizer.param_groups[0]["lr"])
        train_losses = train_one_epoch(
            model, criterion, train_loader, optimizer, scaler, device, amp_dtype,
            grad_accum_steps=grad_accum,
            grad_clip_norm=float(tcfg.get("grad_clip_norm", 1.0)),
            max_steps=max_train_steps,
            cached_feat_noise_std=cached_feat_noise_std,
            obj_aug_rot_deg=obj_aug_rot_deg,
            obj_aug_scale_range=obj_aug_scale_range,
            obj_aug_shift_frac=obj_aug_shift_frac,
            obj_aug_p=obj_aug_p,
            obj_aug_rotate_trans=obj_aug_rotate_trans,
        )
        scheduler.step()

        do_pd = eval_pd_every > 0 and (epoch % eval_pd_every == 0 or epoch == total_epochs)
        val_metrics = validate_hoi(
            model, criterion, val_loader, device, amp_dtype,
            ycb_cache=ycb_cache, compute_pd=do_pd, max_steps=max_val_steps,
        )

        cur_metric = val_metrics.get(best_key, val_metrics.get("loss_total", float("inf")))
        is_best = cur_metric < best_metric
        if is_best:
            best_metric = cur_metric

        if ckpt_cfg.get("save_every_epoch", True):
            save_hoi_checkpoint(last_path, model, optimizer, scheduler, scaler, epoch, best_metric, cfg, val_metrics)
        if is_best:
            save_hoi_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_metric, cfg, val_metrics)

        line = f"Epoch {epoch:02d}/{total_epochs:02d} | lr={lr_now:.2e} | train={train_losses.get('total', 0.0):.4f} | val={val_metrics.get('loss_total', 0.0):.4f}"
        for m in ("mpvpe", "mpjpe", "pav", "add", "pd"):
            if m in val_metrics:
                line += f" | {m.upper()}={val_metrics[m]:.2f}"
        print(line + ("  [*BEST*]" if is_best else ""))

        if wandb_run is not None:
            payload = {"epoch": epoch, "lr": lr_now}
            payload.update({f"train/{k}": v for k, v in train_losses.items()})
            payload.update({f"val/{k}": v for k, v in val_metrics.items()})
            wandb_run.log(payload, step=epoch)

        history.append({"epoch": epoch, "train": train_losses, "val": val_metrics})

    return {
        "best_metric": best_metric,
        "best_ckpt_path": str(best_path),
        "last_ckpt_path": str(last_path),
        "history": history,
    }


def _resolve_index_path(cfg: Dict[str, Any], cli_index: Optional[str], crops_dir: Optional[str]) -> Path:
    candidates = []
    if cli_index:
        candidates.append(Path(cli_index))
    env_crops = crops_dir or os.environ.get("DEXYCB_CROPS_DIR")
    if env_crops:
        candidates.append(Path(env_crops) / "valid_frames.parquet")
    candidates.append(cfg["resolved_paths"]["repo_root"] / "dataset" / "cache" / "valid_frames.parquet")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Could not find `valid_frames.parquet`. Pass `--index-path` or set `DEXYCB_CROPS_DIR`.")


def train_hoi_from_config(
    cfg: Dict[str, Any],
    args: Any,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    wandb_run: Any,
) -> Dict[str, Any]:
    """Assemble DexYCB datasets, `HOINet`, `HOIMultiTaskLoss`, and launch training."""
    from data.active_object import YCBModelCache
    from data.dexycb_dataset import DexYCBHOIDataset
    from models.hoi_net import build_hoi_model
    from models.losses import build_hoi_loss

    paths, ds_cfg, hw = cfg["resolved_paths"], cfg["dataset"], cfg["hardware"]
    index_path = _resolve_index_path(cfg, args.index_path, args.crops_dir)
    use_cached = bool(args.cached_features_dir)
    need_rgb_with_cache = bool(cfg.get("model", {}).get("use_obj_rgb_branch", False))
    canonical_right = bool(ds_cfg.get("canonical_right_hand", True))

    common_ds_kwargs = dict(
        index_path=index_path,
        dexycb_dir=paths["dexycb_dir"],
        calibration_dir=paths["calibration_dir"],
        crop_size=int(ds_cfg.get("crop_size", 256)),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        canonical_right_hand=canonical_right,
        crops_dir=args.crops_dir,
    )
    if use_cached and need_rgb_with_cache:
        # Fast photometric/erasing augs for ObjectRGBEncoder (skip slow CPU blur/sharpness & bbox jitter)
        raw_aug = ds_cfg.get("augmentation") or {}
        _skip_augs = {"crop_bbox_jitter", "gaussian_blur", "random_adjust_sharpness"}
        train_aug = {k: v for k, v in raw_aug.items() if k not in _skip_augs}
    elif use_cached:
        train_aug = None
    else:
        train_aug = ds_cfg.get("augmentation")

    train_ds: Dataset = DexYCBHOIDataset(split="train", aug_cfg=train_aug, **common_ds_kwargs)
    val_ds: Dataset = DexYCBHOIDataset(split="val", aug_cfg=None, **common_ds_kwargs)

    build_cfg = cfg
    if use_cached:
        cdir = Path(args.cached_features_dir)
        train_ds = CachedFeatureDataset(train_ds, cdir / "vit_pooled_train.npz", need_image=need_rgb_with_cache)
        val_ds = CachedFeatureDataset(val_ds, cdir / "vit_pooled_val.npz", need_image=need_rgb_with_cache)
        # Build HOINet without loading ViT-H weights during cached-feature training,
        # while keeping original `cfg["model"]["backbone_type"]` ("hamer") in saved checkpoints.
        build_cfg = dict(cfg)
        build_cfg["model"] = dict(cfg.get("model", {}), backbone_type="cached_only")
        mode_note = " + RGB crops for ObjectRGBEncoder" if need_rgb_with_cache else ""
        print(f"[hoi_trainer] Using pre-cached frozen ViT-H features from {cdir}{mode_note}")

    nw = int(hw.get("num_workers", 2))
    pin = bool(hw.get("pin_memory", True)) and device.type == "cuda"
    persist = bool(hw.get("persistent_workers", True)) and nw > 0
    bs_train = int(args.batch_size) if getattr(args, "batch_size", None) else int(hw["batch_size"])
    bs_eval = int(hw.get("eval_batch_size", bs_train))

    train_loader = DataLoader(train_ds, batch_size=bs_train, shuffle=True, num_workers=nw, pin_memory=pin, persistent_workers=persist, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs_eval, shuffle=False, num_workers=nw, pin_memory=pin, persistent_workers=persist, drop_last=False)

    model = build_hoi_model(build_cfg, device=device, attach_mano=True)
    init_hand_path = getattr(args, "init_hand_from", None)
    freeze_hand = bool(getattr(args, "freeze_hand", False))
    if init_hand_path and not args.resume:
        n_loaded = init_hand_from_checkpoint(init_hand_path, model, freeze_hand=freeze_hand, map_location=device)
        print(f"[hoi_trainer] Loaded {n_loaded} Stage-1 hand tensors from {init_hand_path} (freeze_hand={freeze_hand})")
    elif freeze_hand and hasattr(model, "freeze_hand_modules"):
        model.freeze_hand_modules()
        print("[hoi_trainer] Frozen Stage-1 hand modules for Stage-2 object refinement.")

    criterion = build_hoi_loss(cfg, device=device, mano_layer=model.mano_layer)
    ycb_cache = YCBModelCache(paths["models_dir"]) if paths["models_dir"].exists() else None

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[hoi_trainer] HOINet ready | trainable params={n_params:,} | train={len(train_ds)} | val={len(val_ds)}")

    return run_hoi_training(
        cfg=cfg, model=model, criterion=criterion, train_loader=train_loader, val_loader=val_loader,
        device=device, amp_dtype=amp_dtype, output_dir=paths["output_dir"], resume_path=args.resume,
        epochs_override=args.epochs, ckpt_prefix_override=getattr(args, "ckpt_prefix", None),
        grad_accum_override=getattr(args, "grad_accum_steps", None),
        ycb_cache=ycb_cache, wandb_run=wandb_run,
        max_train_steps=getattr(args, "max_train_batches", None),
        max_val_steps=getattr(args, "max_val_batches", None),
    )
