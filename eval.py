"""Unified evaluation entrypoint (Lab 3 & Lab 4 structure — Colab-first, hardware-agnostic).

Supports all 4 project evaluation tasks across Tables 1, 2, and 3:
  - `--task hamer_pretrained`: Pretrained HaMeR benchmark (Table 1 Row 1 & Table 2 Row 1)
  - `--task hamer`:            DexYCB fine-tuned HaMeR benchmark (Table 1 Row 2)
  - `--task hoi`:              Joint Hand-Object pose model (Table 2, lazy-imported)
  - `--task contact`:          ContactNet extension (Table 3, lazy-imported)

Exports `--save-preds <path.npz>` matching the exact contract of `scripts/render_qualitative.py`:
  `row_ids`, `pred_hand_verts`, `pred_hand_joints`, `pred_obj_rotmat`, `pred_obj_trans`,
  `mpjpe`, `mpvpe`, `add`, `pd`.

Remember Lab 4 best practice: tune strictly on `--split val`; run `--split test` ONLY ONCE at the end!

Usage examples:
    python eval.py --task hamer_pretrained --config configs/hamer_eval.yaml --split val --profile colab_t4
    python eval.py --task hamer --config configs/hamer_eval.yaml --checkpoint checkpoints/hamer_ft_best.pth --split val
    python eval.py --task hoi --checkpoint checkpoints/hoi_best.pth --split val --save-preds outputs/hoi_val_preds.npz
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.geometry import YCB_SYMMETRIC_IDS, quat_to_rotmat_np
from utils.metrics import HOIMetricAccumulator, compute_contact_metrics

# Reference Baseline row from Project PDF Table 2 (minimum target metrics for Part 3)
TABLE2_BASELINE_ROW: Dict[str, Any] = {
    "model": "Baseline",
    "MPVPE": 72.82,
    "RRV": 64.51,
    "PAV": 8.80,
    "AUCV": 0.17,
    "MPJPE": 57.62,
    "RRJ": 21.20,
    "PAJ": 11.02,
    "AUCJ": 0.11,
    "ADD": 96.90,
    "PD": 2.42,
}


# ==============================================================================
# Path Resolution & GT MANO Reconstruction Helpers
# ==============================================================================

def resolve_index_path(cfg: Mapping[str, Any], explicit_path: str | Path | None = None) -> Path:
    """Resolve `valid_frames.parquet` from CLI flag, config, env vars, or standard Colab paths."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    ds_index = cfg.get("dataset", {}).get("index_path")
    if ds_index:
        candidates.append(Path(str(ds_index)))

    env_crops = os.environ.get("DEXYCB_CROPS_DIR")
    if env_crops:
        candidates.append(Path(env_crops) / "valid_frames.parquet")

    paths = cfg.get("resolved_paths", {})
    dexycb_dir = paths.get("dexycb_dir")
    if dexycb_dir is not None:
        dexycb_p = Path(dexycb_dir)
        candidates.extend(
            [
                dexycb_p / "valid_frames.parquet",
                dexycb_p.parent / "cache" / "valid_frames.parquet",
                dexycb_p.parent / "crops_pack" / "valid_frames.parquet",
            ]
        )

    candidates.extend(
        [
            Path("/content/data/crops_pack/valid_frames.parquet"),
            Path("/content/drive/MyDrive/HOI_AML_2026/preprocessed/valid_frames.parquet"),
            REPO_ROOT / "dataset" / "cache" / "valid_frames.parquet",
        ]
    )

    for cand in candidates:
        if cand.exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not locate `valid_frames.parquet`. Pass `--index-path <path>` or set "
        "`DEXYCB_CROPS_DIR` / `DEXYCB_INDEX_PATH`. Searched:\n  - " + searched
    )


def resolve_contact_maps_path(
    cfg: Mapping[str, Any],
    explicit_path: str | Path | None = None,
    index_path: Path | None = None,
) -> Optional[Path]:
    """Locate optional `contact_maps.npz` (required for `--task contact`)."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    ds_cm = cfg.get("dataset", {}).get("contact_maps_path")
    if ds_cm:
        candidates.append(Path(str(ds_cm)))

    env_crops = os.environ.get("DEXYCB_CROPS_DIR")
    if env_crops:
        candidates.append(Path(env_crops) / "contact_maps.npz")

    if index_path is not None:
        candidates.append(index_path.parent / "contact_maps.npz")

    paths = cfg.get("resolved_paths", {})
    dexycb_dir = paths.get("dexycb_dir")
    if dexycb_dir is not None:
        candidates.append(Path(dexycb_dir).parent / "cache" / "contact_maps.npz")

    candidates.append(Path("/content/drive/MyDrive/HOI_AML_2026/preprocessed/contact_maps.npz"))

    for cand in candidates:
        if cand.exists():
            return cand
    return None


def reconstruct_gt_hand_batch(
    gt_mano_layer: Any,
    mano_pose: torch.Tensor,
    mano_trans: torch.Tensor,
    mano_betas: torch.Tensor,
    is_left_hand: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct GT MANO vertices `(B, 778, 3)` and 21 joints `(B, 21, 3)` (meters) for mixed R/L batches."""
    pose_51 = torch.cat([mano_pose.float(), mano_trans.float()], dim=-1)  # (B, 51)
    betas_f = mano_betas.float()
    is_left_np = is_left_hand.detach().cpu().numpy().reshape(-1).astype(bool)
    B = pose_51.shape[0]

    verts_out = np.empty((B, 778, 3), dtype=np.float32)
    joints_out = np.empty((B, 21, 3), dtype=np.float32)

    for side, mask in (("right", ~is_left_np), ("left", is_left_np)):
        idxs = np.nonzero(mask)[0]
        if idxs.size == 0:
            continue
        idx_t = torch.from_numpy(idxs).long()
        v_sub, j_sub = gt_mano_layer.forward_dexycb_pose(pose_51[idx_t], betas_f[idx_t], side=side)
        verts_out[idxs] = v_sub
        joints_out[idxs] = j_sub

    return verts_out, joints_out


# ==============================================================================
# Markdown & LaTeX Table Formatters (Tables 1, 2, and 3)
# ==============================================================================

def _fmt(val: Any, decimals: int = 2) -> str:
    if val is None:
        return "NA"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(f):
        return "NA"
    return f"{f:.{decimals}f}"


def format_table1_markdown(rows: List[Mapping[str, Any]]) -> str:
    """Format Table 1 (HaMeR Performance Comparison) as a GitHub-flavored Markdown table."""
    header = (
        "| Model | MPVPE [mm] ↓ | RRV [mm] ↓ | PAV [mm] ↓ | AUCV (0-50 mm) ↑ | "
        "MPJPE [mm] ↓ | RRJ [mm] ↓ | PAJ [mm] ↓ | AUCJ (0-50 mm) ↑ |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['model']} | {_fmt(r.get('MPVPE'))} | {_fmt(r.get('RRV'))} | {_fmt(r.get('PAV'))} | "
            f"{_fmt(r.get('AUCV'))} | {_fmt(r.get('MPJPE'))} | {_fmt(r.get('RRJ'))} | "
            f"{_fmt(r.get('PAJ'))} | {_fmt(r.get('AUCJ'))} |"
        )
    return "\n".join(lines)


def format_table1_latex(rows: List[Mapping[str, Any]], caption: str = "HaMeR performance comparison.") -> str:
    """Format Table 1 as a booktabs LaTeX table ready for the project report."""
    body = []
    for r in rows:
        body.append(
            f"{r['model']} & {_fmt(r.get('MPVPE'))} & {_fmt(r.get('RRV'))} & {_fmt(r.get('PAV'))} & "
            f"{_fmt(r.get('AUCV'))} & {_fmt(r.get('MPJPE'))} & {_fmt(r.get('RRJ'))} & "
            f"{_fmt(r.get('PAJ'))} & {_fmt(r.get('AUCJ'))} \\\\"
        )
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            "\\label{tab:hamer_comparison}",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{MPVPE} & \\textbf{RRV} & \\textbf{PAV} & \\textbf{AUCV} & "
            "\\textbf{MPJPE} & \\textbf{RRJ} & \\textbf{PAJ} & \\textbf{AUCJ} \\\\",
            " & [mm] & [mm] & [mm] & (0--50 mm) & [mm] & [mm] & [mm] & (0--50 mm) \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )


def format_table2_markdown(rows: List[Mapping[str, Any]]) -> str:
    """Format Table 2 (HOI Performance Comparison across all 10 metrics) as Markdown."""
    header = (
        "| Model | MPVPE [mm] ↓ | RRV [mm] ↓ | PAV [mm] ↓ | AUCV (0-50 mm) ↑ | "
        "MPJPE [mm] ↓ | RRJ [mm] ↓ | PAJ [mm] ↓ | AUCJ (0-50 mm) ↑ | ADD [mm] ↓ | PD [mm] ↓ |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['model']} | {_fmt(r.get('MPVPE'))} | {_fmt(r.get('RRV'))} | {_fmt(r.get('PAV'))} | "
            f"{_fmt(r.get('AUCV'))} | {_fmt(r.get('MPJPE'))} | {_fmt(r.get('RRJ'))} | "
            f"{_fmt(r.get('PAJ'))} | {_fmt(r.get('AUCJ'))} | {_fmt(r.get('ADD'))} | {_fmt(r.get('PD'))} |"
        )
    return "\n".join(lines)


def format_table2_latex(
    rows: List[Mapping[str, Any]],
    caption: str = "Performance comparison across different models and evaluation metrics.",
) -> str:
    """Format Table 2 as a booktabs LaTeX table."""
    body = []
    for r in rows:
        body.append(
            f"{r['model']} & {_fmt(r.get('MPVPE'))} & {_fmt(r.get('RRV'))} & {_fmt(r.get('PAV'))} & "
            f"{_fmt(r.get('AUCV'))} & {_fmt(r.get('MPJPE'))} & {_fmt(r.get('RRJ'))} & "
            f"{_fmt(r.get('PAJ'))} & {_fmt(r.get('AUCJ'))} & {_fmt(r.get('ADD'))} & {_fmt(r.get('PD'))} \\\\"
        )
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            "\\label{tab:hoi_comparison}",
            "\\begin{tabular}{lcccccccccc}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{MPVPE} & \\textbf{RRV} & \\textbf{PAV} & \\textbf{AUCV} & "
            "\\textbf{MPJPE} & \\textbf{RRJ} & \\textbf{PAJ} & \\textbf{AUCJ} & \\textbf{ADD} & \\textbf{PD} \\\\",
            " & [mm] & [mm] & [mm] & (0--50 mm) & [mm] & [mm] & [mm] & (0--50 mm) & [mm] & [mm] \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )


def format_table3_markdown(rows: List[Mapping[str, Any]]) -> str:
    """Format Table 3 (ContactNet classification & segmentation metrics) as Markdown."""
    header = "| Model | Precision ↑ | Recall ↑ | F1-Score ↑ | IoU ↑ |"
    sep = "| :--- | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['model']} | {_fmt(r.get('precision'), 4)} | {_fmt(r.get('recall'), 4)} | "
            f"{_fmt(r.get('f1'), 4)} | {_fmt(r.get('iou'), 4)} |"
        )
    return "\n".join(lines)


def format_table3_latex(
    rows: List[Mapping[str, Any]],
    caption: str = "Performance evaluation across classification and segmentation metrics.",
) -> str:
    """Format Table 3 as a booktabs LaTeX table."""
    body = []
    for r in rows:
        body.append(
            f"{r['model']} & {_fmt(r.get('precision'), 4)} & {_fmt(r.get('recall'), 4)} & "
            f"{_fmt(r.get('f1'), 4)} & {_fmt(r.get('iou'), 4)} \\\\"
        )
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            "\\label{tab:contact_comparison}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-Score} & \\textbf{IoU} \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )


# ==============================================================================
# Prediction Saving Contract (Exact Match with `scripts/render_qualitative.py`)
# ==============================================================================

def save_qualitative_predictions(
    out_path: Path | str,
    row_ids: np.ndarray,
    pred_hand_verts: np.ndarray,
    pred_hand_joints: np.ndarray,
    pred_obj_rotmat: np.ndarray,
    pred_obj_trans: np.ndarray,
    mpjpe: np.ndarray,
    mpvpe: np.ndarray,
    add: np.ndarray,
    pd: np.ndarray,
) -> Path:
    """Save `.npz` predictions with the exact keys expected by `scripts/render_qualitative.py`."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(dst),
        row_ids=np.asarray(row_ids, dtype=np.int64),
        pred_hand_verts=np.asarray(pred_hand_verts, dtype=np.float32),
        pred_hand_joints=np.asarray(pred_hand_joints, dtype=np.float32),
        pred_obj_rotmat=np.asarray(pred_obj_rotmat, dtype=np.float32),
        pred_obj_trans=np.asarray(pred_obj_trans, dtype=np.float32),
        mpjpe=np.asarray(mpjpe, dtype=np.float32),
        mpvpe=np.asarray(mpvpe, dtype=np.float32),
        add=np.asarray(add, dtype=np.float32),
        pd=np.asarray(pd, dtype=np.float32),
    )
    return dst


# ==============================================================================
# Core Evaluation Loops
# ==============================================================================

def _accumulate_hand_diagnostics(
    acc: HOIMetricAccumulator,
    is_left_flags: List[int],
    wrist_abs_errs_mm: List[np.ndarray],
) -> Dict[str, float]:
    """Compute report-ready error breakdown: wrist |dx|, |dy|, |dz| (depth) & right vs. left hands."""
    diag: Dict[str, float] = {}
    if wrist_abs_errs_mm:
        xyz = np.stack(wrist_abs_errs_mm, axis=0)  # (N, 3) mm
        diag["wrist_err_x_mm"] = float(xyz[:, 0].mean())
        diag["wrist_err_y_mm"] = float(xyz[:, 1].mean())
        diag["wrist_err_z_mm"] = float(xyz[:, 2].mean())
        diag["wrist_err_norm_mm"] = float(np.linalg.norm(xyz, axis=-1).mean())
    else:
        for k in ("wrist_err_x_mm", "wrist_err_y_mm", "wrist_err_z_mm", "wrist_err_norm_mm"):
            diag[k] = float("nan")

    flags = np.asarray(is_left_flags, dtype=np.int64)
    mpvpe_arr = np.asarray(acc.mpvpe, dtype=np.float64)
    mpjpe_arr = np.asarray(acc.mpjpe, dtype=np.float64)
    rrj_arr = np.asarray(acc.rrj, dtype=np.float64)
    paj_arr = np.asarray(acc.paj, dtype=np.float64)

    for side_name, side_val in (("right", 0), ("left", 1)):
        mask = flags == side_val
        cnt = int(mask.sum())
        diag[f"num_{side_name}"] = float(cnt)
        if cnt > 0:
            diag[f"mpvpe_{side_name}"] = float(mpvpe_arr[mask].mean())
            diag[f"mpjpe_{side_name}"] = float(mpjpe_arr[mask].mean())
            diag[f"rrj_{side_name}"] = float(rrj_arr[mask].mean())
            diag[f"paj_{side_name}"] = float(paj_arr[mask].mean())
        else:
            for m in ("mpvpe", "mpjpe", "rrj", "paj"):
                diag[f"{m}_{side_name}"] = float("nan")
    return diag


def format_hand_diagnostics_summary(summary: Mapping[str, float]) -> str:
    """Format a compact report-ready summary of wrist XYZ depth error and right-vs-left parity."""
    lines: List[str] = []
    if "wrist_err_z_mm" in summary and np.isfinite(summary["wrist_err_z_mm"]):
        lines.append(
            f"[Diagnostics — Wrist |dx|,|dy|,|dz|] "
            f"|dx|={summary['wrist_err_x_mm']:.2f} mm | "
            f"|dy|={summary['wrist_err_y_mm']:.2f} mm | "
            f"|dz|={summary['wrist_err_z_mm']:.2f} mm (depth) | "
            f"||dt||={summary['wrist_err_norm_mm']:.2f} mm"
        )
    if "num_right" in summary and "num_left" in summary:
        lines.append(
            f"[Diagnostics — Handedness] "
            f"Right (n={int(summary['num_right'])}): MPVPE={_fmt(summary.get('mpvpe_right'))}, "
            f"MPJPE={_fmt(summary.get('mpjpe_right'))}, RRJ={_fmt(summary.get('rrj_right'))}, "
            f"PAJ={_fmt(summary.get('paj_right'))} mm | "
            f"Left (n={int(summary['num_left'])}): MPVPE={_fmt(summary.get('mpvpe_left'))}, "
            f"MPJPE={_fmt(summary.get('mpjpe_left'))}, RRJ={_fmt(summary.get('rrj_left'))}, "
            f"PAJ={_fmt(summary.get('paj_left'))} mm"
        )
    return "\n".join(lines)


@torch.no_grad()
def evaluate_hamer_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    gt_mano_layer: Any,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    *,
    collect_preds: bool = False,
    max_batches: int | None = None,
    desc: str = "Evaluating HaMeR",
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Run HaMeR hand evaluation over a DataLoader and accumulate all 8 hand metrics + diagnostics."""
    model.eval()
    acc = HOIMetricAccumulator()
    is_left_flags: List[int] = []
    wrist_abs_errs_mm: List[np.ndarray] = []

    row_id_list: List[np.ndarray] = []
    pred_v_list: List[np.ndarray] = []
    pred_j_list: List[np.ndarray] = []
    obj_R_list: List[np.ndarray] = []
    obj_t_list: List[np.ndarray] = []

    pbar = tqdm(enumerate(loader), total=min(len(loader), max_batches) if max_batches else len(loader), desc=desc)
    for batch_idx, batch in pbar:
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        crop_meta = batch["crop_meta"].to(device, non_blocking=True)
        intrinsics = batch["intrinsics"].to(device, non_blocking=True)
        is_left = batch["is_left_hand"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.predict_hand(images, crop_meta, intrinsics, is_left)

        pred_verts = out["pred_hand_verts"].detach().cpu().numpy().astype(np.float32)
        pred_joints = out["pred_hand_joints"].detach().cpu().numpy().astype(np.float32)

        gt_verts, _ = reconstruct_gt_hand_batch(
            gt_mano_layer,
            batch["mano_pose"],
            batch["mano_trans"],
            batch["mano_betas"],
            batch["is_left_hand"],
        )
        gt_joints = batch["hand_joints_3d"].detach().cpu().numpy().astype(np.float32)
        is_left_np = batch["is_left_hand"].detach().cpu().numpy().reshape(-1).astype(np.int64)

        bsz = pred_verts.shape[0]
        for i in range(bsz):
            acc.update_hand(pred_verts[i], gt_verts[i], pred_joints[i], gt_joints[i], m_to_mm=True)
            is_left_flags.append(int(is_left_np[i]))
            wrist_abs_errs_mm.append(np.abs(pred_joints[i, 0] - gt_joints[i, 0]) * 1000.0)

        if collect_preds:
            row_id_list.append(batch["row_id"].detach().cpu().numpy().astype(np.int64))
            pred_v_list.append(pred_verts)
            pred_j_list.append(pred_joints)
            # Hand-only models carry GT object pose in qualitative export so render_qualitative.py
            # can overlay predicted HaMeR hand meshes alongside the ground-truth YCB object.
            obj_R_list.append(batch["obj_rotmat"].detach().cpu().numpy().astype(np.float32))
            obj_t_list.append(batch["obj_trans"].detach().cpu().numpy().astype(np.float32))

    summary = acc.summarize()
    summary.update(_accumulate_hand_diagnostics(acc, is_left_flags, wrist_abs_errs_mm))
    preds_bundle: Optional[Dict[str, np.ndarray]] = None
    if collect_preds and row_id_list:
        n_total = len(acc.mpjpe)
        preds_bundle = {
            "row_ids": np.concatenate(row_id_list, axis=0),
            "pred_hand_verts": np.concatenate(pred_v_list, axis=0),
            "pred_hand_joints": np.concatenate(pred_j_list, axis=0),
            "pred_obj_rotmat": np.concatenate(obj_R_list, axis=0),
            "pred_obj_trans": np.concatenate(obj_t_list, axis=0),
            "mpjpe": np.asarray(acc.mpjpe, dtype=np.float32),
            "mpvpe": np.asarray(acc.mpvpe, dtype=np.float32),
            # 0.0 placeholders keep render_qualitative.py best/worst sorting (mpjpe + add) valid
            "add": np.zeros(n_total, dtype=np.float32),
            "pd": np.zeros(n_total, dtype=np.float32),
        }
    return summary, preds_bundle


@torch.no_grad()
def evaluate_hoi_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    gt_mano_layer: Any,
    model_cache: Any,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    *,
    pd_mode: str = "max",
    symmetric_add: bool = False,
    skip_pd: bool = False,
    collect_preds: bool = False,
    max_batches: int | None = None,
    desc: str = "Evaluating HOINet",
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Run full HOI evaluation (10 metrics: 8 hand + ADD + PD) over a DataLoader."""
    model.eval()
    acc = HOIMetricAccumulator()
    is_left_flags: List[int] = []
    wrist_abs_errs_mm: List[np.ndarray] = []

    row_id_list: List[np.ndarray] = []
    pred_v_list: List[np.ndarray] = []
    pred_j_list: List[np.ndarray] = []
    pred_R_list: List[np.ndarray] = []
    pred_t_list: List[np.ndarray] = []

    pbar = tqdm(enumerate(loader), total=min(len(loader), max_batches) if max_batches else len(loader), desc=desc)
    for batch_idx, batch in pbar:
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        crop_meta = batch["crop_meta"].to(device, non_blocking=True)
        obj_class_idx = batch["obj_class_idx"].to(device, non_blocking=True)

        extra_kw: Dict[str, torch.Tensor] = {}
        if "is_left_hand" in batch and _accepts_kwarg(model, "is_left_hand"):
            extra_kw["is_left_hand"] = batch["is_left_hand"].to(device, non_blocking=True)
        if "mano_betas" in batch and _accepts_kwarg(model, "mano_betas"):
            extra_kw["mano_betas"] = batch["mano_betas"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(images, crop_meta, obj_class_idx, **extra_kw)

        # Resolve predicted hand vertices & 21 joints (meters)
        if "pred_hand_verts" in out and "pred_hand_joints" in out:
            pred_verts = out["pred_hand_verts"].detach().cpu().numpy().astype(np.float32)
            pred_joints = out["pred_hand_joints"].detach().cpu().numpy().astype(np.float32)
        else:
            pred_verts, pred_joints_mano = reconstruct_gt_hand_batch(
                gt_mano_layer,
                out["mano_pose"].detach().cpu(),
                out["mano_trans"].detach().cpu(),
                batch["mano_betas"],
                batch["is_left_hand"],
            )
            if "hand_joints_3d_rel" in out:
                j_rel = out["hand_joints_3d_rel"].detach().cpu().numpy().astype(np.float32)
                pred_joints = j_rel + pred_joints_mano[:, 0:1, :]
            else:
                pred_joints = pred_joints_mano

        # Resolve predicted 6D object pose
        if "obj_rotmat" in out:
            pred_R_batch = out["obj_rotmat"].detach().cpu().numpy().astype(np.float32)
        else:
            pred_q = out["obj_quat"].detach().cpu().numpy().astype(np.float32)
            pred_R_batch = quat_to_rotmat_np(pred_q).astype(np.float32)
        pred_t_batch = out["obj_trans"].detach().cpu().numpy().astype(np.float32)

        gt_verts, _ = reconstruct_gt_hand_batch(
            gt_mano_layer,
            batch["mano_pose"],
            batch["mano_trans"],
            batch["mano_betas"],
            batch["is_left_hand"],
        )
        gt_joints = batch["hand_joints_3d"].detach().cpu().numpy().astype(np.float32)
        gt_R_batch = batch["obj_rotmat"].detach().cpu().numpy().astype(np.float32)
        gt_t_batch = batch["obj_trans"].detach().cpu().numpy().astype(np.float32)
        obj_ids = batch["obj_id"].detach().cpu().numpy().astype(np.int64)
        is_left_np = batch["is_left_hand"].detach().cpu().numpy().reshape(-1).astype(np.int64)

        bsz = pred_verts.shape[0]
        for i in range(bsz):
            ycb_id = int(obj_ids[i])
            acc.update_hand(pred_verts[i], gt_verts[i], pred_joints[i], gt_joints[i], m_to_mm=True)
            is_left_flags.append(int(is_left_np[i]))
            wrist_abs_errs_mm.append(np.abs(pred_joints[i, 0] - gt_joints[i, 0]) * 1000.0)
            pts = model_cache.get_surface_points(ycb_id)
            obj_mesh = None if skip_pd else model_cache.get_mesh(ycb_id)
            use_sym = bool(symmetric_add and (ycb_id in YCB_SYMMETRIC_IDS))
            acc.update_object(
                pred_R=pred_R_batch[i],
                pred_t=pred_t_batch[i],
                gt_R=gt_R_batch[i],
                gt_t=gt_t_batch[i],
                model_points=pts,
                symmetric=use_sym,
                pred_hand_verts=pred_verts[i] if obj_mesh is not None else None,
                obj_mesh=obj_mesh,
                pd_mode=pd_mode,
                m_to_mm=True,
            )

        if collect_preds:
            row_id_list.append(batch["row_id"].detach().cpu().numpy().astype(np.int64))
            pred_v_list.append(pred_verts)
            pred_j_list.append(pred_joints)
            pred_R_list.append(pred_R_batch)
            pred_t_list.append(pred_t_batch)

    summary = acc.summarize()
    summary.update(_accumulate_hand_diagnostics(acc, is_left_flags, wrist_abs_errs_mm))
    preds_bundle: Optional[Dict[str, np.ndarray]] = None
    if collect_preds and row_id_list:
        n_total = len(acc.mpjpe)
        pd_arr = (
            np.asarray(acc.pd, dtype=np.float32)
            if len(acc.pd) == n_total
            else np.zeros(n_total, dtype=np.float32)
        )
        preds_bundle = {
            "row_ids": np.concatenate(row_id_list, axis=0),
            "pred_hand_verts": np.concatenate(pred_v_list, axis=0),
            "pred_hand_joints": np.concatenate(pred_j_list, axis=0),
            "pred_obj_rotmat": np.concatenate(pred_R_list, axis=0),
            "pred_obj_trans": np.concatenate(pred_t_list, axis=0),
            "mpjpe": np.asarray(acc.mpjpe, dtype=np.float32),
            "mpvpe": np.asarray(acc.mpvpe, dtype=np.float32),
            "add": np.asarray(acc.add, dtype=np.float32),
            "pd": pd_arr,
        }
    return summary, preds_bundle


@torch.no_grad()
def _accepts_kwarg(model: torch.nn.Module, name: str) -> bool:
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def evaluate_contact_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    *,
    threshold: float = 0.5,
    collect_preds: bool = False,
    max_batches: int | None = None,
    desc: str = "Evaluating ContactNet",
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Run Part 4 ContactNet evaluation (Precision, Recall, F1-Score, IoU)."""
    model.eval()
    probs_chunks: List[np.ndarray] = []
    gt_chunks: List[np.ndarray] = []
    row_id_chunks: List[np.ndarray] = []

    pbar = tqdm(enumerate(loader), total=min(len(loader), max_batches) if max_batches else len(loader), desc=desc)
    for batch_idx, batch in pbar:
        if max_batches is not None and batch_idx >= max_batches:
            break
        if "contact_mask" not in batch:
            raise KeyError(
                "Batch is missing `contact_mask`. Pass `--contact-maps-path <contact_maps.npz>` "
                "or ensure `contact_maps.npz` sits alongside `valid_frames.parquet`."
            )

        images = batch["image"].to(device, non_blocking=True)
        crop_meta = batch["crop_meta"].to(device, non_blocking=True)
        obj_class_idx = batch["obj_class_idx"].to(device, non_blocking=True)

        # Same inputs as training (contact_trainer passes `is_left_hand` to the frozen HOINet)
        side_kw = {}
        if "is_left_hand" in batch and _accepts_kwarg(model, "is_left_hand"):
            side_kw["is_left_hand"] = batch["is_left_hand"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            try:
                out = model(images, crop_meta, obj_class_idx, **side_kw)
            except TypeError:
                out = model(images, crop_meta)

        logits = out["contact_logits"] if isinstance(out, Mapping) else out
        probs = torch.sigmoid(logits.float()).detach().cpu().numpy().astype(np.float32)
        gt = batch["contact_mask"].detach().cpu().numpy().astype(np.float32)

        probs_chunks.append(probs)
        gt_chunks.append(gt)
        if collect_preds:
            row_id_chunks.append(batch["row_id"].detach().cpu().numpy().astype(np.int64))

    all_probs = np.concatenate(probs_chunks, axis=0) if probs_chunks else np.zeros((0, 778), dtype=np.float32)
    all_gt = np.concatenate(gt_chunks, axis=0) if gt_chunks else np.zeros((0, 778), dtype=np.float32)
    summary = compute_contact_metrics(all_probs, all_gt, threshold=threshold)
    summary["threshold"] = float(threshold)
    summary["num_samples"] = float(all_probs.shape[0])

    preds_bundle: Optional[Dict[str, np.ndarray]] = None
    if collect_preds and row_id_chunks:
        preds_bundle = {
            "row_ids": np.concatenate(row_id_chunks, axis=0),
            "pred_contact_probs": all_probs,
            "gt_contact_masks": all_gt.astype(np.uint8),
            "threshold": np.array([threshold], dtype=np.float32),
        }
    return summary, preds_bundle


# ==============================================================================
# Lazy Task Builders (HOI & ContactNet loaded only when explicitly requested)
# ==============================================================================

def _extract_state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in payload and isinstance(payload[k], Mapping):
                return payload[k]
        return payload
    raise RuntimeError(f"Unsupported checkpoint payload type: {type(payload)}")


_HOI_FROZEN_CKPT_PREFIXES = ("encoder.backbone.", "mano_layer.", "obj_rgb_encoder.backbone.")


def _hoi_cfg_from_checkpoint(cfg: Mapping[str, Any], ckpt: Any) -> Dict[str, Any]:
    """Rebuild `cfg['model']` cleanly from `ckpt['model_cfg']` without leaking newer YAML keys."""
    hoi_cfg = dict(cfg)
    yaml_model_cfg = dict(cfg.get("model", {}) or {})
    if isinstance(ckpt, Mapping) and isinstance(ckpt.get("model_cfg"), Mapping) and ckpt["model_cfg"]:
        # Prefer the checkpoint's exact saved architecture dict so older checkpoints
        # (e.g. v1 without `use_obj_rgb_branch`) never inherit newer flags from YAML.
        model_cfg = dict(ckpt["model_cfg"])
        if "backbone_type" not in model_cfg and "backbone_type" in yaml_model_cfg:
            model_cfg["backbone_type"] = yaml_model_cfg["backbone_type"]
    else:
        model_cfg = yaml_model_cfg
    if str(model_cfg.get("backbone_type", "")).lower() == "cached_only":
        model_cfg["backbone_type"] = "hamer"
    hoi_cfg["model"] = model_cfg
    return hoi_cfg


def _load_hoi_model_lazy(
    cfg: Mapping[str, Any],
    checkpoint_path: str | None,
    device: torch.device,
    *,
    attach_mano: Optional[bool] = None,
) -> torch.nn.Module:
    """Lazy-import `models.hoi_net` (Track 3 — Alessio), rebuilding architecture from `ckpt['model_cfg']`."""
    if not checkpoint_path:
        raise ValueError("--checkpoint <path.pth> is required when running `--task hoi`.")
    try:
        from models import hoi_net as hoi_mod
    except ImportError as exc:
        raise ImportError(
            "models/hoi_net.py (Track 3 — Alessio) is not available on this branch yet. "
            "Merge Alessio's Part 3 branch before running `--task hoi`."
        ) from exc

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hoi_cfg = _hoi_cfg_from_checkpoint(cfg, ckpt)
    need_mano = bool(hoi_cfg["model"].get("use_phys_proj", False)) if attach_mano is None else bool(attach_mano)
    if hasattr(hoi_mod, "build_hoi_model"):
        try:
            model = hoi_mod.build_hoi_model(hoi_cfg, device=device, attach_mano=need_mano)
        except TypeError:
            model = hoi_mod.build_hoi_model(hoi_cfg, device=device)
    else:
        model_cls = getattr(hoi_mod, "HOINet")
        model = model_cls(hoi_cfg)

    incomp = model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    if incomp.unexpected_keys:
        raise RuntimeError(
            f"[eval.py] Unexpected HOINet keys in {checkpoint_path}: {incomp.unexpected_keys[:10]} "
            "(config/checkpoint architecture mismatch)."
        )
    bad_missing = [k for k in incomp.missing_keys if not k.startswith(_HOI_FROZEN_CKPT_PREFIXES)]
    if bad_missing:
        raise RuntimeError(
            f"[eval.py] Missing trainable HOINet keys in {checkpoint_path}: {bad_missing[:10]} "
            "(config/checkpoint architecture mismatch)."
        )
    return model.to(device).eval()


def _load_contact_model_lazy(
    cfg: Mapping[str, Any],
    checkpoint_path: str | None,
    device: torch.device,
) -> torch.nn.Module:
    """Lazy-import `models.contact_net` (Track 4 — Francesco) so `eval.py` works before Part 4 merges."""
    if not checkpoint_path:
        raise ValueError("--checkpoint <path.pth> is required when running `--task contact`.")
    try:
        from models import contact_net as contact_mod
    except ImportError as exc:
        raise ImportError(
            "models/contact_net.py (Track 4 — Francesco) is not available on this branch yet. "
            "Merge Francesco's Part 4 branch before running `--task contact`."
        ) from exc

    if hasattr(contact_mod, "load_contact_model_from_checkpoint"):
        # Head architecture + frozen HOINet path are read from the checkpoint's `meta.contact_cfg`
        return contact_mod.load_contact_model_from_checkpoint(cfg, checkpoint_path, device=device)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if hasattr(contact_mod, "build_contact_model"):
        model = contact_mod.build_contact_model(cfg, device=device)
    else:
        model_cls = getattr(contact_mod, "ContactNet")
        model = model_cls(cfg)
    model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    return model.to(device).eval()


# ==============================================================================
# CLI Entrypoint
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HOI_AML_2026 models (Tables 1, 2, 3).")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["hamer_pretrained", "hamer", "hoi", "contact"],
        help="Evaluation target for Table 1, Table 2, or Table 3.",
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Hardware profile (colab_t4 [default], colab_pro, local_3070, cpu_debug).",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pth/.ckpt).")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--index-path", type=str, default=None, help="Path to valid_frames.parquet.")
    parser.add_argument("--contact-maps-path", type=str, default=None, help="Path to contact_maps.npz.")
    parser.add_argument(
        "--save-preds",
        type=str,
        default=None,
        help="Optional `.npz` output path matching `scripts/render_qualitative.py --mode compare`.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional `.json` output path saving metrics + Markdown/LaTeX tables.",
    )
    parser.add_argument("--model-label", type=str, default=None, help="Custom row label in printed tables.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional eval batch size override.")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional cap on batches (smoke test).")
    parser.add_argument("--pd-mode", type=str, default=None, choices=["max", "mean"], help="PD aggregation mode.")
    parser.add_argument("--symmetric-add", action="store_true", help="Use ADD-S for symmetric YCB IDs.")
    parser.add_argument("--skip-pd", action="store_true", help="Skip signed-distance PD during fast HOI tuning.")
    parser.add_argument("--contact-threshold", type=float, default=None, help="Threshold tau for ContactNet.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from data.dexycb_dataset import DexYCBHOIDataset
    from utils.config import load_config
    from utils.mano_utils import DexYCBManoLayer
    from utils.seed import get_amp_dtype, get_device, set_seed

    cfg = load_config(args.config, profile=args.profile)
    set_seed(int(cfg.get("experiment", {}).get("seed", 42)))
    device = get_device()
    amp_dtype = get_amp_dtype(cfg["hardware"]["precision"], device)
    paths = cfg["resolved_paths"]
    ds_cfg = cfg["dataset"]
    hw = cfg["hardware"]
    eval_cfg = cfg.get("evaluation", {})

    if args.split == "test":
        print(
            "\n" + "=" * 78 + "\n"
            "[LAB 4 NOTICE] Evaluating on HELD-OUT TEST SPLIT (`--split test`).\n"
            "Ensure all hyperparameters and checkpoints were finalized strictly on `val`!\n"
            + "=" * 78 + "\n"
        )

    index_path = resolve_index_path(cfg, explicit_path=args.index_path)
    contact_maps_path = resolve_contact_maps_path(cfg, explicit_path=args.contact_maps_path, index_path=index_path)

    # HaMeR requires canonical right-hand crops (horizontal flip on left hands)
    canonical_right_hand = bool(ds_cfg.get("canonical_right_hand", True))
    if args.task in {"hamer_pretrained", "hamer"} and not canonical_right_hand:
        print("[eval.py] WARNING: Forcing canonical_right_hand=True for HaMeR evaluation.")
        canonical_right_hand = True
    elif args.task == "hoi" and canonical_right_hand and Path(args.config).name == "base.yaml":
        print(
            "[eval.py] WARNING: `configs/base.yaml` sets `canonical_right_hand=True`, whereas "
            "Track 3 HOI models (`configs/hoi_*.yaml`) train with `canonical_right_hand=False`. "
            "Forcing `canonical_right_hand=False` (pass an explicit `--config configs/hoi_*.yaml` to override)."
        )
        canonical_right_hand = False

    eval_batch_size = int(args.batch_size or hw.get("eval_batch_size", hw["batch_size"]))
    num_workers = int(hw.get("num_workers", 2))

    dataset = DexYCBHOIDataset(
        index_path=index_path,
        split=args.split,
        dexycb_dir=paths["dexycb_dir"],
        calibration_dir=paths["calibration_dir"],
        crop_size=int(ds_cfg.get("crop_size", 256)),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        canonical_right_hand=canonical_right_hand,
        aug_cfg=None,  # Strictly NO augmentation during val/test evaluation
        contact_maps_path=contact_maps_path if args.task == "contact" else None,
    )
    loader = DataLoader(
        dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=bool(hw.get("pin_memory", True)) and device.type == "cuda",
        persistent_workers=bool(hw.get("persistent_workers", True)) and num_workers > 0,
        drop_last=False,
    )

    print(
        f"[eval.py] task={args.task} | split={args.split} ({len(dataset)} frames) | "
        f"profile={cfg['selected_profile']} | device={device} | amp_dtype={amp_dtype} | "
        f"canonical_right_hand={canonical_right_hand} | checkpoint={args.checkpoint}"
    )

    tables_md: Dict[str, str] = {}
    tables_tex: Dict[str, str] = {}
    summary: Dict[str, float]
    preds_bundle: Optional[Dict[str, np.ndarray]] = None

    if args.task in {"hamer_pretrained", "hamer"}:
        from models.hamer_wrapper import HaMeRWrapper

        ckpt_override = args.checkpoint
        if args.task == "hamer" and ckpt_override is None:
            default_ft = Path(paths["output_dir"]) / f"{cfg.get('training', {}).get('ckpt_prefix', 'hamer_ft')}_best.pth"
            if default_ft.exists():
                ckpt_override = str(default_ft)
            else:
                raise ValueError(
                    "--checkpoint <path.pth> is required for `--task hamer` "
                    f"(default not found at {default_ft})."
                )

        model = HaMeRWrapper(
            ckpt_dir=paths["hamer_ckpt_dir"],
            mano_dir=paths["mano_dir"],
            device=device,
            freeze_backbone=True,
            checkpoint_path=ckpt_override,
            strict_load=bool(cfg.get("hamer", {}).get("strict_load", True)),
        )
        gt_mano = DexYCBManoLayer(mano_dir=paths["mano_dir"], device=device)

        summary, preds_bundle = evaluate_hamer_loader(
            model=model,
            loader=loader,
            gt_mano_layer=gt_mano,
            device=device,
            amp_dtype=amp_dtype,
            collect_preds=bool(args.save_preds),
            max_batches=args.max_batches,
            desc=f"Eval {args.task} ({args.split})",
        )

        label = args.model_label or ("HaMeR-pretrained" if args.task == "hamer_pretrained" else "HaMeR")
        row = {"model": label, **summary}
        tables_md["table1"] = format_table1_markdown([row])
        tables_tex["table1"] = format_table1_latex([row])
        if args.task == "hamer_pretrained":
            tables_md["table2"] = format_table2_markdown([row, TABLE2_BASELINE_ROW])
            tables_tex["table2"] = format_table2_latex([row, TABLE2_BASELINE_ROW])

    elif args.task == "hoi":
        from data.active_object import YCBModelCache

        model = _load_hoi_model_lazy(cfg, args.checkpoint, device=device)
        gt_mano = DexYCBManoLayer(mano_dir=paths["mano_dir"], device=device)
        model_cache = YCBModelCache(models_dir=paths["models_dir"])

        pd_mode = args.pd_mode or str(eval_cfg.get("pd_mode", "max"))
        sym_add = bool(args.symmetric_add or eval_cfg.get("symmetric_add", False))

        summary, preds_bundle = evaluate_hoi_loader(
            model=model,
            loader=loader,
            gt_mano_layer=gt_mano,
            model_cache=model_cache,
            device=device,
            amp_dtype=amp_dtype,
            pd_mode=pd_mode,
            symmetric_add=sym_add,
            skip_pd=args.skip_pd,
            collect_preds=bool(args.save_preds),
            max_batches=args.max_batches,
            desc=f"Eval hoi ({args.split})",
        )

        label = args.model_label or "Your model"
        row = {"model": label, **summary}
        tables_md["table2"] = format_table2_markdown([TABLE2_BASELINE_ROW, row])
        tables_tex["table2"] = format_table2_latex([TABLE2_BASELINE_ROW, row])

    else:  # contact
        model = _load_contact_model_lazy(cfg, args.checkpoint, device=device)
        tau = float(
            args.contact_threshold
            if args.contact_threshold is not None
            else eval_cfg.get("contact_threshold", 0.5)
        )
        summary, preds_bundle = evaluate_contact_loader(
            model=model,
            loader=loader,
            device=device,
            amp_dtype=amp_dtype,
            threshold=tau,
            collect_preds=bool(args.save_preds),
            max_batches=args.max_batches,
            desc=f"Eval contact ({args.split})",
        )

        label = args.model_label or "ContactNet"
        row = {"model": label, **summary}
        tables_md["table3"] = format_table3_markdown([row])
        tables_tex["table3"] = format_table3_latex([row])

    # Print formatted Markdown + LaTeX tables
    for name, md_str in tables_md.items():
        print(f"\n=== {name.upper()} (Markdown — split={args.split}) ===\n{md_str}")
    if "AUCV_PA" in summary and "AUCJ_PA" in summary:
        print(
            f"\n[Supplementary PA-AUC] AUCV_PA={summary['AUCV_PA']:.4f} | "
            f"AUCJ_PA={summary['AUCJ_PA']:.4f} | num_samples={int(summary['num_samples'])}"
        )
    diag_str = format_hand_diagnostics_summary(summary)
    if diag_str:
        print(diag_str)
    for name, tex_str in tables_tex.items():
        print(f"\n=== {name.upper()} (LaTeX — split={args.split}) ===\n{tex_str}")

    # Export predictions `.npz` if requested
    if args.save_preds and preds_bundle is not None:
        if args.task == "contact":
            dst = Path(args.save_preds)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(dst), **preds_bundle)
            print(f"\n[eval.py] Saved contact predictions -> {dst}")
        else:
            dst = save_qualitative_predictions(
                args.save_preds,
                row_ids=preds_bundle["row_ids"],
                pred_hand_verts=preds_bundle["pred_hand_verts"],
                pred_hand_joints=preds_bundle["pred_hand_joints"],
                pred_obj_rotmat=preds_bundle["pred_obj_rotmat"],
                pred_obj_trans=preds_bundle["pred_obj_trans"],
                mpjpe=preds_bundle["mpjpe"],
                mpvpe=preds_bundle["mpvpe"],
                add=preds_bundle["add"],
                pd=preds_bundle["pd"],
            )
            print(
                f"\n[eval.py] Saved qualitative predictions ({len(preds_bundle['row_ids'])} frames) -> {dst}"
            )

    # Export summary JSON if requested
    if args.save_json:
        json_path = Path(args.save_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task": args.task,
            "split": args.split,
            "checkpoint": args.checkpoint,
            "metrics": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in summary.items()},
            "markdown": tables_md,
            "latex": tables_tex,
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[eval.py] Saved evaluation summary JSON -> {json_path}")


if __name__ == "__main__":
    main()
