"""Wave 2 (Nello): Qualitative Figure 4 renderer (GT verification & GT vs. Model Prediction).

Supports two modes:
  1. `--mode gt-verify`:
     Renders ground-truth MANO hand mesh (778 verts) + transformed YCB object mesh overlaid
     on RGB frames (alpha=0.65) + projected 2D keypoints — runs immediately after Gate 1!
  2. `--mode compare --preds-path <preds.npz>`:
     Renders side-by-side Original RGB | Ground Truth | Predicted HOI meshes + keypoints,
     exporting both Top-K best predictions and Top-K failure cases (occlusions, depth errors,
     interpenetration) sorted by error for the final report.

Expected `.npz` keys for `--mode compare` (produced by `eval.py --save-preds`):
  - `row_ids`:           (M,) int64 matching `row_id` in `valid_frames.parquet`
  - `pred_hand_verts`:   (M, 778, 3) float32 in camera meters
  - `pred_hand_joints`:  (M, 21, 3) float32 in camera meters
  - `pred_obj_rotmat`:   (M, 3, 3) float32
  - `pred_obj_trans`:    (M, 3) float32 in camera meters
  - Optional per-sample diagnostics (mm): `mpjpe`, `mpvpe`, `add`, `pd`

Usage examples:
    python scripts/render_qualitative.py \
        --mode gt-verify \
        --split val \
        --index-path /content/drive/MyDrive/HOI_AML_2026/preprocessed/valid_frames.parquet \
        --out-dir /content/drive/MyDrive/HOI_AML_2026/figures/fig4_gt_verify

    python scripts/render_qualitative.py \
        --mode compare \
        --preds-path /content/drive/MyDrive/HOI_AML_2026/checkpoints/hoi_val_preds.npz \
        --index-path /content/drive/MyDrive/HOI_AML_2026/preprocessed/valid_frames.parquet \
        --out-dir /content/drive/MyDrive/HOI_AML_2026/figures/fig4_hoi_compare
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.active_object import YCBModelCache
from utils.config import load_config
from utils.geometry import load_camera_intrinsics
from utils.mano_utils import DexYCBManoLayer, load_subject_betas
from utils.seed import get_device
from utils.visualization import plot_hoi_comparison, render_hoi_scene_overlay


def _subsample_mesh_faces(mesh, max_faces: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
    """Return (verts, faces) with optional uniform face subsampling for fast headless rendering."""
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(faces) > max_faces:
        # Uniform stride keeps solid visual silhouette while cutting render time ~5-10x
        step = max(len(faces) // max_faces, 1)
        faces = faces[::step]
    return verts, faces


def _load_rgb_and_intrinsics(
    row: pd.Series,
    dexycb_dir: Path,
    calib_dir: Path,
    crops_dir: Path | None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load full 640x480 RGB + K when available, or gracefully fall back to packed crop + adjusted K."""
    serial = str(row["serial"])
    K = load_camera_intrinsics(calib_dir, serial)

    full_img_path = dexycb_dir / str(row["color_rel_path"])
    if full_img_path.exists():
        bgr = cv2.imread(str(full_img_path), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K

    if crops_dir is not None and "crop_rel_path" in row and pd.notna(row["crop_rel_path"]):
        crop_path = crops_dir / str(row["crop_rel_path"])
        if crop_path.exists():
            bgr = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            p_cx = float(row["packed_cx"])
            p_cy = float(row["packed_cy"])
            p_box = float(row["packed_box_size"])
            p_res = float(rgb.shape[0])
            scale = p_res / max(p_box, 1e-6)
            x1 = p_cx - 0.5 * p_box
            y1 = p_cy - 0.5 * p_box
            K_crop = K.copy()
            K_crop[0, 0] *= scale
            K_crop[1, 1] *= scale
            K_crop[0, 2] = (K[0, 2] - x1) * scale
            K_crop[1, 2] = (K[1, 2] - y1) * scale
            return rgb, K_crop

    raise FileNotFoundError(
        f"Neither full RGB ({full_img_path}) nor packed crop under {crops_dir} was found."
    )


def _load_gt_labels(row: pd.Series, dexycb_dir: Path, crops_dir: Path | None) -> dict:
    if crops_dir is not None and "label_npz_rel_path" in row and pd.notna(row["label_npz_rel_path"]):
        p = crops_dir / str(row["label_npz_rel_path"])
        if p.exists():
            return dict(np.load(str(p)))
    return dict(np.load(str(dexycb_dir / str(row["label_rel_path"]))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Figure 4 qualitative HOI mesh overlays.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--mode", type=str, default="gt-verify", choices=["gt-verify", "compare"])
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--index-path", type=str, required=True, help="Path to valid_frames.parquet.")
    parser.add_argument("--preds-path", type=str, default=None, help="Predictions .npz (required for --mode compare).")
    parser.add_argument("--out-dir", type=str, default="outputs/fig4_qualitative")
    parser.add_argument("--num-samples", type=int, default=8, help="Samples to render (or top-K best + top-K worst).")
    parser.add_argument("--alpha", type=float, default=0.65, help="Mesh overlay transparency (spec: 0.65).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    paths = cfg["resolved_paths"]
    dexycb_dir: Path = paths["dexycb_dir"]
    calib_dir: Path = paths["calibration_dir"]
    models_dir: Path = paths["models_dir"]
    mano_dir: Path = paths["mano_dir"]

    env_crops = os.environ.get("DEXYCB_CROPS_DIR")
    crops_dir = Path(env_crops) if env_crops else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.index_path)
    device = get_device()
    mano_layer = DexYCBManoLayer(mano_dir=mano_dir, device=device)
    model_cache = YCBModelCache(models_dir=models_dir)
    betas_cache: Dict[str, np.ndarray] = {}
    mesh_vf_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_obj_vf(ycb_id: int) -> Tuple[np.ndarray, np.ndarray]:
        if ycb_id not in mesh_vf_cache:
            mesh_vf_cache[ycb_id] = _subsample_mesh_faces(model_cache.get_mesh(ycb_id))
        return mesh_vf_cache[ycb_id]

    def _get_betas(calib_name: str) -> np.ndarray:
        if calib_name not in betas_cache:
            betas_cache[calib_name] = load_subject_betas(calib_dir, calib_name)
        return betas_cache[calib_name]

    if args.mode == "gt-verify":
        sub = df[df["split"] == args.split]
        # Sample across distinct YCB objects for broad visual inspection
        picks = (
            sub.groupby("active_ycb_id", group_keys=False)
            .apply(lambda g: g.sample(n=1, random_state=args.seed))
            .sample(n=min(args.num_samples, sub["active_ycb_id"].nunique()), random_state=args.seed)
        )
        for idx, (_, row) in enumerate(picks.iterrows()):
            rgb, K = _load_rgb_and_intrinsics(row, dexycb_dir, calib_dir, crops_dir)
            lbl = _load_gt_labels(row, dexycb_dir, crops_dir)
            side = str(row["mano_side"])
            betas = _get_betas(str(row["mano_calib"]))
            gt_hv, gt_hj = mano_layer.forward_dexycb_pose(lbl["pose_m"].reshape(51), betas, side=side)
            pose_y = lbl["pose_y"]
            pose_y_active = pose_y[int(row["ycb_grasp_ind"])] if pose_y.ndim == 3 else pose_y
            ov_canon, obj_faces = _get_obj_vf(int(row["active_ycb_id"]))
            gt_ov = ov_canon @ pose_y_active[:, :3].T + pose_y_active[:, 3].reshape(1, 3)

            gt_overlay = render_hoi_scene_overlay(
                rgb,
                K,
                hand_verts_cam=gt_hv,
                hand_faces=mano_layer.get_faces(side),
                hand_joints_3d=gt_hj,
                obj_verts_cam=gt_ov,
                obj_faces=obj_faces,
                alpha=args.alpha,
            )
            title = (
                f"[GT VERIFY | {args.split.upper()}] {row['seq_name']} cam={row['serial']} "
                f"| {row['active_ycb_name']} ({side}) | min_dist={row['min_dist_mm']:.2f} mm"
            )
            fig = plot_hoi_comparison(
                rgb,
                gt_overlay,
                pred_overlay=None,
                title=title,
                save_path=out_dir / f"gt_verify_{idx:02d}_{row['active_ycb_name']}.png",
            )
            plt.close(fig)
        print(f"Saved {len(picks)} Figure 4 GT verification overlays to {out_dir}")
        return

    # --mode compare
    if not args.preds_path:
        raise ValueError("--preds-path is required when using --mode compare.")
    preds = np.load(args.preds_path)
    row_ids = preds["row_ids"].astype(np.int64)
    df_by_id = df.set_index("row_id")

    # Sort by combined error if available (else uniform sample)
    if "mpjpe" in preds and "add" in preds:
        score = preds["mpjpe"] + preds["add"]
        order = np.argsort(score)
        k = min(args.num_samples, len(order) // 2 if len(order) >= 2 else len(order))
        selected = [("best", i) for i in order[:k]] + [("worst", i) for i in order[-k:][::-1]]
    else:
        rng = np.random.default_rng(args.seed)
        idxs = rng.choice(len(row_ids), size=min(args.num_samples, len(row_ids)), replace=False)
        selected = [("sample", int(i)) for i in idxs]

    for rank, (tag, p_idx) in enumerate(selected):
        rid = int(row_ids[p_idx])
        row = df_by_id.loc[rid]
        rgb, K = _load_rgb_and_intrinsics(row, dexycb_dir, calib_dir, crops_dir)
        lbl = _load_gt_labels(row, dexycb_dir, crops_dir)
        side = str(row["mano_side"])
        betas = _get_betas(str(row["mano_calib"]))
        hand_faces = mano_layer.get_faces(side)
        ov_canon, obj_faces = _get_obj_vf(int(row["active_ycb_id"]))

        # GT overlay
        gt_hv, gt_hj = mano_layer.forward_dexycb_pose(lbl["pose_m"].reshape(51), betas, side=side)
        pose_y = lbl["pose_y"]
        pose_y_active = pose_y[int(row["ycb_grasp_ind"])] if pose_y.ndim == 3 else pose_y
        gt_ov = ov_canon @ pose_y_active[:, :3].T + pose_y_active[:, 3].reshape(1, 3)
        gt_overlay = render_hoi_scene_overlay(
            rgb, K, gt_hv, hand_faces, gt_hj, gt_ov, obj_faces, alpha=args.alpha
        )

        # Predicted overlay
        pred_hv = preds["pred_hand_verts"][p_idx]
        pred_hj = preds["pred_hand_joints"][p_idx]
        pred_R = preds["pred_obj_rotmat"][p_idx]
        pred_t = preds["pred_obj_trans"][p_idx]
        pred_ov = ov_canon @ pred_R.T + pred_t.reshape(1, 3)
        pred_overlay = render_hoi_scene_overlay(
            rgb, K, pred_hv, hand_faces, pred_hj, pred_ov, obj_faces, alpha=args.alpha
        )

        metric_parts = []
        for mkey, mlabel in [("mpvpe", "MPVPE"), ("mpjpe", "MPJPE"), ("add", "ADD"), ("pd", "PD")]:
            if mkey in preds:
                metric_parts.append(f"{mlabel}={float(preds[mkey][p_idx]):.1f}mm")
        pred_sub = "Predicted (" + ", ".join(metric_parts) + ")" if metric_parts else "Predicted Meshes + Pose"
        title = f"[{tag.upper()} #{rank:02d}] {row['seq_name']} | {row['active_ycb_name']} ({side})"

        fig = plot_hoi_comparison(
            rgb,
            gt_overlay,
            pred_overlay=pred_overlay,
            title=title,
            pred_subtitle=pred_sub,
            save_path=out_dir / f"{tag}_{rank:02d}_{row['active_ycb_name']}.png",
        )
        plt.close(fig)

    print(f"Saved {len(selected)} Figure 4 comparison panels to {out_dir}")


if __name__ == "__main__":
    main()
