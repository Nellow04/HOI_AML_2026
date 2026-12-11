"""Phase 1: Generate HaMeR-unseen 80/10/10 video splits, filter active frames, and cache Contact Maps.

Usage:
    python scripts/prepare_splits.py --profile colab_t4 --output-cache /content/drive/MyDrive/HOI_AML_2026/preprocessed
    python scripts/prepare_splits.py --splits-only   # Only builds configs/splits/*.json (no MANO/models required)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.active_object import YCBModelCache, evaluate_frame_validity
from data.splits import assign_hamer_s0_unseen_splits
from utils.config import load_config
from utils.geometry import (
    YCB_CLASSES,
    YCB_SYMMETRIC_IDS,
    compute_hand_bbox,
    count_visible_joints,
)
from utils.mano_utils import DexYCBManoLayer, load_subject_betas
from utils.seed import get_device


def scan_subject_sequences(subject_dir: Path) -> List[Dict[str, Any]]:
    """Read `meta.yml` from all video sequence folders inside `20200709-subject-01`."""
    if not subject_dir.exists():
        raise FileNotFoundError(f"Subject directory not found: {subject_dir}")

    seqs: List[Dict[str, Any]] = []
    for seq_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
        meta_path = seq_dir / "meta.yml"
        if not meta_path.exists():
            continue
        with meta_path.open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        ycb_ids = [int(x) for x in meta["ycb_ids"]]
        grasp_ind = int(meta["ycb_grasp_ind"])
        active_ycb_id = ycb_ids[grasp_ind]
        seqs.append(
            {
                "seq_name": seq_dir.name,
                "serials": [str(s) for s in meta["serials"]],
                "num_frames": int(meta["num_frames"]),
                "ycb_ids": ycb_ids,
                "ycb_grasp_ind": grasp_ind,
                "active_ycb_id": active_ycb_id,
                "active_ycb_name": YCB_CLASSES.get(active_ycb_id, str(active_ycb_id)),
                "mano_side": str(meta["mano_sides"][0]),
                "mano_calib": str(meta["mano_calib"][0]),
                "extrinsics": str(meta["extrinsics"]),
            }
        )
    return seqs


def save_split_manifests(
    splits_dir: Path,
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    test_seqs: List[Dict[str, Any]],
) -> None:
    """Save deterministic split manifests to `configs/splits/` (safe to commit to Git)."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, seqs in [("train", train_seqs), ("val", val_seqs), ("test", test_seqs)]:
        out_path = splits_dir / f"{name}_seqs.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump([s["seq_name"] for s in seqs], f, indent=2)

    def _summarize(seqs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "num_sequences": len(seqs),
            "right_hand": sum(1 for s in seqs if s["mano_side"] == "right"),
            "left_hand": sum(1 for s in seqs if s["mano_side"] == "left"),
            "symmetric_objects": sum(1 for s in seqs if int(s["active_ycb_id"]) in YCB_SYMMETRIC_IDS),
            "unique_objects": sorted(list({int(s["active_ycb_id"]) for s in seqs})),
            "sequences": [
                {
                    "seq_name": s["seq_name"],
                    "active_ycb_id": s["active_ycb_id"],
                    "active_ycb_name": s["active_ycb_name"],
                    "mano_side": s["mano_side"],
                    "trial_idx": s["trial_idx"],
                }
                for s in seqs
            ],
        }

    summary = {
        "strategy": "hamer_s0_unseen",
        "train": _summarize(train_seqs),
        "val": _summarize(val_seqs),
        "test": _summarize(test_seqs),
    }
    with (splits_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved split manifests to {splits_dir}")


def build_valid_frame_index(
    cfg: Dict[str, Any],
    seq_to_split: Dict[str, str],
    seq_infos: List[Dict[str, Any]],
    output_cache_dir: Path,
    exact_surface: bool = True,
) -> None:
    """Run batched MANO + Active Object (<= 5 mm) + Visibility (>= 1 joint) filtering over all frames."""
    paths = cfg["resolved_paths"]
    ds_cfg = cfg["dataset"]
    dexycb_dir: Path = paths["dexycb_dir"]
    subject_subdir = cfg["paths"]["subject_subdir"]
    calib_dir: Path = paths["calibration_dir"]
    models_dir: Path = paths["models_dir"]
    mano_dir: Path = paths["mano_dir"]

    contact_thresh_mm = float(ds_cfg.get("active_contact_threshold_mm", 5.0))
    min_vis_joints = int(ds_cfg.get("min_visible_joints", 1))
    img_w = int(ds_cfg.get("image_width", 640))
    img_h = int(ds_cfg.get("image_height", 480))

    device = get_device()
    mano_layer = DexYCBManoLayer(mano_dir=mano_dir, device=device)
    model_cache = YCBModelCache(models_dir=models_dir)
    betas_cache: Dict[str, np.ndarray] = {}

    stats = {
        "total_frames": 0,
        "hand_present": 0,
        "in_frame_visible": 0,
        "active_contact_valid": 0,
        "visible_joints_hist": {str(k): 0 for k in range(22)},
        "by_split": defaultdict(lambda: {"total": 0, "valid": 0}),
    }

    rows: List[Dict[str, Any]] = []
    contact_masks_list: List[np.ndarray] = []
    mano_verified_sides: set[str] = set()

    for seq in tqdm(seq_infos, desc="Scanning sequences"):
        seq_name = seq["seq_name"]
        split = seq_to_split[seq_name]
        mano_side = seq["mano_side"]
        mano_calib = seq["mano_calib"]
        active_ycb_id = int(seq["active_ycb_id"])
        grasp_ind = int(seq["ycb_grasp_ind"])

        if mano_calib not in betas_cache:
            betas_cache[mano_calib] = load_subject_betas(calib_dir, mano_calib)
        betas = betas_cache[mano_calib]

        for serial in seq["serials"]:
            cam_dir = dexycb_dir / subject_subdir / seq_name / serial
            label_files = sorted(cam_dir.glob("labels_*.npz"))
            if not label_files:
                continue

            # Pass 1: load lightweight labels & pre-filter hand_present + visibility for batched MANO
            loaded_frames = []
            poses_for_mano = []
            for lf in label_files:
                stats["total_frames"] += 1
                stats["by_split"][split]["total"] += 1
                frame_id = lf.stem.replace("labels_", "")
                d = np.load(str(lf))
                j3d = d["joint_3d"].reshape(21, 3).astype(np.float32)
                j2d = d["joint_2d"].reshape(21, 2).astype(np.float32)
                pose_m = d["pose_m"].reshape(51).astype(np.float32)
                pose_y_active = d["pose_y"][grasp_ind].astype(np.float32)
                seg = d["seg"]

                hand_present = bool(not np.all(j3d == -1.0) and np.all(np.isfinite(j3d)))
                if not hand_present:
                    continue
                stats["hand_present"] += 1

                n_vis = count_visible_joints(j2d, img_w=img_w, img_h=img_h)
                stats["visible_joints_hist"][str(n_vis)] += 1
                if n_vis < min_vis_joints:
                    continue
                stats["in_frame_visible"] += 1

                loaded_frames.append((frame_id, j3d, j2d, pose_m, pose_y_active, seg))
                poses_for_mano.append(pose_m)

            if not loaded_frames:
                continue

            # Single batched MANO forward pass per camera sequence (very fast on Colab T4!)
            pose_batch = np.stack(poses_for_mano, axis=0)
            verts_batch, _ = mano_layer.forward_dexycb_pose(pose_batch, betas, side=mano_side)

            if mano_side not in mano_verified_sides:
                check = mano_layer.verify_against_gt(
                    loaded_frames[0][3], betas, mano_side, loaded_frames[0][1]
                )
                print(
                    f"[MANO GT Sanity Check ({mano_side})] "
                    f"mean={check['mean_error_mm']:.3f} mm | wrist={check['wrist_error_mm']:.3f} mm | "
                    f"tips={check['tips_mean_error_mm']:.3f} mm | max={check['max_error_mm']:.3f} mm"
                )
                mano_verified_sides.add(mano_side)

            for idx, (frame_id, j3d, j2d, _, pose_y_active, seg) in enumerate(loaded_frames):
                res = evaluate_frame_validity(
                    joint_3d=j3d,
                    joint_2d=j2d,
                    pose_y_active=pose_y_active,
                    hand_verts_m=verts_batch[idx],
                    model_cache=model_cache,
                    active_ycb_id=active_ycb_id,
                    contact_thresh_mm=contact_thresh_mm,
                    min_visible_joints=min_vis_joints,
                    img_w=img_w,
                    img_h=img_h,
                    exact_surface=exact_surface,
                )
                if not res.is_valid:
                    continue

                stats["active_contact_valid"] += 1
                stats["by_split"][split]["valid"] += 1
                cx, cy, box_size = compute_hand_bbox(j2d, img_w=img_w, img_h=img_h, seg_mask=seg)
                row_id = len(rows)
                rel_base = f"{subject_subdir}/{seq_name}/{serial}"
                rows.append(
                    {
                        "row_id": row_id,
                        "split": split,
                        "seq_name": seq_name,
                        "serial": serial,
                        "frame_id": frame_id,
                        "mano_side": mano_side,
                        "mano_calib": mano_calib,
                        "ycb_grasp_ind": grasp_ind,
                        "active_ycb_id": active_ycb_id,
                        "active_ycb_name": seq["active_ycb_name"],
                        "num_visible_joints": res.num_visible_joints,
                        "min_dist_mm": res.min_dist_mm,
                        "num_contact_verts": res.num_contact_verts,
                        "is_valid": True,
                        "bbox_cx": cx,
                        "bbox_cy": cy,
                        "bbox_size": box_size,
                        "color_rel_path": f"{rel_base}/color_{frame_id}.jpg",
                        "depth_rel_path": f"{rel_base}/aligned_depth_to_color_{frame_id}.png",
                        "label_rel_path": f"{rel_base}/labels_{frame_id}.npz",
                    }
                )
                contact_masks_list.append(res.contact_mask_778)

    output_cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    parquet_path = output_cache_dir / "valid_frames.parquet"
    df.to_parquet(parquet_path, index=False)

    contact_masks = (
        np.stack(contact_masks_list, axis=0) if contact_masks_list else np.zeros((0, 778), dtype=np.uint8)
    )
    contact_path = output_cache_dir / "contact_maps.npz"
    np.savez_compressed(str(contact_path), contact_masks=contact_masks)

    stats["by_split"] = dict(stats["by_split"])
    stats["mean_contact_vert_ratio"] = float(contact_masks.mean()) if contact_masks.size > 0 else 0.0
    stats_path = output_cache_dir / "filtering_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n=== Phase 1 Filtering Summary ===")
    print(f"Total frames scanned:       {stats['total_frames']}")
    print(f"Hand present (3D valid):    {stats['hand_present']}")
    print(f"Visible (>= {min_vis_joints} joint in img): {stats['in_frame_visible']}")
    print(f"Active contact (<= {contact_thresh_mm:.1f} mm): {stats['active_contact_valid']}")
    print(f"Mean contact vertex ratio:  {stats['mean_contact_vert_ratio'] * 100:.2f}%")
    print(f"Split counts:               {stats['by_split']}")
    print(f"Saved index:                {parquet_path}")
    print(f"Saved contact maps:         {contact_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build s0-unseen 80/10/10 splits and active-frame index.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--output-cache", type=str, default="dataset/cache", help="Folder for parquet + contact maps.")
    parser.add_argument("--splits-only", action="store_true", help="Only write configs/splits/*.json.")
    parser.add_argument(
        "--fast-kdtree",
        action="store_true",
        help="Use dense surface cKDTree distance (now enabled by default for ~2-3 min runtime).",
    )
    parser.add_argument(
        "--exact-surface",
        action="store_true",
        help="Use slow exact triangle-surface trimesh queries (takes hours on CPU).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    paths = cfg["resolved_paths"]
    seed = int(cfg.get("experiment", {}).get("seed", 42))

    seq_infos = scan_subject_sequences(paths["subject_dir"])
    print(f"Scanned {len(seq_infos)} sequences from {paths['subject_dir']}")
    train_seqs, val_seqs, test_seqs = assign_hamer_s0_unseen_splits(seq_infos, seed=seed)
    save_split_manifests(paths["splits_dir"], train_seqs, val_seqs, test_seqs)

    if args.splits_only:
        return

    seq_to_split = {s["seq_name"]: "train" for s in train_seqs}
    seq_to_split.update({s["seq_name"]: "val" for s in val_seqs})
    seq_to_split.update({s["seq_name"]: "test" for s in test_seqs})

    build_valid_frame_index(
        cfg=cfg,
        seq_to_split=seq_to_split,
        seq_infos=seq_infos,
        output_cache_dir=Path(args.output_cache),
        exact_surface=bool(args.exact_surface) and not bool(args.fast_kdtree),
    )


if __name__ == "__main__":
    main()
