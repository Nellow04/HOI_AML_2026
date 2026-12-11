"""Phase 1: Generate Figure 2-style inspection plots and dataset distribution figures.

Usage:
    python scripts/inspect_dataset.py \
        --index-path /content/drive/MyDrive/HOI_AML_2026/preprocessed/valid_frames.parquet \
        --out-dir /content/drive/MyDrive/HOI_AML_2026/figures/phase1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.config import load_config
from utils.geometry import load_camera_intrinsics
from utils.visualization import plot_inspection_sample


def plot_dataset_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    """Save Phase 1 diagnostic charts: split sizes, YCB distribution, visibility & contact stats."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Valid frames per split & handedness
    ct = pd.crosstab(df["split"], df["mano_side"]).reindex(["train", "val", "test"]).fillna(0)
    ct.plot(kind="bar", stacked=True, ax=axes[0, 0], color=["#3498db", "#e67e22"])
    axes[0, 0].set_title("Valid Active-Contact Frames by Split & Handedness")
    axes[0, 0].set_ylabel("Frame Count")
    axes[0, 0].tick_params(axis="x", rotation=0)

    # 2. Visible 2D joints histogram
    axes[0, 1].hist(df["num_visible_joints"], bins=np.arange(0.5, 22.5, 1.0), color="#2ecc71", edgecolor="black")
    axes[0, 1].set_title("Distribution of In-Frame Visible 2D Hand Joints (out of 21)")
    axes[0, 1].set_xlabel("Visible Joints Inside 640x480 Frame")
    axes[0, 1].set_ylabel("Frame Count")

    # 3. Minimum hand-object 3D mesh distance (mm)
    axes[1, 0].hist(df["min_dist_mm"], bins=30, color="#9b59b6", edgecolor="black")
    axes[1, 0].set_title("Minimum 3D Hand-Object Mesh Distance (mm)")
    axes[1, 0].set_xlabel("Distance (mm)")
    axes[1, 0].set_ylabel("Frame Count")

    # 4. Number of contacting hand vertices (out of 778) — ContactNet class imbalance preview!
    axes[1, 1].hist(df["num_contact_verts"], bins=30, color="#e74c3c", edgecolor="black")
    axes[1, 1].set_title("Contact Vertices per Frame (out of 778 MANO Vertices)")
    axes[1, 1].set_xlabel("# Vertices <= 5 mm from Active Object")
    axes[1, 1].set_ylabel("Frame Count")

    fig.tight_layout()
    fig.savefig(out_dir / "dataset_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Per-YCB-object frame breakdown
    fig2, ax = plt.subplots(figsize=(12, 5))
    obj_counts = df.groupby(["active_ycb_name", "split"]).size().unstack(fill_value=0)
    for col in ("train", "val", "test"):
        if col not in obj_counts.columns:
            obj_counts[col] = 0
    obj_counts[["train", "val", "test"]].plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Valid Frames per Active YCB Object (s0-unseen 80/10/10 Split)")
    ax.set_ylabel("Frame Count")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig2.tight_layout()
    fig2.savefig(out_dir / "ycb_object_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect DexYCB dataset and generate Figure 2-style plots.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--index-path", type=str, required=True, help="Path to valid_frames.parquet.")
    parser.add_argument("--out-dir", type=str, default="outputs/phase1_inspection")
    parser.add_argument("--num-samples", type=int, default=6, help="Number of Figure 2 sample plots to render.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    dexycb_dir: Path = cfg["resolved_paths"]["dexycb_dir"]
    calib_dir: Path = cfg["resolved_paths"]["calibration_dir"]
    subject_subdir = cfg["paths"]["subject_subdir"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.index_path)
    print(f"Loaded {len(df)} valid frames from {args.index_path}")
    plot_dataset_distributions(df, out_dir)

    sample_df = df.sample(n=min(args.num_samples, len(df)), random_state=args.seed)
    for idx, (_, row) in enumerate(sample_df.iterrows()):
        seq_name = str(row["seq_name"])
        serial = str(row["serial"])
        meta_path = dexycb_dir / subject_subdir / seq_name / "meta.yml"
        with meta_path.open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)

        rgb_bgr = cv2.imread(str(dexycb_dir / str(row["color_rel_path"])), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        depth_mm = cv2.imread(str(dexycb_dir / str(row["depth_rel_path"])), cv2.IMREAD_UNCHANGED)
        lbl = np.load(str(dexycb_dir / str(row["label_rel_path"])))
        K = load_camera_intrinsics(calib_dir, serial)

        title = (
            f"[{row['split'].upper()}] {seq_name} | cam={serial} | frame={row['frame_id']} | "
            f"active={row['active_ycb_name']} | side={row['mano_side']} | "
            f"min_dist={row['min_dist_mm']:.2f} mm | contact_verts={row['num_contact_verts']}/778"
        )
        fig = plot_inspection_sample(
            image_rgb=rgb,
            depth_mm=depth_mm,
            joints_2d=lbl["joint_2d"].reshape(21, 2),
            pose_y=lbl["pose_y"],
            ycb_ids=[int(x) for x in meta["ycb_ids"]],
            active_obj_idx=int(row["ycb_grasp_ind"]),
            K=K,
            title=title,
            save_path=out_dir / f"inspection_sample_{idx:02d}.png",
        )
        plt.close(fig)

    print(f"Saved inspection figures and distribution plots to {out_dir}")


if __name__ == "__main__":
    main()
