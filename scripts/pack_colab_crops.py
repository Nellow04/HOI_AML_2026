"""Pack filtered DexYCB hand crops + lightweight labels into a compact (~1-2 GB) Colab tar archive.

Crops each valid frame with a generous 1.4x margin (saved at 384x384 JPEG q=95) so online
`RandomCropBBoxJitter` during training still operates on real pixels without black borders,
while shrinking Colab startup transfer from ~14 GB down to ~1-2 GB!

Usage:
    python scripts/pack_colab_crops.py \
        --index-path /content/drive/MyDrive/HOI_AML_2026/preprocessed/valid_frames.parquet \
        --contact-path /content/drive/MyDrive/HOI_AML_2026/preprocessed/contact_maps.npz \
        --out-tar /content/drive/MyDrive/HOI_AML_2026/preprocessed/dexycb_s01_valid_crops.tar
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.transforms import crop_and_resize_hand
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack compact hand-crop archive for fast Google Colab staging.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--index-path", type=str, required=True, help="Path to valid_frames.parquet.")
    parser.add_argument("--contact-path", type=str, default=None, help="Optional contact_maps.npz to bundle.")
    parser.add_argument("--out-tar", type=str, required=True, help="Destination .tar file path.")
    parser.add_argument("--margin-factor", type=float, default=1.4, help="Extra margin around bbox for online jitter.")
    parser.add_argument("--packed-res", type=int, default=384, help="Saved square crop resolution.")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG compression quality.")
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    dexycb_dir: Path = cfg["resolved_paths"]["dexycb_dir"]
    df = pd.read_parquet(args.index_path)

    with tempfile.TemporaryDirectory(prefix="hoi_pack_") as tmp_str:
        pack_root = Path(tmp_str) / "crops_pack"
        imgs_dir = pack_root / "crops"
        labels_dir = pack_root / "labels"
        imgs_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        crop_rel_paths = []
        label_npz_rel_paths = []
        packed_cxs = []
        packed_cys = []
        packed_boxes = []

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Packing compact crops"):
            row_id = int(row["row_id"])
            split = str(row["split"])
            sub_img_dir = imgs_dir / split
            sub_lbl_dir = labels_dir / split
            sub_img_dir.mkdir(parents=True, exist_ok=True)
            sub_lbl_dir.mkdir(parents=True, exist_ok=True)

            # 1) Save oversized square RGB crop
            img_path = dexycb_dir / str(row["color_rel_path"])
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Missing image: {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            p_cx = float(row["bbox_cx"])
            p_cy = float(row["bbox_cy"])
            p_box = float(row["bbox_size"]) * float(args.margin_factor)
            crop_rgb = crop_and_resize_hand(rgb, p_cx, p_cy, p_box, out_size=args.packed_res, flip_horizontal=False)

            crop_rel = f"crops/{split}/{row_id:06d}.jpg"
            cv2.imwrite(
                str(pack_root / crop_rel),
                cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)],
            )

            # 2) Save tiny label npz (drops bulky 480x640 segmentation mask!)
            lbl_path = dexycb_dir / str(row["label_rel_path"])
            lbl = np.load(str(lbl_path))
            grasp_ind = int(row["ycb_grasp_ind"])
            lbl_rel = f"labels/{split}/{row_id:06d}.npz"
            np.savez(
                str(pack_root / lbl_rel),
                joint_3d=lbl["joint_3d"].astype(np.float32),
                joint_2d=lbl["joint_2d"].astype(np.float32),
                pose_m=lbl["pose_m"].astype(np.float32),
                pose_y=lbl["pose_y"][grasp_ind].astype(np.float32),
            )

            crop_rel_paths.append(crop_rel)
            label_npz_rel_paths.append(lbl_rel)
            packed_cxs.append(p_cx)
            packed_cys.append(p_cy)
            packed_boxes.append(p_box)

        df_out = df.copy()
        df_out["crop_rel_path"] = crop_rel_paths
        df_out["label_npz_rel_path"] = label_npz_rel_paths
        df_out["packed_cx"] = packed_cxs
        df_out["packed_cy"] = packed_cys
        df_out["packed_box_size"] = packed_boxes
        df_out.to_parquet(pack_root / "valid_frames.parquet", index=False)

        if args.contact_path and Path(args.contact_path).exists():
            shutil.copy2(args.contact_path, pack_root / "contact_maps.npz")

        out_tar = Path(args.out_tar)
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        print(f"Writing compact tar archive to {out_tar} ...")
        with tarfile.open(str(out_tar), "w") as tf:
            tf.add(str(pack_root), arcname="crops_pack")

        size_gb = out_tar.stat().st_size / (1024**3)
        print(f"Done! Compact Colab archive size: {size_gb:.2f} GB ({len(df_out)} frames)")


if __name__ == "__main__":
    main()
