"""Wave 2 (Nello): Pre-extract & cache frozen HaMeR ViT-H features for ultra-fast head/loss ablations.

Consumes the locked `HaMeRWrapper.extract_vit_features(image)` contract from Francesco's
`models/hamer_wrapper.py` and saves pooled (N, C) float16 embeddings (+ optional spatial grids)
per split so Alessio & Riccardo can iterate over 50+ head/loss configurations in ~2 min/run.

Usage (once `models/hamer_wrapper.py` is merged onto `dev`):
    python scripts/cache_vit_features.py \
        --profile colab_t4 \
        --index-path /content/data/crops_pack/valid_frames.parquet \
        --out-dir /content/drive/MyDrive/HOI_AML_2026/preprocessed/vit_features
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dexycb_dataset import DexYCBHOIDataset
from utils.config import load_config
from utils.seed import get_amp_dtype, get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-extract frozen HaMeR ViT-H features for fast ablations.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--index-path", type=str, required=True, help="Path to valid_frames.parquet.")
    parser.add_argument("--out-dir", type=str, required=True, help="Destination directory for cached .npz/.npy.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val", "test"],
        help="Splits to cache (default: train val).",
    )
    parser.add_argument(
        "--canonical-right-hand",
        action="store_true",
        help="Flip left-hand crops horizontally before ViT extraction.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    set_seed(int(cfg.get("experiment", {}).get("seed", 42)))
    device = get_device()
    amp_dtype = get_amp_dtype(cfg["hardware"]["precision"], device)
    paths = cfg["resolved_paths"]
    ds_cfg = cfg["dataset"]
    hw = cfg["hardware"]

    try:
        from models.hamer_wrapper import HaMeRWrapper
    except ImportError as exc:
        raise ImportError(
            "models/hamer_wrapper.py (Track 2 — Francesco) is required before caching ViT-H features."
        ) from exc

    wrapper = HaMeRWrapper(
        ckpt_dir=paths["hamer_ckpt_dir"],
        mano_dir=paths["mano_dir"],
        device=device,
        freeze_backbone=True,
    )
    wrapper.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        dataset = DexYCBHOIDataset(
            index_path=args.index_path,
            split=split,
            dexycb_dir=paths["dexycb_dir"],
            calibration_dir=paths["calibration_dir"],
            crop_size=ds_cfg.get("crop_size", 256),
            img_w=ds_cfg.get("image_width", 640),
            img_h=ds_cfg.get("image_height", 480),
            canonical_right_hand=args.canonical_right_hand,
            aug_cfg=None,  # Deterministic unaugmented features for fast ablation sweeps
        )
        loader = DataLoader(
            dataset,
            batch_size=int(hw.get("eval_batch_size", 64)),
            shuffle=False,
            num_workers=int(hw.get("num_workers", 2)),
            pin_memory=bool(hw.get("pin_memory", True)),
        )

        pooled_chunks = []
        row_id_chunks = []
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Extracting ViT-H ({split})"):
                images = batch["image"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    feat_map = wrapper.extract_vit_features(images)  # (B, C, H', W')
                    pooled = F.adaptive_avg_pool2d(feat_map, (1, 1)).flatten(1)  # (B, C)
                pooled_chunks.append(pooled.cpu().numpy().astype(np.float16))
                row_id_chunks.append(batch["row_id"].numpy().astype(np.int64))

        features_fp16 = np.concatenate(pooled_chunks, axis=0)
        row_ids = np.concatenate(row_id_chunks, axis=0)
        out_path = out_dir / f"vit_pooled_{split}.npz"
        np.savez(str(out_path), features=features_fp16, row_ids=row_ids)
        size_mb = out_path.stat().st_size / (1024**2)
        print(f"Saved {split} pooled features {features_fp16.shape} (fp16) -> {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
