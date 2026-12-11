"""Phase 0 Environment & Assets Sanity Check (Local PC / Cluster HPC / Colab).

Run from the repository root:
    python scripts/check_env.py
    python scripts/check_env.py --profile cluster_hpc
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CORE_PACKAGES = [
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("cv2", "OpenCV (opencv-python)"),
    ("yaml", "PyYAML"),
    ("matplotlib", "Matplotlib"),
    ("trimesh", "Trimesh (3D meshes & contact distances)"),
    ("smplx", "SMPL-X / MANO layer"),
    ("timm", "timm (ViT utilities)"),
    ("einops", "einops"),
    ("wandb", "Weights & Biases"),
    ("tqdm", "tqdm"),
]


def check_packages() -> bool:
    print("\n=== 1. Python & Dependencies ===")
    print(f"OS:     {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    all_ok = True
    for module_name, label in CORE_PACKAGES:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            print(f"  [OK]      {label:<40} ({version})")
        except Exception:
            print(f"  [MISSING] {label:<40} (import '{module_name}' failed)")
            all_ok = False
    return all_ok


def check_hardware() -> None:
    print("\n=== 2. Compute & Hardware ===")
    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        print(f"  PyTorch CUDA available: {cuda_avail} (torch {torch.__version__})")
        if cuda_avail:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / (1024**3)
                print(f"  GPU {idx}: {props.name} | {vram_gb:.2f} GB VRAM | bf16={torch.cuda.is_bf16_supported()}")
        else:
            print("  [WARN]    CUDA not available in this Python environment.")
            print("            If you are on a GPU machine, install PyTorch with CUDA in a dedicated venv.")
    except ImportError:
        print("  [MISSING] PyTorch is not installed yet.")

    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / (1024**3)
        print(f"  System RAM: {ram_gb:.1f} GB")
    except ImportError:
        pass


def check_assets(profile: str | None) -> None:
    print("\n=== 3. Dataset & External Assets ===")
    try:
        from utils.config import load_config

        cfg = load_config("configs/base.yaml", profile=profile)
        paths = cfg["resolved_paths"]
        print(f"  Active hardware profile: {cfg['selected_profile']} ({cfg['hardware'].get('description', '')})")
    except Exception as exc:
        print(f"  [WARN] Could not load configs/base.yaml ({exc}); using default relative paths.")
        dexycb = REPO_ROOT / os.environ.get("DEXYCB_DIR", "dataset/dexycb")
        paths = {
            "subject_dir": dexycb / "20200709-subject-01",
            "calibration_dir": dexycb / "calibration",
            "models_dir": dexycb / "models",
            "mano_dir": REPO_ROOT / os.environ.get("MANO_DIR", "dataset/mano"),
            "hamer_ckpt_dir": REPO_ROOT / os.environ.get("HAMER_CKPT_DIR", "checkpoints/hamer"),
        }

    # Check raw tarball presence in Docs/dataset as helpful reminder
    raw_tar = REPO_ROOT / "Docs" / "dataset" / "20200709-subject-01.tar.gz"
    if raw_tar.exists():
        size_gb = raw_tar.stat().st_size / (1024**3)
        print(f"  [INFO]    Found raw archive: Docs/dataset/20200709-subject-01.tar.gz ({size_gb:.2f} GB)")

    crops_env = os.environ.get("DEXYCB_CROPS_DIR")
    crops_ok = bool(crops_env and (Path(crops_env) / "valid_frames.parquet").exists())
    if crops_ok:
        print(f"  [OK]      Compact crops pack staged: {crops_env}")

    subject_dir: Path = paths["subject_dir"]
    if subject_dir.exists():
        seqs = [p for p in subject_dir.iterdir() if p.is_dir()]
        print(f"  [OK]      DexYCB Subject-01 extracted: {subject_dir} ({len(seqs)} sequences)")
    elif not crops_ok:
        print(f"  [MISSING] DexYCB Subject-01 not extracted yet: {subject_dir}")

    calib_dir: Path = paths["calibration_dir"]
    if calib_dir.exists() and (calib_dir / "intrinsics").exists():
        print(f"  [OK]      DexYCB calibration/ found: {calib_dir}")
    else:
        print(f"  [MISSING] DexYCB calibration/ (intrinsics, extrinsics, mano betas): {calib_dir}")

    models_dir: Path = paths["models_dir"]
    if models_dir.exists() and any(models_dir.iterdir()):
        n_models = sum(1 for p in models_dir.iterdir() if p.is_dir())
        print(f"  [OK]      DexYCB YCB 3D models/ found: {models_dir} ({n_models} object folders)")
    else:
        print(f"  [MISSING] DexYCB models/ (20 YCB 3D meshes): {models_dir}")

    mano_dir: Path = paths["mano_dir"]
    right_ok = (mano_dir / "MANO_RIGHT.pkl").exists()
    left_ok = (mano_dir / "MANO_LEFT.pkl").exists()
    if right_ok and left_ok:
        print(f"  [OK]      MANO_RIGHT.pkl & MANO_LEFT.pkl found: {mano_dir}")
    else:
        print(
            f"  [MISSING] MANO model files in {mano_dir} "
            f"(MANO_RIGHT.pkl={'OK' if right_ok else 'MISSING'}, MANO_LEFT.pkl={'OK' if left_ok else 'MISSING'})"
        )

    hamer_dir: Path = paths["hamer_ckpt_dir"]
    has_ckpt = hamer_dir.exists() and any(hamer_dir.rglob("*.ckpt"))
    if has_ckpt:
        print(f"  [OK]      HaMeR checkpoint found under: {hamer_dir}")
    else:
        print(f"  [MISSING] Pretrained HaMeR checkpoint (.ckpt) under: {hamer_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 0 environment and dataset assets.")
    parser.add_argument("--profile", type=str, default=None, help="Hardware profile from configs/base.yaml")
    args = parser.parse_args()

    check_packages()
    check_hardware()
    check_assets(args.profile)
    print("\nTip: Override asset folders on HPC/Colab via env vars: DEXYCB_DIR, MANO_DIR, HAMER_CKPT_DIR.\n")


if __name__ == "__main__":
    main()
