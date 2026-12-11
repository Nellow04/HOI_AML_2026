"""Unified training entrypoint (Lab 3 structure — Colab-first, hardware-agnostic).

Usage examples:
    python train.py --task hoi --config configs/base.yaml --profile colab_t4
    python train.py --task hoi --profile colab_t4 --resume /content/drive/MyDrive/HOI_AML_2026/checkpoints/hoi_last.pth
    python train.py --task contact --profile colab_t4
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HOI_AML_2026 models.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["hamer", "hoi", "contact"],
        help="Training task: 'hamer' (Part 2B), 'hoi' (Part 3), or 'contact' (Part 4).",
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Hardware profile (colab_t4 [default], colab_pro, local_3070, cpu_debug).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pth) to resume training after a Colab disconnect.",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Optional W&B run name.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument("--wandb-offline", action="store_true", help="Run W&B in offline mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from utils.config import load_config
    from utils.seed import get_amp_dtype, get_device, init_wandb, set_seed

    cfg = load_config(args.config, profile=args.profile)

    seed = cfg.get("experiment", {}).get("seed", 42)
    set_seed(seed)
    device = get_device()
    amp_dtype = get_amp_dtype(cfg["hardware"]["precision"], device)

    print(
        f"[train.py] task={args.task} | profile={cfg['selected_profile']} | "
        f"device={device} | amp_dtype={amp_dtype} | seed={seed} | resume={args.resume}"
    )

    run = init_wandb(cfg, run_name=args.run_name, enabled=not args.no_wandb, offline=args.wandb_offline)
    try:
        raise NotImplementedError(
            f"Training loop for task '{args.task}' will be implemented in Phases 2-4 "
            "after Phase 1 (Dataset & Metrics) is verified."
        )
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
