"""Unified evaluation entrypoint (Lab 3 structure — Colab-first, hardware-agnostic).

Remember Lab 4 best practice: tune on `val`, evaluate on `test` only once at the end!

Usage examples:
    python eval.py --task hamer_pretrained --split val --profile colab_t4
    python eval.py --task hoi --checkpoint checkpoints/hoi_best.pth --split test --profile colab_t4
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HOI_AML_2026 models.")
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
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pth).")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from utils.config import load_config
    from utils.seed import get_amp_dtype, get_device, set_seed

    cfg = load_config(args.config, profile=args.profile)

    set_seed(cfg.get("experiment", {}).get("seed", 42))
    device = get_device()
    amp_dtype = get_amp_dtype(cfg["hardware"]["precision"], device)

    print(
        f"[eval.py] task={args.task} | split={args.split} | profile={cfg['selected_profile']} | "
        f"device={device} | amp_dtype={amp_dtype} | checkpoint={args.checkpoint}"
    )

    raise NotImplementedError(
        f"Evaluation pipeline for task '{args.task}' will be implemented in Phases 2-4 "
        "after Phase 1 (Dataset & Metrics) is verified."
    )


if __name__ == "__main__":
    main()
