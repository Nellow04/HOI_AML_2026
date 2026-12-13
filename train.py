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
    parser.add_argument("--index-path", type=str, default=None, help="Optional path to valid_frames.parquet.")
    parser.add_argument(
        "--finetune-mode",
        type=str,
        default=None,
        choices=["decoder_only", "partial_vit", "full"],
        help="(task=hamer) Fine-tuning scope on Colab T4 16 GB.",
    )
    parser.add_argument("--unfreeze-last-n-blocks", type=int, default=None, help="(task=hamer) ViT tail blocks.")
    parser.add_argument("--drop-path-rate", type=float, default=None, help="(task=hamer) ViT DropPath rate for FT.")
    parser.add_argument("--ckpt-prefix", type=str, default=None, help="(task=hamer) Checkpoint filename prefix.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional train batch size override.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Optional gradient accumulation override.")
    parser.add_argument("--lr-head", type=float, default=None, help="(task=hamer) Decoder head LR override.")
    parser.add_argument("--lr-backbone", type=float, default=None, help="(task=hamer) Backbone LR override.")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional cap on train batches (smoke test).")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Optional cap on val batches (smoke test).")
    # --- task=contact (Part 4) — same flags as `python -m models.contact_trainer` ---
    parser.add_argument("--hoi-checkpoint", type=str, default=None, help="(task=contact) Frozen HOINet weights.")
    parser.add_argument("--contact-maps-path", type=str, default=None, help="(task=contact) contact_maps.npz.")
    parser.add_argument("--loss-type", type=str, default=None, choices=["bce", "weighted_bce", "focal_dice"],
                        help="(task=contact) Class-imbalance loss.")
    parser.add_argument("--pos-weight-mode", type=str, default=None, choices=["scalar", "per_vertex"],
                        help="(task=contact) weighted_bce pos_weight mode.")
    parser.add_argument("--use-obj-embedding", action=argparse.BooleanOptionalAction, default=None,
                        help="(task=contact) Concat object-class embedding.")
    parser.add_argument("--use-rel-pose", action=argparse.BooleanOptionalAction, default=None,
                        help="(task=contact) Concat predicted relative hand-object pose.")
    parser.add_argument("--no-cache", action="store_true", help="(task=contact) Train on images, not cached features.")
    parser.add_argument("--lr", type=float, default=None, help="(task=contact) Head learning rate.")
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

    if args.task == "contact":
        # contact_trainer owns its W&B run (p4_contact_* name, ablation meta) and checkpoints
        from models.contact_trainer import train_contact

        train_contact(cfg, args)
        return

    run_name = args.run_name
    if args.task == "hamer":
        from models.hamer_trainer import ensure_p2_wandb_run_name

        ft_mode = args.finetune_mode or cfg.get("hamer", {}).get("finetune_mode", "partial_vit")
        run_name = ensure_p2_wandb_run_name(run_name, finetune_mode=ft_mode, seed=seed)

    run = init_wandb(cfg, run_name=run_name, enabled=not args.no_wandb, offline=args.wandb_offline)
    try:
        if args.task == "hamer":
            from models.hamer_trainer import train_hamer_from_config

            result = train_hamer_from_config(
                cfg=cfg,
                device=device,
                amp_dtype=amp_dtype,
                resume=args.resume,
                index_path=args.index_path,
                finetune_mode=args.finetune_mode,
                unfreeze_last_n_blocks=args.unfreeze_last_n_blocks,
                drop_path_rate=args.drop_path_rate,
                ckpt_prefix=args.ckpt_prefix,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                lr_head=args.lr_head,
                lr_backbone=args.lr_backbone,
                max_train_batches=args.max_train_batches,
                max_val_batches=args.max_val_batches,
                wandb_run=run,
            )
            print(
                f"[train.py] HaMeR fine-tuning complete | best_metric={result['best_metric']:.3f} | "
                f"best_ckpt={result['best_ckpt_path']}"
            )
        else:
            raise NotImplementedError(
                f"Training loop for task '{args.task}' will be implemented in Phases 3-4."
            )
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
