"""Unit tests for Milestone 2: `configs/hamer_eval.yaml`, `eval.py`, and `models/hamer_trainer.py`.

Covers:
  - `configs/hamer_eval.yaml` deep-merge over `configs/base.yaml`
  - `eval.py` loops for `hamer_pretrained`/`hamer`, `hoi` (lazy), `contact` (lazy)
  - Exact `--save-preds <path.npz>` key/shape/dtype contract for `scripts/render_qualitative.py`
  - Markdown + LaTeX formatting for Tables 1, 2, and 3
  - `models/hamer_trainer.py`: `HaMeRFineTuneLoss`, `partial_vit`/`decoder_only` modes,
    `last.pth`/`best.pth` atomic saving, `--resume` restoration, and `p2_hamer_` W&B prefix.

Run from repository root:
    pytest tests/test_part2_eval_train.py -v
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
import trimesh
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval as eval_mod
from data.transforms import build_crop_meta
from models.hamer_trainer import (
    HaMeRFineTuneLoss,
    ensure_p2_wandb_run_name,
    run_hamer_training_loop,
)
from models.hamer_wrapper import HaMeRWrapper
from tests.test_part2_hamer import DummyManoLayer, TINY_HEAD_CFG, TINY_VIT_CFG
from utils.config import load_config
from utils.geometry import project_points_3d_to_2d


class _DummyGtManoLayer:
    """Fast synthetic stand-in for `DexYCBManoLayer` matching its exact `forward_dexycb_pose` API."""

    def __init__(self) -> None:
        rng = np.random.default_rng(101)
        self._v_right = (rng.normal(size=(778, 3)) * 0.035).astype(np.float32)
        self._j_right = (rng.normal(size=(21, 3)) * 0.035).astype(np.float32)
        self._j_right[0] = 0.0

    def forward_dexycb_pose(self, pose_m, betas, side: str = "right"):
        arr = pose_m.detach().cpu().numpy() if isinstance(pose_m, torch.Tensor) else np.asarray(pose_m)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        B = arr.shape[0]
        transl = arr[:, 48:51].astype(np.float32)
        base_v = self._v_right.copy()
        base_j = self._j_right.copy()
        if side == "left":
            base_v[:, 0] *= -1.0
            base_j[:, 0] *= -1.0
        verts = base_v[None, :, :] + transl[:, None, :]
        joints = base_j[None, :, :] + transl[:, None, :]
        if single:
            return verts[0], joints[0]
        return verts, joints


class _DummyYCBModelCache:
    """Minimal watertight box cache matching `YCBModelCache.get_surface_points` & `get_mesh`."""

    def __init__(self) -> None:
        self._mesh = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
        pts, _ = trimesh.sample.sample_surface(self._mesh, 256, seed=42)
        self._pts = np.asarray(pts, dtype=np.float32)

    def get_surface_points(self, ycb_id: int) -> np.ndarray:
        return self._pts

    def get_mesh(self, ycb_id: int) -> trimesh.Trimesh:
        return self._mesh


class _SyntheticHOIDataset(Dataset):
    """Produces batches honoring the exact locked `DexYCBHOIDataset` contract (ACTION_PLAN §5.1)."""

    def __init__(self, n_samples: int = 8) -> None:
        self.n_samples = n_samples
        self.gt_mano = _DummyGtManoLayer()
        self.K = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(1000 + idx)
        is_left = idx % 2
        side = "left" if is_left else "right"
        pose_48 = np.zeros(48, dtype=np.float32)
        trans = np.array([0.05 if is_left else -0.05, -0.02, 0.80], dtype=np.float32)
        betas = np.zeros(10, dtype=np.float32)
        pose_51 = np.concatenate([pose_48, trans], axis=0)
        _, j3d = self.gt_mano.forward_dexycb_pose(pose_51, betas, side=side)
        j2d = project_points_3d_to_2d(j3d, self.K)
        j3d_rel = j3d - j3d[0:1]

        cx, cy, box_size = float(j2d[0, 0]), float(j2d[0, 1]), 160.0
        cmeta = build_crop_meta(cx, cy, box_size, self.K, img_w=640, img_h=480, flipped=bool(is_left))

        obj_R = np.eye(3, dtype=np.float32)
        obj_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        obj_t = trans + np.array([0.0, 0.0, 0.04], dtype=np.float32)
        contact_mask = np.zeros(778, dtype=np.float32)
        contact_mask[:80] = 1.0

        return {
            "image": torch.randn(3, 256, 256, generator=gen),
            "crop_meta": torch.from_numpy(cmeta),
            "intrinsics": torch.from_numpy(self.K.copy()),
            "hand_joints_3d": torch.from_numpy(j3d),
            "hand_joints_3d_rel": torch.from_numpy(j3d_rel),
            "hand_joints_2d": torch.from_numpy(j2d),
            "mano_pose": torch.from_numpy(pose_48),
            "mano_trans": torch.from_numpy(trans),
            "mano_betas": torch.from_numpy(betas),
            "is_left_hand": torch.tensor(is_left, dtype=torch.long),
            "obj_id": torch.tensor(1, dtype=torch.long),
            "obj_class_idx": torch.tensor(0, dtype=torch.long),
            "obj_rotmat": torch.from_numpy(obj_R),
            "obj_quat": torch.from_numpy(obj_q),
            "obj_trans": torch.from_numpy(obj_t),
            "rel_trans": torch.from_numpy(obj_t - j3d[0]),
            "row_id": torch.tensor(100 + idx, dtype=torch.long),
            "contact_mask": torch.from_numpy(contact_mask),
        }


# ==============================================================================
# 1. Config Override Tests
# ==============================================================================

def test_hamer_eval_yaml_overrides_base_cleanly() -> None:
    cfg = load_config("configs/hamer_eval.yaml", profile="colab_t4")
    assert cfg["dataset"]["canonical_right_hand"] is True
    assert cfg["hamer"]["gradient_checkpointing"] is True
    assert cfg["hamer"]["finetune_mode"] == "partial_vit"
    assert cfg["hamer"]["finetune_drop_path_rate"] == 0.0
    assert cfg["wandb"]["run_prefix"] == "p2_hamer_"
    assert cfg["wandb"]["entity"] == "nello-politecnico-di-torino"
    assert cfg["checkpointing"]["keep_best_metric"] == "val/mpvpe"
    assert cfg["selected_profile"] == "colab_t4"
    # Inherited base.yaml keys stay intact
    assert cfg["dataset"]["crop_size"] == 256
    assert cfg["dataset"]["split_strategy"] == "hamer_s0_unseen"


# ==============================================================================
# 2. Evaluation Loops, `--save-preds` Contract, Lazy Imports & Table Formatting
# ==============================================================================

def test_eval_hamer_loader_and_save_preds_contract() -> None:
    ds = _SyntheticHOIDataset(n_samples=6)
    loader = DataLoader(ds, batch_size=3, shuffle=False)
    model = HaMeRWrapper(
        ckpt_dir=None,
        mano_dir=None,
        device="cpu",
        freeze_backbone=True,
        load_weights=False,
        backbone_cfg=TINY_VIT_CFG,
        head_cfg=TINY_HEAD_CFG,
        mano_layer=DummyManoLayer(),
    )

    summary, preds = eval_mod.evaluate_hamer_loader(
        model=model,
        loader=loader,
        gt_mano_layer=ds.gt_mano,
        device=torch.device("cpu"),
        amp_dtype=None,
        collect_preds=True,
    )

    for key in (
        "MPVPE",
        "RRV",
        "PAV",
        "AUCV",
        "MPJPE",
        "RRJ",
        "PAJ",
        "AUCJ",
        "wrist_err_x_mm",
        "wrist_err_y_mm",
        "wrist_err_z_mm",
        "wrist_err_norm_mm",
        "mpvpe_right",
        "mpjpe_right",
        "mpvpe_left",
        "mpjpe_left",
    ):
        assert np.isfinite(summary[key]), f"Expected finite {key}"
    assert summary["num_right"] == 3.0
    assert summary["num_left"] == 3.0
    diag_str = eval_mod.format_hand_diagnostics_summary(summary)
    assert "|dz|=" in diag_str and "Right (n=3)" in diag_str and "Left (n=3)" in diag_str
    assert np.isnan(summary["ADD"])
    assert np.isnan(summary["PD"])
    assert summary["num_samples"] == 6.0
    assert preds is not None

    with tempfile.TemporaryDirectory() as tmp:
        out_npz = eval_mod.save_qualitative_predictions(
            Path(tmp) / "hamer_val_preds.npz",
            **preds,
        )
        loaded = np.load(str(out_npz))
        expected_keys = {
            "row_ids",
            "pred_hand_verts",
            "pred_hand_joints",
            "pred_obj_rotmat",
            "pred_obj_trans",
            "mpjpe",
            "mpvpe",
            "add",
            "pd",
        }
        assert set(loaded.files) == expected_keys
        assert loaded["row_ids"].shape == (6,)
        assert loaded["row_ids"].dtype == np.int64
        assert loaded["pred_hand_verts"].shape == (6, 778, 3)
        assert loaded["pred_hand_joints"].shape == (6, 21, 3)
        assert loaded["pred_obj_rotmat"].shape == (6, 3, 3)
        assert loaded["pred_obj_trans"].shape == (6, 3)
        assert loaded["mpjpe"].shape == (6,)
        assert loaded["mpvpe"].shape == (6,)
        assert loaded["add"].shape == (6,)
        assert loaded["pd"].shape == (6,)
        # Ensure scripts/render_qualitative.py best/worst ranking (`mpjpe + add`) is finite
        assert np.all(np.isfinite(loaded["mpjpe"] + loaded["add"]))

    # Verify Table 1 & Table 2 Markdown/LaTeX formatters
    row = {"model": "HaMeR-pretrained", **summary}
    t1_md = eval_mod.format_table1_markdown([row])
    t1_tex = eval_mod.format_table1_latex([row])
    t2_md = eval_mod.format_table2_markdown([row, eval_mod.TABLE2_BASELINE_ROW])
    t2_tex = eval_mod.format_table2_latex([row, eval_mod.TABLE2_BASELINE_ROW])

    assert "HaMeR-pretrained" in t1_md and "MPVPE" in t1_md and "AUCJ" in t1_md
    assert "\\toprule" in t1_tex and "\\bottomrule" in t1_tex
    assert "| NA | NA |" in t2_md
    assert "Baseline" in t2_md and "96.90" in t2_md
    assert "NA & NA" in t2_tex


def test_eval_hoi_and_contact_loaders_and_lazy_imports() -> None:
    ds = _SyntheticHOIDataset(n_samples=4)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    # 1) Mock HOINet matching ACTION_PLAN §5.1 Locked Contract
    class MockHOINet(nn.Module):
        def forward(self, image, crop_meta, obj_class_idx):
            B = image.shape[0]
            return {
                "mano_pose": torch.zeros(B, 48),
                "mano_trans": torch.tensor([[0.0, 0.0, 0.80]]).expand(B, -1),
                "hand_joints_3d_rel": torch.zeros(B, 21, 3),
                "obj_trans": torch.tensor([[0.0, 0.0, 0.84]]).expand(B, -1),
                "obj_quat": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(B, -1),
                "shared_feat": torch.zeros(B, 512),
            }

    hoi_summary, hoi_preds = eval_mod.evaluate_hoi_loader(
        model=MockHOINet(),
        loader=loader,
        gt_mano_layer=ds.gt_mano,
        model_cache=_DummyYCBModelCache(),
        device=torch.device("cpu"),
        collect_preds=True,
    )
    for key in ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ", "ADD", "PD"):
        assert np.isfinite(hoi_summary[key]), f"Non-finite HOI metric {key}"
    assert hoi_preds is not None
    assert hoi_preds["add"].shape == (4,)
    assert hoi_preds["pd"].shape == (4,)

    # 2) Mock ContactNet matching ACTION_PLAN §5.1 Locked Contract
    class MockContactNet(nn.Module):
        def forward(self, image, crop_meta, obj_class_idx):
            B = image.shape[0]
            logits = torch.full((B, 778), -5.0)
            logits[:, :80] = 5.0  # Exact match to synthetic GT contact_mask
            return logits

    c_summary, c_preds = eval_mod.evaluate_contact_loader(
        model=MockContactNet(),
        loader=loader,
        device=torch.device("cpu"),
        threshold=0.5,
        collect_preds=True,
    )
    assert c_summary["precision"] == pytest.approx(1.0, abs=1e-5)
    assert c_summary["recall"] == pytest.approx(1.0, abs=1e-5)
    assert c_summary["f1"] == pytest.approx(1.0, abs=1e-5)
    assert c_summary["iou"] == pytest.approx(1.0, abs=1e-5)
    assert c_preds is not None and c_preds["pred_contact_probs"].shape == (4, 778)

    t3_md = eval_mod.format_table3_markdown([{"model": "ContactNet", **c_summary}])
    t3_tex = eval_mod.format_table3_latex([{"model": "ContactNet", **c_summary}])
    assert "F1-Score" in t3_md and "1.0000" in t3_md
    assert "ContactNet" in t3_tex

    # 3) Lazy imports fail cleanly only when hoi/contact tasks are invoked before merging Tracks 3 & 4
    with pytest.raises(ImportError, match="models/hoi_net.py"):
        eval_mod._load_hoi_model_lazy({}, checkpoint_path="dummy.pth", device=torch.device("cpu"))
    # Track 4 (models/contact_net.py) is merged: the import succeeds and a missing checkpoint fails cleanly
    with pytest.raises(FileNotFoundError):
        eval_mod._load_contact_model_lazy({}, checkpoint_path="dummy.pth", device=torch.device("cpu"))


# ==============================================================================
# 3. Part 2B HaMeR Fine-Tuning, Atomic Checkpointing & `--resume`
# ==============================================================================

def test_hamer_finetune_loop_checkpoint_and_resume() -> None:
    train_ds = _SyntheticHOIDataset(n_samples=6)
    val_ds = _SyntheticHOIDataset(n_samples=4)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    model = HaMeRWrapper(
        ckpt_dir=None,
        mano_dir=None,
        device="cpu",
        freeze_backbone=True,
        load_weights=False,
        backbone_cfg=TINY_VIT_CFG,
        head_cfg=TINY_HEAD_CFG,
        mano_layer=DummyManoLayer(),
    )

    assert ensure_p2_wandb_run_name(None, "partial_vit", 42) == "p2_hamer_partial_vit_s42"
    assert ensure_p2_wandb_run_name("exp01", "partial_vit", 42) == "p2_hamer_exp01"
    assert ensure_p2_wandb_run_name("p2_hamer_exp01", "partial_vit", 42) == "p2_hamer_exp01"

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "checkpoints"

        # 1) Initial 2-epoch run with partial ViT unfreezing + gradient checkpointing + grad_accum=2
        res1 = run_hamer_training_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            gt_mano_layer=train_ds.gt_mano,
            output_dir=out_dir,
            device=torch.device("cpu"),
            amp_dtype=None,
            epochs=2,
            finetune_mode="partial_vit",
            unfreeze_last_n_blocks=1,
            gradient_checkpointing=True,
            drop_path_rate=0.0,
            grad_accum_steps=2,
            ckpt_prefix="hamer_ft",
        )
        last_ckpt = Path(res1["last_ckpt_path"])
        best_ckpt = Path(res1["best_ckpt_path"])
        assert last_ckpt.exists()
        assert best_ckpt.exists()
        assert len(res1["history"]) == 2
        assert np.isfinite(res1["best_metric"])

        # 2) Verify `best.pth` loads straight into a fresh `HaMeRWrapper` (`eval.py --task hamer` flow)
        reloaded = HaMeRWrapper(
            ckpt_dir=None,
            mano_dir=None,
            device="cpu",
            freeze_backbone=True,
            checkpoint_path=best_ckpt,
            load_weights=True,
            backbone_cfg=TINY_VIT_CFG,
            head_cfg=TINY_HEAD_CFG,
            mano_layer=DummyManoLayer(),
            strict_load=True,
        )
        assert reloaded.loaded_checkpoint_path == best_ckpt

        # 3) Resume from `last.pth` up to epoch 3 (must run ONLY epoch 3!)
        model_resumed = HaMeRWrapper(
            ckpt_dir=None,
            mano_dir=None,
            device="cpu",
            freeze_backbone=True,
            load_weights=False,
            backbone_cfg=TINY_VIT_CFG,
            head_cfg=TINY_HEAD_CFG,
            mano_layer=DummyManoLayer(),
        )
        res2 = run_hamer_training_loop(
            model=model_resumed,
            train_loader=train_loader,
            val_loader=val_loader,
            gt_mano_layer=train_ds.gt_mano,
            output_dir=out_dir,
            device=torch.device("cpu"),
            amp_dtype=None,
            epochs=3,
            finetune_mode="partial_vit",
            unfreeze_last_n_blocks=1,
            gradient_checkpointing=True,
            drop_path_rate=0.0,
            grad_accum_steps=2,
            ckpt_prefix="hamer_ft",
            resume_path=last_ckpt,
        )
        assert len(res2["history"]) == 1
        assert res2["history"][0]["epoch"] == 3


def test_cli_entrypoints_help_flags() -> None:
    """Smoke-check `eval.py --help` and `train.py --help` execute cleanly."""
    for script in ("eval.py", "train.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
