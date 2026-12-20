"""Unit tests for Track 3 (Part 3 — HOINet, Differentiable MANO, Multi-Task Losses, and Trainer).

Compatible with both `unittest` and `pytest` (runs 100% locally on CPU without Drive/W&B/MANO .pkl):
    python -m unittest discover -s tests -v
    pytest tests/test_part3_hoi.py -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.hoi_net import (
    LATENT_DIM,
    DifferentiableDexYCBMano,
    HOINet,
    HandPoseHead,
    MockViTBackbone,
    build_hoi_model,
    rotmat_to_quat_torch,
)
from models.hoi_trainer import (
    CachedFeatureDataset,
    extract_trainable_state_dict,
    load_hoi_checkpoint,
    run_hoi_training,
)
from models.losses import (
    HOIMultiTaskLoss,
    build_hoi_loss,
    compute_rotation_loss,
    load_ycb_point_bank,
    load_ycb_surface_bank,
)
from utils.config import load_config
from utils.geometry import quat_to_rotmat_torch, rot6d_to_rotmat_torch


def _make_synthetic_batch(batch_size: int = 4, seed: int = 42) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(batch_size, 4, generator=g), dim=-1)
    R = quat_to_rotmat_torch(q)
    t = torch.tensor([[0.05, -0.02, 0.65]], dtype=torch.float32).repeat(batch_size, 1)
    j_rel = torch.randn(batch_size, 21, 3, generator=g) * 0.04
    j_rel[:, 0, :] = 0.0
    K = torch.tensor(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=torch.float32
    ).unsqueeze(0).repeat(batch_size, 1, 1)
    return {
        "image": torch.randn(batch_size, 3, 256, 256, generator=g),
        "crop_meta": torch.tensor([[0.08, -0.03, 0.30, 0.55, 0.45, 0.25, 0.75]]).repeat(batch_size, 1),
        "intrinsics": K,
        "hand_joints_3d": j_rel + t.unsqueeze(1),
        "hand_joints_3d_rel": j_rel,
        "hand_joints_2d": torch.rand(batch_size, 21, 2, generator=g) * torch.tensor([500.0, 380.0]) + 50.0,
        "mano_pose": torch.randn(batch_size, 48, generator=g) * 0.15,
        "mano_trans": t.clone(),
        "mano_betas": torch.randn(batch_size, 10, generator=g) * 0.05,
        "is_left_hand": torch.tensor([i % 2 for i in range(batch_size)], dtype=torch.long),
        "obj_id": torch.tensor([(i % 20) + 1 for i in range(batch_size)], dtype=torch.long),
        "obj_class_idx": torch.tensor([i % 20 for i in range(batch_size)], dtype=torch.long),
        "obj_rotmat": R,
        "obj_quat": q,
        "obj_trans": t + 0.04,
        "rel_trans": torch.full((batch_size, 3), 0.04),
        "row_id": torch.arange(batch_size, dtype=torch.long),
    }


class _SyntheticHOIDataset(Dataset):
    def __init__(self, n: int = 8) -> None:
        self._batch = _make_synthetic_batch(n, seed=123)
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self._batch.items()}


class TestHOINetContractAndMath(unittest.TestCase):
    def test_locked_contract_shapes_and_3arg_signature(self) -> None:
        self.assertEqual(LATENT_DIM, 512)
        self.assertEqual(HOINet.LATENT_DIM, 512)

        batch = _make_synthetic_batch(4)
        model = HOINet(backbone=MockViTBackbone(), mano_layer=DifferentiableDexYCBMano(use_mock=True))

        # Track 4 (ContactNet) shared feature contract
        sf = model.extract_shared_features(batch["image"], batch["crop_meta"])
        self.assertEqual(tuple(sf.shape), (4, 512))

        # Exact 3-argument forward contract
        out3 = model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])
        expected_shapes = {
            "mano_pose": (4, 48),
            "mano_trans": (4, 3),
            "hand_joints_3d_rel": (4, 21, 3),
            "obj_trans": (4, 3),
            "obj_quat": (4, 4),
            "obj_rotmat": (4, 3, 3),
            "shared_feat": (4, 512),
            "hand_verts_3d": (4, 778, 3),
            "hand_joints_3d_mano": (4, 21, 3),
            "hand_joints_3d": (4, 21, 3),
        }
        for key, shape in expected_shapes.items():
            self.assertIn(key, out3)
            self.assertEqual(tuple(out3[key].shape), shape)

        # Wrist joint 0 of relative joints must be anchored strictly at (0, 0, 0)
        self.assertTrue(torch.allclose(out3["hand_joints_3d_rel"][:, 0], torch.zeros(4, 3), atol=1e-7))
        # Unit quaternion & proper SO(3) rotation matrix
        self.assertTrue(torch.allclose(out3["obj_quat"].norm(dim=-1), torch.ones(4), atol=1e-5))
        dets = torch.linalg.det(out3["obj_rotmat"])
        self.assertTrue(torch.allclose(dets, torch.ones(4), atol=1e-5))

    def test_cliff_depth_prior_and_cached_vit_rot6d_mode(self) -> None:
        # Exact initial depth = 0.65 m when head output is zero
        head = HandPoseHead(in_dim=32, use_cliff_trans=True, default_depth_m=0.65)
        with torch.no_grad():
            head.mlp[-1].weight.zero_()
            head.mlp[-1].bias.zero_()
        cm = torch.tensor([[0.20, -0.10, 0.30, 0.60, 0.40, 0.25, 0.75]])
        _, trans_r, _ = head(torch.randn(1, 32), cm, torch.tensor([1.0]))
        _, trans_l, _ = head(torch.randn(1, 32), cm, torch.tensor([-1.0]))
        self.assertAlmostEqual(trans_r[0, 2].item(), 0.65, places=5)
        self.assertAlmostEqual(trans_r[0, 0].item(), 0.20 * 0.65, places=5)
        self.assertAlmostEqual(trans_l[0, 0].item(), -0.20 * 0.65, places=5)

        # Cached ViT-H features (no image backbone required) + rot6d + hand_residual
        batch = _make_synthetic_batch(4)
        model = HOINet(
            backbone=None,
            mano_layer=DifferentiableDexYCBMano(use_mock=True),
            use_crop_meta=True,
            use_cliff_trans=True,
            obj_trans_mode="hand_residual",
            obj_rot_mode="rot6d",
        )
        cached = torch.randn(4, 1280, dtype=torch.float16)
        out = model(None, batch["crop_meta"], batch["obj_class_idx"], is_left_hand=batch["is_left_hand"], cached_vit_feat=cached)
        self.assertEqual(tuple(out["shared_feat"].shape), (4, 512))
        R_from_q = quat_to_rotmat_torch(out["obj_quat"])
        self.assertTrue(torch.allclose(R_from_q, out["obj_rotmat"], atol=1e-5))

    def test_rotmat_to_quat_differentiable_roundtrip(self) -> None:
        torch.manual_seed(7)
        r6 = torch.randn(32, 6, requires_grad=True)
        R = rot6d_to_rotmat_torch(r6)
        q = rotmat_to_quat_torch(R, canonical_positive_w=True)
        R_back = quat_to_rotmat_torch(q)
        self.assertTrue(torch.allclose(R, R_back, atol=1e-5))
        q.sum().backward()
        self.assertIsNotNone(r6.grad)
        self.assertTrue(torch.isfinite(r6.grad).all())


class TestFrozenBackboneAndGradients(unittest.TestCase):
    def test_backbone_and_mano_stay_frozen_while_all_heads_receive_grads(self) -> None:
        batch = _make_synthetic_batch(4)
        for cfg_path in ("configs/hoi_baseline.yaml", "configs/hoi_improved.yaml"):
            cfg = load_config(cfg_path, profile="cpu_debug")
            model = build_hoi_model(cfg, device="cpu", use_mock_backbone=True, use_mock_mano=True)
            criterion = build_hoi_loss(cfg, device="cpu", mano_layer=model.mano_layer, use_mock_ycb_points=True)

            model.train()
            self.assertFalse(model.backbone.training)
            self.assertFalse(model.mano_layer.training)

            preds = model(
                batch["image"],
                batch["crop_meta"],
                batch["obj_class_idx"],
                is_left_hand=batch["is_left_hand"],
                mano_betas=batch["mano_betas"],
            )
            total_loss, loss_dict = criterion(preds, batch)
            self.assertTrue(torch.isfinite(total_loss))
            self.assertGreater(loss_dict["total"], 0.0)
            total_loss.backward()

            for name, param in model.named_parameters():
                is_frozen = (
                    name.startswith("encoder.backbone.")
                    or name.startswith("mano_layer.")
                    or name.startswith("obj_rgb_encoder.backbone.")
                    or (model.obj_rgb_encoder is not None and model.obj_rgb_encoder.freeze_early and name.startswith("obj_rgb_encoder.stem."))
                )
                if is_frozen:
                    self.assertFalse(param.requires_grad, f"Expected frozen parameter: {name}")
                    self.assertIsNone(param.grad, f"Frozen parameter got gradient: {name}")
                else:
                    self.assertTrue(param.requires_grad, f"Expected trainable parameter: {name}")
                    self.assertIsNotNone(param.grad, f"Missing gradient on {name} ({cfg_path})")
                    self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}")


class TestHOIMultiTaskLoss(unittest.TestCase):
    def test_antipodal_rotation_invariance(self) -> None:
        torch.manual_seed(0)
        q_gt = torch.nn.functional.normalize(torch.randn(16, 4), dim=-1)
        q_pred = torch.nn.functional.normalize(torch.randn(16, 4), dim=-1)
        R_gt = quat_to_rotmat_torch(q_gt)
        R_pos = quat_to_rotmat_torch(q_pred)
        R_neg = quat_to_rotmat_torch(-q_pred)

        for mode in ("antipodal_mse", "geodesic", "rotmat"):
            l_pos = compute_rotation_loss(q_pred, q_gt, pred_rotmat=R_pos, gt_rotmat=R_gt, mode=mode)
            l_neg = compute_rotation_loss(-q_pred, q_gt, pred_rotmat=R_neg, gt_rotmat=R_gt, mode=mode)
            self.assertTrue(torch.allclose(l_pos, l_neg, atol=1e-6), f"Antipodal invariance failed for {mode}")

            l_id = compute_rotation_loss(q_gt, q_gt, pred_rotmat=R_gt, gt_rotmat=R_gt, mode=mode)
            l_flip = compute_rotation_loss(-q_gt, q_gt, pred_rotmat=R_gt, gt_rotmat=R_gt, mode=mode)
            self.assertLess(l_id.item(), 1e-6)
            self.assertLess(l_flip.item(), 1e-6)

    def test_add_point_cloud_reproj_and_penetration_terms(self) -> None:
        bank, nrms = load_ycb_surface_bank(use_mock=True, num_points=128)
        crit = HOIMultiTaskLoss(
            w_obj_points_add=5.0,
            w_reproj_2d=2.0,
            w_penetration=1.0,
            penetration_margin_m=0.0,
            use_symmetric_adds=True,
            obj_points_bank=bank,
            obj_normals_bank=nrms,
        )

        # 1. Exact 20 mm translation shift -> ADD = 0.020 m
        R = torch.eye(3).unsqueeze(0).expand(2, -1, -1)
        t_gt = torch.tensor([[0.0, 0.0, 0.70], [0.0, 0.0, 0.70]])
        t_shift = t_gt + torch.tensor([[0.02, 0.0, 0.0]])
        add_val, pts = crit._compute_add_point_loss(R, t_shift, R, t_gt, torch.tensor([0, 1]))
        self.assertAlmostEqual(add_val.item(), 0.02, places=4)

        # 2. 2D reprojection loss == 0 for exact projection
        K = torch.tensor([[[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]])
        j3 = torch.tensor([[[0.0, 0.0, 1.0], [0.1, -0.05, 1.0]]])
        j2_exact = torch.tensor([[[320.0, 240.0], [380.0, 210.0]]])
        self.assertAlmostEqual(crit._compute_reproj_2d_loss(j3, j2_exact, K).item(), 0.0, places=6)

        # 3. Size-invariant penetration check (fallback + exact-normal canonical max-PD path)
        large_obj_pts = bank[0:1] * 2.5 + torch.tensor([[[0.0, 0.0, 0.70]]])
        hv_outside = torch.zeros(1, 778, 3) + torch.tensor([[[0.25, 0.0, 0.70]]])
        hv_inside = torch.zeros(1, 778, 3) + torch.tensor([[[0.0, 0.0, 0.70]]])
        self.assertEqual(crit._compute_penetration_loss(hv_outside, large_obj_pts).item(), 0.0)
        self.assertGreater(crit._compute_penetration_loss(hv_inside, large_obj_pts).item(), 0.0)

        obj_t_req = torch.tensor([[0.0, 0.0, 0.70]], requires_grad=True)
        R_id = torch.eye(3).unsqueeze(0)
        cls0 = torch.tensor([0], dtype=torch.long)
        pen_out = crit._compute_penetration_loss(hv_outside, bank[0:1] + obj_t_req.unsqueeze(1), R_id, obj_t_req, cls0)
        pen_in = crit._compute_penetration_loss(hv_inside, bank[0:1] + obj_t_req.unsqueeze(1), R_id, obj_t_req, cls0)
        self.assertEqual(pen_out.item(), 0.0)
        self.assertGreater(pen_in.item(), 0.03)
        pen_in.backward()
        self.assertIsNotNone(obj_t_req.grad)
        self.assertTrue(torch.isfinite(obj_t_req.grad).all())


class TestTrainingAndCheckpointResume(unittest.TestCase):
    def test_cached_feature_dataset_wrapper(self) -> None:
        base_ds = _SyntheticHOIDataset(6)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "vit_pooled_train.npz"
            feats = np.random.randn(6, 1280).astype(np.float16)
            np.savez(str(npz_path), features=feats, row_ids=np.arange(6, dtype=np.int64))
            wrapped = CachedFeatureDataset(base_ds, npz_path)
            self.assertEqual(len(wrapped), 6)
            sample = wrapped[3]
            self.assertIn("cached_vit_feat", sample)
            self.assertEqual(tuple(sample["cached_vit_feat"].shape), (1280,))

    def test_train_save_and_resume_roundtrip(self) -> None:
        cfg = load_config("configs/hoi_improved.yaml", profile="cpu_debug")
        cfg["hardware"]["grad_accum_steps"] = 2

        model = build_hoi_model(cfg, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        criterion = build_hoi_loss(cfg, device="cpu", mano_layer=model.mano_layer, use_mock_ycb_points=True)
        loader = DataLoader(_SyntheticHOIDataset(8), batch_size=2, shuffle=False)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res1 = run_hoi_training(
                cfg=cfg,
                model=model,
                criterion=criterion,
                train_loader=loader,
                val_loader=loader,
                device=torch.device("cpu"),
                amp_dtype=None,
                output_dir=out_dir,
                epochs_override=2,
            )
            last_path = Path(res1["last_ckpt_path"])
            best_path = Path(res1["best_ckpt_path"])
            self.assertTrue(last_path.exists())
            self.assertTrue(best_path.exists())

            # Checkpoint must omit frozen backbone & MANO weights
            saved_state = extract_trainable_state_dict(model)
            self.assertFalse(any(k.startswith("encoder.backbone.") for k in saved_state))
            self.assertFalse(any(k.startswith("mano_layer.") for k in saved_state))

            # Fresh model restores exact trainable weights and resumes at epoch 3
            model_resumed = build_hoi_model(cfg, device="cpu", use_mock_backbone=True, use_mock_mano=True)
            start_ep, restored_best = load_hoi_checkpoint(last_path, model_resumed, map_location="cpu")
            self.assertEqual(start_ep, 3)
            self.assertAlmostEqual(restored_best, res1["best_metric"], places=5)
            for k, v in saved_state.items():
                self.assertTrue(torch.allclose(v, model_resumed.state_dict()[k]), f"Mismatch on resumed key: {k}")

            res2 = run_hoi_training(
                cfg=cfg,
                model=model_resumed,
                criterion=criterion,
                train_loader=loader,
                val_loader=loader,
                device=torch.device("cpu"),
                amp_dtype=None,
                output_dir=out_dir,
                resume_path=str(last_path),
                epochs_override=3,
            )
            self.assertEqual(len(res2["history"]), 1)
            self.assertEqual(res2["history"][0]["epoch"], 3)

    def test_eval_py_3arg_parity_and_evaluate_hoi_loader_integration(self) -> None:
        from eval import evaluate_hoi_loader

        batch = _make_synthetic_batch(4)
        for cfg_path in ("configs/hoi_baseline.yaml", "configs/hoi_improved.yaml"):
            cfg = load_config(cfg_path, profile="cpu_debug")
            model = build_hoi_model(cfg, device="cpu", use_mock_backbone=True, use_mock_mano=True)
            model.eval()
            with torch.no_grad():
                out3 = model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])
                out_full = model(
                    batch["image"],
                    batch["crop_meta"],
                    batch["obj_class_idx"],
                    is_left_hand=batch["is_left_hand"],
                    mano_betas=batch["mano_betas"],
                )
            for key in ("mano_pose", "mano_trans", "hand_joints_3d_rel", "obj_trans", "obj_quat", "obj_rotmat", "shared_feat"):
                self.assertTrue(
                    torch.allclose(out3[key], out_full[key], atol=1e-6),
                    f"3-arg vs full-arg mismatch on '{key}' in {cfg_path}",
                )

        # End-to-end check with Riccardo's `eval.py::evaluate_hoi_loader`
        class _MockGTMano:
            def __init__(self, diff_mano: DifferentiableDexYCBMano) -> None:
                self._m = diff_mano

            def forward_dexycb_pose(self, pose_m, betas, side="right"):
                p = torch.as_tensor(pose_m, dtype=torch.float32)
                b = torch.as_tensor(betas, dtype=torch.float32)
                is_l = torch.full((p.shape[0],), 1 if side == "left" else 0, dtype=torch.long)
                v, j = self._m(p[:, :48], p[:, 48:51], mano_betas=b, is_left_hand=is_l)
                return v.detach().numpy(), j.detach().numpy()

        class _MockYCB:
            def __init__(self) -> None:
                self.bank = load_ycb_point_bank(use_mock=True, num_points=64).numpy()

            def get_surface_points(self, ycb_id: int) -> np.ndarray:
                return self.bank[ycb_id - 1]

        cfg = load_config("configs/hoi_improved.yaml", profile="cpu_debug")
        model = build_hoi_model(cfg, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        loader = DataLoader(_SyntheticHOIDataset(4), batch_size=2, shuffle=False)
        summary, preds = evaluate_hoi_loader(
            model=model,
            loader=loader,
            gt_mano_layer=_MockGTMano(model.mano_layer),
            model_cache=_MockYCB(),
            device=torch.device("cpu"),
            skip_pd=True,
            collect_preds=True,
        )
        for metric in ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ", "ADD"):
            self.assertIn(metric, summary)
            self.assertTrue(np.isfinite(summary[metric]))
        self.assertIsNotNone(preds)
        self.assertEqual(preds["pred_hand_verts"].shape, (4, 778, 3))
        self.assertEqual(preds["pred_hand_joints"].shape, (4, 21, 3))
        self.assertEqual(preds["pred_obj_rotmat"].shape, (4, 3, 3))

    def test_nan_loss_guard_raises_floating_point_error(self) -> None:
        from models.hoi_trainer import build_optimizer_and_scheduler, train_one_epoch

        cfg = load_config("configs/hoi_baseline.yaml", profile="cpu_debug")
        model = build_hoi_model(cfg, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        opt, _ = build_optimizer_and_scheduler(model, cfg, total_epochs=1)
        loader = DataLoader(_SyntheticHOIDataset(2), batch_size=2)

        class _NaNCriterion(torch.nn.Module):
            def forward(self, preds, batch):
                return preds["mano_pose"].sum() * float("nan"), {"total": float("nan")}

        with self.assertRaises(FloatingPointError):
            train_one_epoch(model, _NaNCriterion(), loader, opt, None, torch.device("cpu"), None)

    def test_stage2_init_and_freeze_hand_keeps_hand_weights_exact(self) -> None:
        from models.hoi_trainer import init_hand_from_checkpoint

        cfg_v1 = load_config("configs/hoi_improved.yaml", profile="cpu_debug")
        cfg_v1["model"]["use_obj_rgb_branch"] = False
        cfg_v1["model"]["obj_use_hand_pose"] = False
        m1 = build_hoi_model(cfg_v1, device="cpu", use_mock_backbone=True, use_mock_mano=True)

        cfg_v2 = load_config("configs/hoi_improved.yaml", profile="cpu_debug")
        m2 = build_hoi_model(cfg_v2, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        crit = build_hoi_loss(cfg_v2, device="cpu", mano_layer=m2.mano_layer, use_mock_ycb_points=True)
        loader = DataLoader(_SyntheticHOIDataset(4), batch_size=2)

        with tempfile.TemporaryDirectory() as tmp:
            s1_path = Path(tmp) / "stage1.pth"
            torch.save({"model_state_dict": extract_trainable_state_dict(m1)}, s1_path)
            n_loaded = init_hand_from_checkpoint(s1_path, m2, freeze_hand=True, map_location="cpu")
            self.assertGreater(n_loaded, 10)

            hand_before = {k: v.clone() for k, v in m2.hand_pose_head.state_dict().items()}
            obj_before = {k: v.clone() for k, v in m2.object_pose_head.state_dict().items()}
            run_hoi_training(
                cfg=cfg_v2, model=m2, criterion=crit, train_loader=loader, val_loader=loader,
                device=torch.device("cpu"), amp_dtype=None, output_dir=Path(tmp), epochs_override=1,
            )
            for k, v in hand_before.items():
                self.assertTrue(torch.equal(v, m2.hand_pose_head.state_dict()[k]), f"Frozen hand changed: {k}")
            self.assertTrue(
                any(not torch.equal(v, m2.object_pose_head.state_dict()[k]) for k, v in obj_before.items()),
                "ObjectPoseHead did not update during Stage-2 training",
            )

    def test_eval_load_hoi_model_lazy_rebuilds_from_ckpt_model_cfg(self) -> None:
        import importlib.util
        from eval import _hoi_cfg_from_checkpoint, _load_hoi_model_lazy

        # Verify cached_only -> hamer restoration
        restored = _hoi_cfg_from_checkpoint({}, {"model_cfg": {"backbone_type": "cached_only", "dropout": 0.25}})
        self.assertEqual(restored["model"]["backbone_type"], "hamer")
        self.assertEqual(restored["model"]["dropout"], 0.25)

        # Save an improved HOINet and reload using ONLY base.yaml
        has_tv = importlib.util.find_spec("torchvision") is not None
        cfg_imp = load_config("configs/hoi_improved.yaml", profile="cpu_debug")
        cfg_imp["model"]["backbone_type"] = "mock"
        cfg_imp["model"]["obj_rgb_pretrained"] = False
        cfg_imp["model"]["use_obj_rgb_branch"] = has_tv
        m_src = build_hoi_model(cfg_imp, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        m_src.eval()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "hoi_imp_test.pth"
            torch.save(
                {
                    "model_state_dict": extract_trainable_state_dict(m_src),
                    "model_cfg": cfg_imp["model"],
                },
                ckpt_path,
            )
            cfg_base = load_config("configs/base.yaml", profile="cpu_debug")
            m_loaded = _load_hoi_model_lazy(cfg_base, str(ckpt_path), device=torch.device("cpu"))
            self.assertEqual(m_loaded.use_obj_rgb_branch, has_tv)
            self.assertTrue(m_loaded.obj_use_hand_pose)
            self.assertTrue(m_loaded.use_crop_meta)
            self.assertEqual(m_loaded.obj_trans_mode, "hand_residual")
            self.assertIsNone(m_loaded.mano_layer)

            # Corrupt checkpoint key should raise instead of silently ignoring
            bad_path = Path(tmp) / "bad.pth"
            torch.save(
                {
                    "model_state_dict": {"nonexistent_head.weight": torch.zeros(1)},
                    "model_cfg": cfg_imp["model"],
                },
                bad_path,
            )
            with self.assertRaises(RuntimeError):
                _load_hoi_model_lazy(cfg_base, str(bad_path), device=torch.device("cpu"))

    def test_diagnose_hoi_add_decomposition_math(self) -> None:
        import contextlib
        import io
        from scripts.diagnose_hoi_add import (
            decompose_add_sample,
            geodesic_angle_deg,
            print_diagnostic_report,
            summarize_diagnostics,
        )

        R_id = np.eye(3, dtype=np.float64)
        R_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_z180 = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.assertAlmostEqual(geodesic_angle_deg(R_id, R_id), 0.0, places=5)
        self.assertAlmostEqual(geodesic_angle_deg(R_z90, R_id), 90.0, places=4)
        self.assertAlmostEqual(geodesic_angle_deg(R_z180, R_id), 180.0, places=4)

        # Symmetric cube corners (radius ~ 50 mm): 180 deg Z rotation maps set onto itself -> ADD-S == 0!
        pts = np.array(
            [
                [0.05, 0.0, 0.0],
                [-0.05, 0.0, 0.0],
                [0.0, 0.05, 0.0],
                [0.0, -0.05, 0.0],
            ],
            dtype=np.float64,
        )
        gt_w = np.array([0.0, 0.0, 0.60])
        gt_t = np.array([0.0, 0.0, 0.65])

        # Pure 30 mm Z-shift inherited from wrist (rel offset exact!)
        pred_w = gt_w + np.array([0.0, 0.0, 0.030])
        pred_t = gt_t + np.array([0.0, 0.0, 0.030])
        d_trans = decompose_add_sample(R_id, pred_t, R_id, gt_t, pred_w, gt_w, pts, is_symmetric=False)
        self.assertAlmostEqual(d_trans["add"], 30.0, places=4)
        self.assertAlmostEqual(d_trans["trans_err"], 30.0, places=4)
        self.assertAlmostEqual(d_trans["add_rot_only"], 0.0, places=4)
        self.assertAlmostEqual(d_trans["rel_trans_err"], 0.0, places=4)
        self.assertAlmostEqual(d_trans["add_with_gt_wrist"], 0.0, places=4)

        # Pure 180 deg Z-flip on symmetric object: ADD = 100 mm, ADD-S = 0 mm
        d_sym = decompose_add_sample(R_z180, gt_t, R_id, gt_t, gt_w, gt_w, pts, is_symmetric=True)
        self.assertAlmostEqual(d_sym["add"], 100.0, places=4)
        self.assertAlmostEqual(d_sym["add_s"], 0.0, places=4)
        self.assertAlmostEqual(d_sym["rot_deg"], 180.0, places=4)

        summary = summarize_diagnostics(
            {"MPVPE": 42.0, "RRV": 20.0, "PAV": 6.0, "AUCV": 0.45, "MPJPE": 40.0, "RRJ": 15.0, "PAJ": 7.0, "AUCJ": 0.44, "ADD": 98.7, "PD": 1.8},
            [{"row_id": 1, "obj_id": 13, "is_left_hand": 0, "serial": "836212060125", "mpvpe": 42.0, "mpjpe": 40.0, "pd": 1.8, "pd_mean": 0.9, **d_sym}],
            object_diameters_mm={13: 100.0},
        )
        self.assertTrue(summary["baseline_check"]["MPVPE"]["beats_baseline"])
        self.assertFalse(summary["baseline_check"]["ADD"]["beats_baseline"])
        self.assertTrue(summary["baseline_check"]["PD"]["beats_baseline"])
        self.assertEqual(len(summary["per_object"]), 1)
        self.assertTrue(summary["per_object"][0]["symmetric"])

        # Verify report printing works for both finite PD and NaN (--skip-pd) without formatting errors
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_diagnostic_report(summary, ckpt_label="mock.pth")
        printed = buf.getvalue()
        self.assertIn("FAIL <<<", printed)
        self.assertIn("PASS", printed)

        summary_nan = summarize_diagnostics(
            {"MPVPE": 42.0, "RRV": 20.0, "PAV": 6.0, "AUCV": 0.45, "MPJPE": 40.0, "RRJ": 15.0, "PAJ": 7.0, "AUCJ": 0.44, "ADD": 98.7, "PD": float("nan")},
            [{"row_id": 1, "obj_id": 13, "is_left_hand": 0, "serial": "836212060125", "mpvpe": 42.0, "mpjpe": 40.0, "pd": float("nan"), "pd_mean": float("nan"), **d_sym}],
        )
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            print_diagnostic_report(summary_nan, ckpt_label="mock_skip_pd.pth")
        self.assertIn("SKIPPED", buf2.getvalue())

    def test_v4_allocentric_split_heads_gpu_aug_and_phys_projector(self) -> None:
        from eval import _hoi_cfg_from_checkpoint
        from models.hoi_net import PhysicalPenetrationProjector, crop_meta_to_ray_rotmat
        from models.hoi_trainer import apply_gpu_inplane_aug
        from models.losses import compute_rotation_loss

        # 1) _hoi_cfg_from_checkpoint must NOT leak newer YAML keys into older checkpoints
        old_v1 = {"model_cfg": {"backbone_type": "hamer", "use_crop_meta": True}}
        newer_yaml = {"model": {"backbone_type": "hamer", "use_obj_rgb_branch": True}}
        rebuilt = _hoi_cfg_from_checkpoint(newer_yaml, old_v1)
        self.assertNotIn("use_obj_rgb_branch", rebuilt["model"])

        # 2) crop_meta_to_ray_rotmat exact SO(3) & identity at principal point
        cm = torch.tensor([[0.0, 0.0, 0.3, 0.5, 0.5, 0.2, 0.8], [0.25, -0.15, 0.3, 0.7, 0.3, 0.2, 0.8]])
        R_ray = crop_meta_to_ray_rotmat(cm, 2, torch.device("cpu"))
        self.assertTrue(torch.allclose(R_ray[0], torch.eye(3), atol=1e-5))
        orth = R_ray.transpose(-1, -2) @ R_ray
        self.assertTrue(torch.allclose(orth, torch.eye(3).unsqueeze(0).expand(2, -1, -1), atol=1e-5))
        self.assertTrue(torch.allclose(torch.linalg.det(R_ray), torch.ones(2), atol=1e-5))

        # 3) PhysicalPenetrationProjector resolves 20 mm penetration and is no-op when non-penetrating
        bank, nrms = load_ycb_surface_bank(use_mock=True, num_points=256)
        proj = PhysicalPenetrationProjector(bank, nrms, steps=10, step_size=0.9, clearance_m=0.002, max_shift_m=0.08)
        cls0 = torch.tensor([0], dtype=torch.long)
        R_id = torch.eye(3).unsqueeze(0)
        obj_t_pen = torch.tensor([[0.0, 0.0, 0.70]])
        # Hand cluster sits near object center (deep inside ~40 mm sphere)
        hv_inside = torch.tensor([[[0.02, 0.0, 0.70]]]).expand(1, 778, 3).clone()
        t_fixed = proj(obj_t_pen, R_id, hv_inside, cls0)
        # Distance from hand to object center should increase past sphere radius (~0.04 m)
        dist_before = (hv_inside[:, 0] - obj_t_pen).norm().item()
        dist_after = (hv_inside[:, 0] - t_fixed).norm().item()
        self.assertGreater(dist_after, dist_before + 0.015)

        hv_outside = torch.tensor([[[0.25, 0.0, 0.70]]]).expand(1, 778, 3).clone()
        t_noop = proj(obj_t_pen, R_id, hv_outside, cls0)
        self.assertTrue(torch.allclose(t_noop, obj_t_pen, atol=1e-6))

        # 4) GPU 3D-consistent in-plane aug produces valid SO(3) R_aug and preserves object norms
        batch = _make_synthetic_batch(4)
        warped, aug_batch, R_aug = apply_gpu_inplane_aug(
            batch["image"], batch, device=torch.device("cpu"), rot_deg=45.0, scale_range=(0.9, 1.1), shift_frac=0.05, p=1.0
        )
        self.assertEqual(warped.shape, batch["image"].shape)
        self.assertIsNotNone(R_aug)
        self.assertTrue(torch.allclose(torch.linalg.det(R_aug), torch.ones(4), atol=1e-5))
        self.assertTrue(
            torch.allclose(aug_batch["rel_trans"].norm(dim=-1), batch["rel_trans"].norm(dim=-1), atol=1e-4)
        )

        # 5) Symmetry-masked rotation loss returns exact 0 when all samples masked out
        q_rand = torch.nn.functional.normalize(torch.randn(4, 4), dim=-1)
        R_a = torch.eye(3).unsqueeze(0).expand(4, -1, -1)
        zero_mask = torch.zeros(4, dtype=torch.bool)
        l_masked = compute_rotation_loss(q_rand, q_rand, pred_rotmat=R_a, gt_rotmat=-R_a, mode="rotmat", sample_mask=zero_mask)
        self.assertEqual(l_masked.item(), 0.0)

        # 6) End-to-end v4 HOINet + Stage-1 hand init transfer (512 hand heads -> 384 obj heads)
        from models.hoi_trainer import init_hand_from_checkpoint

        cfg_s1 = load_config("configs/hoi_improved.yaml", profile="cpu_debug")
        cfg_s1["model"]["use_obj_rgb_branch"] = False
        m_s1 = build_hoi_model(cfg_s1, device="cpu", use_mock_backbone=True, use_mock_mano=True)

        cfg_v4 = load_config("configs/hoi_v4_dinov2.yaml", profile="cpu_debug")
        cfg_v4["model"]["use_obj_rgb_branch"] = False  # keeps test runnable without timm/torchvision
        m_v4 = build_hoi_model(cfg_v4, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        with tempfile.TemporaryDirectory() as tmp:
            s1_ckpt = Path(tmp) / "s1.pth"
            torch.save({"model_state_dict": extract_trainable_state_dict(m_s1), "model_cfg": cfg_s1["model"]}, s1_ckpt)
            n_loaded = init_hand_from_checkpoint(s1_ckpt, m_v4, freeze_hand=True, map_location="cpu")
            self.assertGreater(n_loaded, 10)
        crit_v4 = build_hoi_loss(cfg_v4, device="cpu", mano_layer=m_v4.mano_layer, use_mock_ycb_points=True)
        out_tr = m_v4(
            batch["image"], batch["crop_meta"], batch["obj_class_idx"],
            is_left_hand=batch["is_left_hand"], mano_betas=batch["mano_betas"], aug_rotmat=R_aug,
        )
        loss_tr, _ = crit_v4(out_tr, aug_batch)
        loss_tr.backward()
        self.assertTrue(torch.isfinite(loss_tr))
        self.assertTrue(any(p.grad is not None for p in m_v4.object_pose_head.parameters()))
        self.assertTrue(all(p.grad is None for p in m_v4.hand_pose_head.parameters()))

        m_v4.eval()
        with torch.no_grad():
            out_ev = m_v4(batch["image"], batch["crop_meta"], batch["obj_class_idx"], is_left_hand=batch["is_left_hand"])
        self.assertIn("obj_trans_raw", out_ev)
        self.assertEqual(out_ev["obj_trans"].shape, (4, 3))

        # 7) Hybrid v5 check: exclude_ycb_ids skips hollow bowl (ID 13 -> cls 12), rotate_trans=False keeps obj_trans fixed, w_obj_rot_add flows grads
        cls_bowl = torch.tensor([12], dtype=torch.long)  # YCB ID 13 = 024_bowl
        t_bowl_unchanged = proj(obj_t_pen, R_id, hv_inside, cls_bowl)
        self.assertTrue(torch.allclose(t_bowl_unchanged, obj_t_pen, atol=1e-6))

        _, aug_rot_only, R_aug2 = apply_gpu_inplane_aug(
            batch["image"], batch, device=torch.device("cpu"), rot_deg=30.0, p=1.0, rotate_trans=False
        )
        self.assertIsNotNone(R_aug2)
        self.assertTrue(torch.allclose(aug_rot_only["obj_trans"], batch["obj_trans"], atol=1e-6))

        cfg_v5 = load_config("configs/hoi_v5_hybrid.yaml", profile="cpu_debug")
        cfg_v5["model"]["use_obj_rgb_branch"] = False
        m_v5 = build_hoi_model(cfg_v5, device="cpu", use_mock_backbone=True, use_mock_mano=True)
        m_v5.freeze_hand_modules()
        crit_v5 = build_hoi_loss(cfg_v5, device="cpu", mano_layer=m_v5.mano_layer, use_mock_ycb_points=True)
        out_v5 = m_v5(
            batch["image"], batch["crop_meta"], batch["obj_class_idx"],
            is_left_hand=batch["is_left_hand"], mano_betas=batch["mano_betas"], aug_rotmat=R_aug2,
        )
        loss_v5, ld_v5 = crit_v5(out_v5, aug_rot_only)
        self.assertGreater(ld_v5["obj_rot_add"], 0.0)
        loss_v5.backward()
        self.assertTrue(torch.isfinite(loss_v5))
        self.assertTrue(any(p.grad is not None for p in m_v5.object_pose_head.trans_mlp.parameters()))
        self.assertTrue(any(p.grad is not None for p in m_v5.object_pose_head.rot_mlp.parameters()))


if __name__ == "__main__":
    unittest.main()
