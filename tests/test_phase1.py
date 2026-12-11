"""Unit tests for Phase 1 core math, metrics, visibility filtering, and s0-unseen split logic.

Run from repo root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.splits import assign_hamer_s0_unseen_splits
from utils.geometry import (
    YCB_CLASSES,
    YCB_SYMMETRIC_IDS,
    compute_hand_bbox,
    count_visible_joints,
    procrustes_align,
    project_points_3d_to_2d,
    quat_to_rotmat_np,
    quat_to_rotmat_torch,
    rot6d_to_rotmat_torch,
    rotmat_to_quat_np,
)
from utils.metrics import (
    HOIMetricAccumulator,
    compute_add,
    compute_auc_pck,
    compute_contact_metrics,
    compute_mpjpe,
    compute_paj,
    compute_rrj,
)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q.astype(np.float32)


class TestGeometry(unittest.TestCase):
    def test_rotmat_quat_roundtrip_np_and_torch(self) -> None:
        rng = np.random.default_rng(123)
        for _ in range(50):
            R = _random_so3(rng)
            q = rotmat_to_quat_np(R, canonical_positive_w=True)
            self.assertGreaterEqual(q[0], 0.0)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=5)

            R_np = quat_to_rotmat_np(q)
            R_th = quat_to_rotmat_torch(torch.from_numpy(q)).numpy()
            np.testing.assert_allclose(R_np, R, atol=1e-5)
            np.testing.assert_allclose(R_th, R, atol=1e-5)

    def test_rot6d_produces_valid_so3(self) -> None:
        torch.manual_seed(0)
        r6 = torch.randn(16, 6)
        R = rot6d_to_rotmat_torch(r6)
        eye = torch.eye(3).unsqueeze(0).expand(16, -1, -1)
        orth_err = (R.transpose(-1, -2) @ R - eye).abs().max().item()
        dets = torch.linalg.det(R)
        self.assertLess(orth_err, 1e-5)
        self.assertTrue(torch.allclose(dets, torch.ones_like(dets), atol=1e-5))

    def test_procrustes_recovers_similarity_transform_and_blocks_reflection(self) -> None:
        rng = np.random.default_rng(7)
        gt = rng.normal(size=(21, 3)).astype(np.float32) * 50.0
        R = _random_so3(rng)
        scale = 1.35
        trans = np.array([120.0, -45.0, 880.0], dtype=np.float32)
        pred = (gt @ R.T) * scale + trans

        aligned = procrustes_align(pred, gt, with_scale=True)
        np.testing.assert_allclose(aligned, gt, atol=1e-3)

        # Reflection must NOT be inverted to exact 0 error (det(R) must stay +1)
        reflected = gt.copy()
        reflected[:, 0] *= -1.0
        aligned_refl = procrustes_align(reflected, gt, with_scale=True)
        err = float(np.linalg.norm(aligned_refl - gt, axis=-1).mean())
        self.assertGreater(err, 5.0)

    def test_projection_visibility_and_bbox(self) -> None:
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        pts = np.array([[0.0, 0.0, 1.0], [0.1, -0.05, 1.0]], dtype=np.float32)
        uv = project_points_3d_to_2d(pts, K)
        np.testing.assert_allclose(uv[0], [320.0, 240.0], atol=1e-4)
        np.testing.assert_allclose(uv[1], [380.0, 210.0], atol=1e-4)

        j2d = np.full((21, 2), -10.0, dtype=np.float32)
        self.assertEqual(count_visible_joints(j2d, 640, 480), 0)
        j2d[0] = [100.0, 200.0]
        j2d[5] = [160.0, 260.0]
        j2d[9] = [130.0, 230.0]
        self.assertEqual(count_visible_joints(j2d, 640, 480), 3)
        cx, cy, box = compute_hand_bbox(j2d, 640, 480, scale_factor=1.5)
        self.assertAlmostEqual(cx, 130.0, places=3)
        self.assertAlmostEqual(cy, 230.0, places=3)
        self.assertAlmostEqual(box, 90.0, places=3)


class TestMetrics(unittest.TestCase):
    def test_hand_metrics_shift_vs_procrustes(self) -> None:
        rng = np.random.default_rng(42)
        gt_j = rng.normal(size=(21, 3)).astype(np.float32) * 30.0
        shift = np.array([10.0, 0.0, 0.0], dtype=np.float32)  # exact 10 mm global shift
        pred_j = gt_j + shift

        self.assertAlmostEqual(compute_mpjpe(pred_j, gt_j), 10.0, places=4)
        self.assertAlmostEqual(compute_rrj(pred_j, gt_j), 0.0, places=4)
        self.assertAlmostEqual(compute_paj(pred_j, gt_j), 0.0, places=3)

    def test_auc_pck_bounds(self) -> None:
        self.assertAlmostEqual(compute_auc_pck(np.zeros(100), max_thresh_mm=50.0), 1.0, places=5)
        self.assertAlmostEqual(compute_auc_pck(np.full(100, 100.0), max_thresh_mm=50.0), 0.0, places=5)
        # Constant error at 25 mm -> step function at 25/50 -> AUC = 0.5
        self.assertAlmostEqual(compute_auc_pck(np.full(100, 25.0), max_thresh_mm=50.0), 0.5, places=2)

    def test_add_and_contact_metrics_and_accumulator(self) -> None:
        rng = np.random.default_rng(99)
        pts = rng.normal(size=(200, 3)).astype(np.float32) * 0.05  # meters
        R = _random_so3(rng)
        t_gt = np.array([0.0, 0.0, 0.8], dtype=np.float32)
        t_pred = np.array([0.02, 0.0, 0.8], dtype=np.float32)  # 20 mm shift
        add_mm = compute_add(R, t_pred, R, t_gt, pts, symmetric=False, m_to_mm=True)
        self.assertAlmostEqual(add_mm, 20.0, places=3)

        gt_bin = np.array([1, 1, 0, 0, 0], dtype=np.float32)
        pred_p = np.array([0.9, 0.4, 0.8, 0.1, 0.2], dtype=np.float32)
        # At thresh 0.5: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5, IoU=1/3
        cm = compute_contact_metrics(pred_p, gt_bin, threshold=0.5)
        self.assertAlmostEqual(cm["precision"], 0.5, places=5)
        self.assertAlmostEqual(cm["recall"], 0.5, places=5)
        self.assertAlmostEqual(cm["f1"], 0.5, places=5)
        self.assertAlmostEqual(cm["iou"], 1.0 / 3.0, places=5)

        acc = HOIMetricAccumulator()
        gv = rng.normal(size=(778, 3)).astype(np.float32) * 0.05
        gj = rng.normal(size=(21, 3)).astype(np.float32) * 0.05
        acc.update_hand(gv + 0.01, gv, gj + 0.01, gj, m_to_mm=True)
        acc.update_object(R, t_pred, R, t_gt, pts, symmetric=False, m_to_mm=True)
        summary = acc.summarize()
        self.assertAlmostEqual(summary["MPVPE"], float(np.sqrt(3.0) * 10.0), places=3)
        self.assertAlmostEqual(summary["RRV"], 0.0, places=3)
        self.assertAlmostEqual(summary["PAV"], 0.0, places=2)
        self.assertAlmostEqual(summary["ADD"], 20.0, places=3)


class TestS0UnseenSplitLogic(unittest.TestCase):
    def test_exact_80_10_10_split_without_leakage(self) -> None:
        # Simulate Subject 01's 100 scenes: 20 grasped objects x 5 trials
        obj_ids = [i for i in range(1, 22) if i != 18]  # 20 objects
        self.assertEqual(len(obj_ids), 20)

        fake_seqs = []
        counter = 0
        for obj_idx, obj_id in enumerate(obj_ids):
            for trial in range(5):
                fake_seqs.append(
                    {
                        "seq_name": f"20200709_{counter:06d}",
                        "active_ycb_id": obj_id,
                        "active_ycb_name": YCB_CLASSES[obj_id],
                        "mano_side": "right" if obj_idx % 2 == 0 else "left",
                    }
                )
                counter += 1

        train_seqs, val_seqs, test_seqs = assign_hamer_s0_unseen_splits(fake_seqs, seed=42)

        self.assertEqual(len(train_seqs), 80)
        self.assertEqual(len(val_seqs), 10)
        self.assertEqual(len(test_seqs), 10)
        # Zero sequence overlap across splits
        s_tr = {s["seq_name"] for s in train_seqs}
        s_va = {s["seq_name"] for s in val_seqs}
        s_te = {s["seq_name"] for s in test_seqs}
        self.assertEqual(len(s_tr & s_va), 0)
        self.assertEqual(len(s_tr & s_te), 0)
        self.assertEqual(len(s_va & s_te), 0)
        # Every Val and Test scene must be an unseen 5th trial (trial_idx == 4)
        self.assertTrue(all(s["trial_idx"] == 4 for s in val_seqs + test_seqs))
        # Balanced handedness across Val and Test
        self.assertEqual(sum(s["mano_side"] == "right" for s in val_seqs), 5)
        self.assertEqual(sum(s["mano_side"] == "right" for s in test_seqs), 5)
        # Balanced symmetric objects across Val and Test
        sym_va = sum(s["active_ycb_id"] in YCB_SYMMETRIC_IDS for s in val_seqs)
        sym_te = sum(s["active_ycb_id"] in YCB_SYMMETRIC_IDS for s in test_seqs)
        self.assertLessEqual(abs(sym_va - sym_te), 1)
        # Verify notebook JSON is valid
        nb_path = REPO_ROOT / "notebooks" / "colab_runner.ipynb"
        with nb_path.open("r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 6)


class TestChumpyFreeManoLoader(unittest.TestCase):
    def test_strips_chumpy_ch_objects_into_pure_numpy(self) -> None:
        import pickle
        import tempfile
        import types

        from utils.mano_utils import ensure_chumpy_free_mano_pkl

        # Create temporary fake `chumpy.ch.Ch` and `chumpy.reordering.Select` classes
        fake_pkg = types.ModuleType("chumpy")
        fake_mod = types.ModuleType("chumpy.ch")
        fake_reord = types.ModuleType("chumpy.reordering")

        class FakeCh:
            def __init__(self, arr: np.ndarray) -> None:
                self.x = arr

        class FakeSelect:
            def __init__(self, a: object, idxs: np.ndarray, preferred_shape: tuple[int, ...]) -> None:
                self.a = a
                self.idxs = idxs
                self.preferred_shape = preferred_shape

        FakeCh.__module__ = "chumpy.ch"
        FakeCh.__name__ = "Ch"
        FakeCh.__qualname__ = "Ch"
        FakeSelect.__module__ = "chumpy.reordering"
        FakeSelect.__name__ = "Select"
        FakeSelect.__qualname__ = "Select"
        fake_mod.Ch = FakeCh
        fake_reord.Select = FakeSelect
        sys.modules["chumpy"] = fake_pkg
        sys.modules["chumpy.ch"] = fake_mod
        sys.modules["chumpy.reordering"] = fake_reord

        try:
            v_tmpl = np.ones((778, 3), dtype=np.float64)
            shapedirs_full = np.arange(778 * 3 * 12, dtype=np.float64).reshape(778, 3, 12)
            expected_shapedirs = shapedirs_full[:, :, :10]
            flat_idxs = np.arange(shapedirs_full.size).reshape(778, 3, 12)[:, :, :10].ravel()
            payload = {
                "v_template": FakeCh(v_tmpl),
                "shapedirs": FakeSelect(FakeCh(shapedirs_full), flat_idxs, (778, 3, 10)),
                "f": np.zeros((1538, 3), dtype=np.int32),
            }
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "MANO_RIGHT.pkl"
                cache = Path(tmp) / "clean"
                with src.open("wb") as f:
                    pickle.dump(payload, f)

                # Remove fake `chumpy` from sys.modules so standard pickle.load WOULD fail!
                del sys.modules["chumpy.reordering"]
                del sys.modules["chumpy.ch"]
                del sys.modules["chumpy"]

                with self.assertRaises(ModuleNotFoundError):
                    with src.open("rb") as f:
                        pickle.load(f)

                clean_path = ensure_chumpy_free_mano_pkl(src, cache_dir=cache)
                with clean_path.open("rb") as f:
                    loaded = pickle.load(f)

                self.assertIsInstance(loaded["v_template"], np.ndarray)
                self.assertIsInstance(loaded["shapedirs"], np.ndarray)
                self.assertEqual(loaded["shapedirs"].shape, (778, 3, 10))
                np.testing.assert_allclose(loaded["v_template"], v_tmpl)
                np.testing.assert_allclose(loaded["shapedirs"], expected_shapedirs)
        finally:
            sys.modules.pop("chumpy.reordering", None)
            sys.modules.pop("chumpy.ch", None)
            sys.modules.pop("chumpy", None)


if __name__ == "__main__":
    unittest.main()
