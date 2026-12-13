"""Unit tests for Part 4 — ContactNet, contact losses, trainer and Figure 5 renderer.

Everything runs on CPU with a `MockHOINet` honoring the locked HOINet contract
(`LATENT_DIM = 512`, `extract_shared_features`, `forward -> dict`), so the tests do not
depend on Track 3 (`models/hoi_net.py`) being merged.

Run from repository root:
    pytest tests/test_part4_contact.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.contact_net import (  # noqa: E402
    NUM_MANO_VERTICES,
    ContactLoss,
    ContactNet,
    build_contact_loss,
    build_contact_model,
    compute_pos_weight_from_masks,
    scalar_pos_weight_from_ratio,
    sigmoid_focal_loss,
    soft_dice_loss,
)
from models.contact_trainer import (  # noqa: E402
    ContactFeatureDataset,
    build_feature_cache,
    ensure_p4_wandb_run_name,
    evaluate_contact_split,
    run_contact_training_loop,
    sweep_contact_thresholds,
    train_contact,
)
from utils.metrics import compute_contact_metrics  # noqa: E402

B = 4
CROP = 32


class MockHOINet(nn.Module):
    """Tiny HOINet stand-in with BatchNorm + Dropout (to verify they stay frozen)."""

    LATENT_DIM = 512

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        self.proj = nn.Sequential(nn.Linear(8 + 7, self.LATENT_DIM), nn.Dropout(0.5))
        self.hand_head = nn.Linear(self.LATENT_DIM, 48 + 3)
        self.obj_emb = nn.Embedding(21, 8)
        self.obj_head = nn.Linear(self.LATENT_DIM + 8, 3 + 4)

    def extract_shared_features(self, image: torch.Tensor, crop_meta: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.backbone(image), crop_meta], dim=-1))

    def forward(self, image, crop_meta, obj_class_idx, is_left_hand=None):
        self.last_is_left_hand = is_left_hand
        feat = self.extract_shared_features(image, crop_meta)
        hand = self.hand_head(feat)
        obj = self.obj_head(torch.cat([feat, self.obj_emb(obj_class_idx)], dim=-1))
        return {
            "mano_pose": hand[:, :48],
            "mano_trans": hand[:, 48:51],
            "hand_joints_3d_rel": torch.zeros(feat.shape[0], 21, 3),
            "obj_trans": obj[:, :3],
            "obj_quat": obj[:, 3:7],
            "shared_feat": feat,
        }


def _dummy_batch(b: int = B, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "image": torch.randn(b, 3, CROP, CROP, generator=g),
        "crop_meta": torch.randn(b, 7, generator=g),
        "obj_class_idx": torch.randint(0, 21, (b,), generator=g),
        "contact_mask": (torch.rand(b, NUM_MANO_VERTICES, generator=g) < 0.1055).float(),
        "is_left_hand": torch.randint(0, 2, (b,), generator=g),
        "row_id": torch.arange(b) + seed * 100,
    }


class _DummyContactDataset(Dataset):
    def __init__(self, n: int = 12, seed: int = 0) -> None:
        self.items = [{k: v[0] for k, v in _dummy_batch(1, seed=seed + i).items()} for i in range(n)]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


ABLATIONS = [
    dict(use_obj_embedding=False, use_rel_pose=False),
    dict(use_obj_embedding=True, use_rel_pose=False),
    dict(use_obj_embedding=False, use_rel_pose=True),
    dict(use_obj_embedding=True, use_rel_pose=True),
]


# ------------------------------------------------------------------------------
# ContactNet: shapes + freezing guarantees
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("abl", ABLATIONS)
def test_contact_net_output_shapes(abl):
    model = ContactNet(MockHOINet(), **abl)
    batch = _dummy_batch()
    out = model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])
    assert out["contact_logits"].shape == (B, NUM_MANO_VERTICES)
    assert out["shared_feat"].shape == (B, 512)
    probs = model.predict_probs(batch["image"], batch["crop_meta"], batch["obj_class_idx"])
    assert probs.shape == (B, NUM_MANO_VERTICES)
    assert torch.all((probs >= 0) & (probs <= 1))


def test_prior_bias_initialization():
    model = ContactNet(MockHOINet(), prior_prob=0.1055)
    assert torch.allclose(torch.sigmoid(model.classifier.bias), torch.full((NUM_MANO_VERTICES,), 0.1055), atol=1e-5)


@pytest.mark.parametrize("loss_type", ["bce", "weighted_bce", "focal_dice"])
@pytest.mark.parametrize("abl", ABLATIONS)
def test_zero_gradients_reach_frozen_hoi_net(loss_type, abl):
    hoi = MockHOINet()
    model = ContactNet(hoi, **abl)
    model.train()
    batch = _dummy_batch()
    logits = model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])["contact_logits"]
    loss, _ = ContactLoss(loss_type)(logits, batch["contact_mask"])
    loss.backward()

    assert all(not p.requires_grad for p in hoi.parameters())
    assert all(p.grad is None for p in hoi.parameters()), "frozen HOINet received gradients"
    head_grads = [p.grad for p in model.trainable_parameters()]
    assert head_grads and all(g is not None for g in head_grads)
    assert not any(n.startswith("hoi_net.") for n, p in model.named_parameters() if p.requires_grad)


def test_train_override_keeps_hoi_in_eval_and_bn_stats_fixed():
    hoi = MockHOINet()
    model = ContactNet(hoi)
    hoi.train()  # even if someone flips it ...
    model.train()  # ... ContactNet.train() must put it back to eval
    assert model.training and model.head.training
    assert not hoi.training and all(not m.training for m in hoi.modules())

    bn = hoi.backbone[1]
    mean_before, var_before = bn.running_mean.clone(), bn.running_var.clone()
    batch = _dummy_batch()
    for _ in range(3):
        model(batch["image"] * 5 + 3, batch["crop_meta"], batch["obj_class_idx"])
    assert torch.equal(bn.running_mean, mean_before) and torch.equal(bn.running_var, var_before)

    # Dropout in the frozen HOINet is inactive -> deterministic features in train mode
    f1 = model.extract_features(batch["image"], batch["crop_meta"])["shared_feat"]
    f2 = model.extract_features(batch["image"], batch["crop_meta"])["shared_feat"]
    assert torch.equal(f1, f2)


def test_trainable_state_dict_excludes_hoi_and_roundtrips():
    model = ContactNet(MockHOINet(), use_obj_embedding=True, use_rel_pose=True)
    sd = model.trainable_state_dict()
    assert sd and not any(k.startswith("hoi_net.") for k in sd)
    other = ContactNet(MockHOINet(), use_obj_embedding=True, use_rel_pose=True)
    other.load_trainable_state_dict(sd, strict=True)
    for k, v in other.trainable_state_dict().items():
        assert torch.equal(v, sd[k])
    # eval.py path: full load_state_dict(strict=False) with head-only keys
    res = ContactNet(MockHOINet(), use_obj_embedding=True, use_rel_pose=True).load_state_dict(sd, strict=False)
    assert not res.unexpected_keys and all(k.startswith("hoi_net.") for k in res.missing_keys)


def test_forward_from_features_matches_full_forward():
    model = ContactNet(MockHOINet(), use_obj_embedding=True, use_rel_pose=True).eval()
    batch = _dummy_batch()
    full = model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])["contact_logits"]
    feats = model.extract_features(batch["image"], batch["crop_meta"], batch["obj_class_idx"])
    cached = model.forward_from_features(feats["shared_feat"], batch["obj_class_idx"], feats["geo_feat"])
    assert torch.allclose(full, cached, atol=1e-6)


def test_is_left_hand_is_forwarded_to_hoi_net():
    hoi = MockHOINet()
    model = ContactNet(hoi, use_rel_pose=True)
    batch = _dummy_batch()
    model(batch["image"], batch["crop_meta"], batch["obj_class_idx"], is_left_hand=batch["is_left_hand"])
    assert torch.equal(hoi.last_is_left_hand, batch["is_left_hand"])
    model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])  # eval.py 3-argument form
    assert hoi.last_is_left_hand is None


def test_load_frozen_hoi_net_uses_checkpoint_model_cfg(tmp_path, monkeypatch):
    """hoi_best.pth architecture (model_cfg) must override the baseline defaults; cached_only -> hamer."""
    import types

    from models.contact_net import hoi_cfg_from_checkpoint, load_frozen_hoi_net

    seen = {}

    def fake_build_hoi_model(cfg, device="cpu", attach_mano=True):
        seen["model"] = dict(cfg["model"])
        seen["attach_mano"] = attach_mano
        return MockHOINet()

    monkeypatch.setitem(sys.modules, "models.hoi_net", types.SimpleNamespace(build_hoi_model=fake_build_hoi_model))
    ref = MockHOINet()
    ckpt_path = tmp_path / "hoi_best.pth"
    torch.save({"model_state_dict": ref.state_dict(),
                "model_cfg": {"backbone_type": "cached_only", "use_crop_meta": True, "obj_rot_mode": "rot6d"}},
               ckpt_path)

    hoi = load_frozen_hoi_net({"model": {"use_crop_meta": False}, "contact": {}}, ckpt_path)
    assert seen["model"] == {"backbone_type": "hamer", "use_crop_meta": True, "obj_rot_mode": "rot6d"}
    assert seen["attach_mano"] is False
    assert not hoi.training and all(not p.requires_grad for p in hoi.parameters())
    for k, v in ref.state_dict().items():
        assert torch.equal(hoi.state_dict()[k], v)
    # No checkpoint metadata -> cfg untouched (copy, not in place)
    base = {"model": {"use_crop_meta": False}}
    assert hoi_cfg_from_checkpoint(base, {"state_dict": {}})["model"] == {"use_crop_meta": False}


def test_build_contact_model_with_injected_hoi():
    cfg = {"contact": {"use_obj_embedding": True, "head": {"hidden_dims": [64]}}}
    model = build_contact_model(cfg, hoi_net=MockHOINet())
    batch = _dummy_batch()
    assert model(batch["image"], batch["crop_meta"], batch["obj_class_idx"])["contact_logits"].shape == (B, 778)


# ------------------------------------------------------------------------------
# Losses
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("loss_type", ["bce", "weighted_bce", "focal_dice"])
def test_all_losses_finite_and_differentiable(loss_type):
    logits = torch.randn(B, NUM_MANO_VERTICES, requires_grad=True)
    target = (torch.rand(B, NUM_MANO_VERTICES) < 0.1).float()
    loss, comps = ContactLoss(loss_type)(logits.half(), target)  # fp16 logits are upcast internally
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert comps


def test_weighted_bce_upweights_missed_contacts():
    target = torch.zeros(1, NUM_MANO_VERTICES)
    target[:, :80] = 1.0
    logits = torch.full_like(target, -3.0)  # predicts "no contact" everywhere
    bce, _ = ContactLoss("bce")(logits, target)
    wbce, _ = ContactLoss("weighted_bce", pos_weight=8.48)(logits, target)
    assert wbce > bce * 3


def test_scalar_pos_weight_matches_phase1_ratio():
    assert scalar_pos_weight_from_ratio(0.1055) == pytest.approx(8.4787, abs=1e-3)
    assert ContactLoss("weighted_bce").pos_weight.item() == pytest.approx(8.4787, abs=1e-3)


def test_pos_weight_from_masks_scalar_and_per_vertex():
    masks = torch.zeros(100, NUM_MANO_VERTICES)
    masks[:50, 0] = 1  # vertex 0 touched in 50% of frames
    masks[:10, 1] = 1  # vertex 1 touched in 10%
    pv = compute_pos_weight_from_masks(masks, mode="per_vertex", max_weight=50.0)
    assert pv.shape == (NUM_MANO_VERTICES,)
    assert pv[0].item() == pytest.approx(1.0) and pv[1].item() == pytest.approx(9.0)
    assert pv[2].item() == pytest.approx(50.0)  # never touched: 100 / eps -> clipped to max_weight
    sc = compute_pos_weight_from_masks(masks, mode="scalar", max_weight=1e9)
    assert sc.ndim == 0 and sc.item() == pytest.approx((77800 - 60) / 60)
    logits = torch.randn(3, NUM_MANO_VERTICES)
    loss, _ = ContactLoss("weighted_bce", pos_weight=pv)(logits, masks[:3])
    assert torch.isfinite(loss)


def test_focal_reduces_to_bce_and_dice_perfect_prediction():
    logits = torch.randn(2, NUM_MANO_VERTICES)
    target = (torch.rand(2, NUM_MANO_VERTICES) < 0.2).float()
    fl = sigmoid_focal_loss(logits, target, alpha=None, gamma=0.0).mean()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    assert torch.allclose(fl, bce, atol=1e-6)
    perfect = (target * 2 - 1) * 30.0
    assert soft_dice_loss(perfect, target).item() < 1e-3
    assert soft_dice_loss(-perfect, target).item() > 0.95


def test_build_contact_loss_from_config():
    assert build_contact_loss({"loss_type": "weighted_bce", "loss": {"pos_weight": 5.0}}).pos_weight.item() == 5.0
    fd = build_contact_loss({"loss_type": "focal_dice", "loss": {"focal_alpha": 0.75, "dice_weight": 2.0}})
    assert fd.focal_alpha == 0.75 and fd.dice_weight == 2.0
    with pytest.raises(ValueError):
        ContactLoss("hinge")


# ------------------------------------------------------------------------------
# Threshold sweep, feature cache, training loop, resume
# ------------------------------------------------------------------------------

def test_threshold_sweep_matches_compute_contact_metrics():
    rng = np.random.default_rng(0)
    gt = (rng.random((20, NUM_MANO_VERTICES)) < 0.1).astype(np.float32)
    probs = np.clip(0.6 * gt + 0.5 * rng.random(gt.shape), 0, 1).astype(np.float32)
    taus = [0.1, 0.3, 0.5, 0.7, 0.9]
    res = sweep_contact_thresholds(probs, gt, taus, select_metric="f1")
    assert [r["threshold"] for r in res["per_threshold"]] == taus
    for r in res["per_threshold"]:
        ref = compute_contact_metrics(probs, gt, threshold=r["threshold"])
        assert r["f1"] == pytest.approx(ref["f1"]) and r["iou"] == pytest.approx(ref["iou"])
    assert res["best"]["f1"] == max(r["f1"] for r in res["per_threshold"])
    with pytest.raises(ValueError):
        sweep_contact_thresholds(probs, gt, taus, select_metric="accuracy")


def test_feature_cache_dataset():
    model = ContactNet(MockHOINet(), use_rel_pose=True)
    loader = DataLoader(_DummyContactDataset(10), batch_size=4)
    cache = build_feature_cache(model, loader, torch.device("cpu"))
    assert cache["shared_feat"].shape == (10, 512)
    assert cache["geo_feat"].shape == (10, 3 + 4 + 48)
    assert cache["contact_mask"].dtype == torch.uint8 and cache["contact_mask"].shape == (10, 778)
    ds = ContactFeatureDataset(cache)
    assert len(ds) == 10 and set(ds[0]) >= {"shared_feat", "geo_feat", "obj_class_idx", "contact_mask"}


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("loss_type", ["bce", "weighted_bce", "focal_dice"])
def test_training_loop_checkpoints_and_resume(tmp_path, cached, loss_type):
    torch.manual_seed(0)
    hoi = MockHOINet()
    hoi_before = {k: v.clone() for k, v in hoi.state_dict().items()}
    model = ContactNet(hoi, use_obj_embedding=True, use_rel_pose=True, hidden_dims=(64,))
    device = torch.device("cpu")
    train_l = DataLoader(_DummyContactDataset(12, seed=0), batch_size=4, shuffle=True)
    val_l = DataLoader(_DummyContactDataset(8, seed=50), batch_size=4)
    if cached:
        train_l = DataLoader(ContactFeatureDataset(build_feature_cache(model, train_l, device)), batch_size=4)
        val_l = DataLoader(ContactFeatureDataset(build_feature_cache(model, val_l, device)), batch_size=4)

    head_before = {k: v.clone() for k, v in model.trainable_state_dict().items()}
    res = run_contact_training_loop(
        model, train_l, val_l, ContactLoss(loss_type), device, tmp_path, epochs=2, lr=1e-2,
        thresholds=[0.1, 0.3, 0.5], verbose=False,
    )
    assert Path(res["last_ckpt_path"]).exists() and Path(res["best_ckpt_path"]).exists()
    assert 0.0 <= res["best_metric"] <= 1.0 and res["best_threshold"] in (0.1, 0.3, 0.5)
    assert len(res["history"]) == 2
    for k, v in hoi.state_dict().items():
        assert torch.equal(v, hoi_before[k]), f"frozen HOINet tensor changed: {k}"
    assert any(not torch.equal(v, head_before[k]) for k, v in model.trainable_state_dict().items())

    ckpt = torch.load(res["last_ckpt_path"], map_location="cpu", weights_only=False)
    assert not any(k.startswith("hoi_net.") for k in ckpt["model_state_dict"])
    assert ckpt["epoch"] == 1 and "best_threshold" in ckpt and len(ckpt["val_sweep"]) == 3

    # Resume for one more epoch from contact_last.pth
    model2 = ContactNet(MockHOINet(), use_obj_embedding=True, use_rel_pose=True, hidden_dims=(64,))
    res2 = run_contact_training_loop(
        model2, train_l, val_l, ContactLoss(loss_type), device, tmp_path / "resumed", epochs=3,
        thresholds=[0.1, 0.3, 0.5], resume=res["last_ckpt_path"], verbose=False,
    )
    assert len(res2["history"]) == 1 and res2["history"][0]["epoch"] == 2


def test_evaluate_split_reports_all_contact_metrics():
    model = ContactNet(MockHOINet())
    summary, probs, gt = evaluate_contact_split(
        model, DataLoader(_DummyContactDataset(6), batch_size=3), ContactLoss("bce"), torch.device("cpu"),
        thresholds=[0.2, 0.5],
    )
    for k in ("precision", "recall", "f1", "iou"):
        assert f"{k}@0.5" in summary and f"{k}_best" in summary
    assert probs.shape == gt.shape == (6, 778)


def test_eval_py_contact_loader_compatibility():
    """`eval.py --task contact` calls model(images, crop_meta, obj_class_idx)['contact_logits']."""
    eval_mod = pytest.importorskip("eval")
    model = ContactNet(MockHOINet(), use_obj_embedding=True)
    summary, bundle = eval_mod.evaluate_contact_loader(
        model, DataLoader(_DummyContactDataset(6), batch_size=3), torch.device("cpu"), threshold=0.3, collect_preds=True
    )
    assert {"precision", "recall", "f1", "iou"} <= set(summary)
    assert bundle["pred_contact_probs"].shape == (6, 778)


def test_train_contact_refuses_test_split():
    with pytest.raises(ValueError, match="val only"):
        train_contact({"contact": {}}, SimpleNamespace(split="test"))


def test_wandb_run_name_prefix():
    assert ensure_p4_wandb_run_name("abc", {}, 0) == "p4_contact_abc"
    assert ensure_p4_wandb_run_name("p4_contact_x", {}, 0) == "p4_contact_x"
    name = ensure_p4_wandb_run_name(None, {"loss_type": "weighted_bce", "loss": {"pos_weight_mode": "per_vertex"},
                                           "use_obj_embedding": True}, 7)
    assert name == "p4_contact_weighted_bce_per_vertex_emb_s7"


def test_contact_config_merges_over_base():
    from utils.config import load_config

    cfg = load_config("configs/contact_net.yaml", profile="cpu_debug")
    c = cfg["contact"]
    assert c["loss_type"] in {"bce", "weighted_bce", "focal_dice"}
    assert c["latent_dim"] == 512 and min(c["threshold_sweep"]) == 0.1 and max(c["threshold_sweep"]) == 0.9
    assert "augmentation" in cfg["dataset"]  # base.yaml keys preserved
    # Must match Track 3 HOINet (configs/hoi_*.yaml): left hands are not flipped
    assert cfg["dataset"]["canonical_right_hand"] is False


# ------------------------------------------------------------------------------
# Figure 5 renderer (headless)
# ------------------------------------------------------------------------------

def test_visualize_contacts_render_headless(tmp_path):
    import matplotlib.pyplot as plt

    from scripts.visualize_contacts import (
        compute_view_frames,
        contact_error_categories,
        make_synthetic_hand_mesh,
        plot_contact_figure,
    )

    verts, faces = make_synthetic_hand_mesh(10, 16)
    rng = np.random.default_rng(0)
    gt = (verts[:, 2] > 0.01).astype(np.float32)
    pred = rng.random(len(verts))
    dst = tmp_path / "fig5.png"
    fig = plot_contact_figure(verts, faces, gt, pred, threshold=0.5, rgb_crop=np.zeros((32, 32, 3), np.uint8),
                              save_path=dst, dpi=60)
    plt.close(fig)
    assert dst.exists() and dst.stat().st_size > 1000

    fig = plot_contact_figure(verts, faces, gt_mask=gt, save_path=tmp_path / "gt_only.png", dpi=60)
    assert len(fig.axes) == 3  # 1 row (GT) x 3 views
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_contact_figure(verts, faces, gt_mask=gt[:-1])

    cats = contact_error_categories(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert cats.tolist() == [1, 2, 3, 0]

    # Joint-derived view frames are orthonormal; palm normal flips for left hands
    j = np.zeros((21, 3))
    j[5], j[17], j[9], j[2] = [1, 1, 0], [-1, 1, 0], [0, 1.2, 0], [1.5, 0.3, 0]
    fr_r = compute_view_frames(j, is_left=False)
    fr_l = compute_view_frames(j, is_left=True)
    for R in fr_r.values():
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
    assert np.allclose(fr_r["palmar"][2], [0, 0, 1]) and np.allclose(fr_l["palmar"][2], [0, 0, -1])
    assert fr_r["thumb side"][2] @ j[2] > 0


def test_visualize_contacts_demo_cli(tmp_path):
    from scripts.visualize_contacts import main

    main(["--mode", "demo", "--out-dir", str(tmp_path), "--dpi", "60"])
    assert (tmp_path / "fig5_demo.png").exists()


# ------------------------------------------------------------------------------
# Regression tests: eval.py / train.py integration
# ------------------------------------------------------------------------------

def _fake_hoi_module(monkeypatch):
    import types

    built = []

    def fake_build_hoi_model(cfg, device="cpu", attach_mano=True):
        m = MockHOINet()
        built.append(m)
        return m

    monkeypatch.setitem(sys.modules, "models.hoi_net", types.SimpleNamespace(build_hoi_model=fake_build_hoi_model))
    return built


def _save_head_ckpt(path, model, meta):
    from models.contact_trainer import build_warmup_cosine_scheduler, save_contact_checkpoint

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    save_contact_checkpoint(
        path, model, opt, build_warmup_cosine_scheduler(opt, 2), torch.amp.GradScaler("cpu", enabled=False),
        epoch=0, global_step=1, best_metric=0.5, best_threshold=0.4, meta=meta,
    )


def test_eval_loads_ablation_head_from_checkpoint_meta(tmp_path, monkeypatch):
    """A head trained with --use-obj-embedding --use-rel-pose must reload with the default YAML config."""
    eval_mod = pytest.importorskip("eval")
    built = _fake_hoi_module(monkeypatch)
    hoi_path = tmp_path / "hoi_mvp.pth"
    ref_hoi = MockHOINet()
    torch.save({"model_state_dict": ref_hoi.state_dict()}, hoi_path)

    contact_cfg = {"use_obj_embedding": True, "use_rel_pose": True, "head": {"hidden_dims": [64]}}
    from models.contact_net import contact_net_kwargs_from_cfg

    trained = ContactNet(ref_hoi, **contact_net_kwargs_from_cfg(contact_cfg))
    ckpt_path = tmp_path / "contact_best.pth"
    _save_head_ckpt(ckpt_path, trained, {
        "contact_cfg": contact_cfg, "hoi_checkpoint": str(hoi_path),
        "hoi_checkpoint_mtime": int(hoi_path.stat().st_mtime),
    })

    cfg = {"contact": {"hoi_checkpoint": str(tmp_path / "other_hoi.pth")}}  # YAML defaults: no emb, no rel-pose
    with pytest.warns(UserWarning, match="trained on"):
        model = eval_mod._load_contact_model_lazy(cfg, str(ckpt_path), torch.device("cpu"))
    assert model.use_obj_embedding and model.use_rel_pose and len(built) == 1

    trained.eval()
    batch = _dummy_batch()
    args = (batch["image"], batch["crop_meta"], batch["obj_class_idx"])
    assert torch.allclose(model(*args)["contact_logits"], trained(*args)["contact_logits"], atol=1e-6)


def test_contact_cfg_from_checkpoint_keeps_cfg_without_meta():
    from models.contact_net import contact_cfg_from_checkpoint

    cfg = {"contact": {"use_rel_pose": False, "hoi_checkpoint": "x.pth"}}
    out = contact_cfg_from_checkpoint(cfg, {"model_state_dict": {}})
    assert out["contact"] == cfg["contact"] and out is not cfg


def test_eval_contact_loader_forwards_is_left_hand():
    eval_mod = pytest.importorskip("eval")
    hoi = MockHOINet()
    model = ContactNet(hoi, use_rel_pose=True)
    eval_mod.evaluate_contact_loader(model, DataLoader(_DummyContactDataset(4), batch_size=4), torch.device("cpu"))
    assert hoi.last_is_left_hand is not None and hoi.last_is_left_hand.shape == (4,)


def test_feature_cache_tag_depends_on_data_and_cap(tmp_path):
    from models.contact_trainer import feature_cache_tag

    hoi = tmp_path / "hoi_mvp.pth"
    hoi.write_bytes(b"x")
    base = feature_cache_tag(hoi, "a.parquet", "c.npz", False, None)
    assert base.startswith("hoi_mvp_") and "_smoke" not in base
    assert base == feature_cache_tag(hoi, "a.parquet", "c.npz", False, None)
    others = {
        feature_cache_tag(hoi, "b.parquet", "c.npz", False, None),
        feature_cache_tag(hoi, "a.parquet", "c.npz", True, None),
        feature_cache_tag(hoi, "a.parquet", "c.npz", False, 2),
        feature_cache_tag(hoi, "a.parquet", "c.npz", False, 5),
    }
    assert base not in others and len(others) == 4
    assert feature_cache_tag(None, "a", "c", False, None).startswith("untrained_hoi_")


def test_train_py_dispatches_contact_task(monkeypatch):
    train_mod = pytest.importorskip("train")
    import models.contact_trainer as ct

    seen = {}
    monkeypatch.setattr(ct, "train_contact", lambda cfg, args: seen.update(cfg=cfg, args=args))
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--task", "contact", "--config", "configs/contact_net.yaml", "--profile", "cpu_debug",
        "--no-wandb", "--loss-type", "focal_dice", "--use-rel-pose", "--hoi-checkpoint", "h.pth",
    ])
    train_mod.main()
    a = seen["args"]
    assert a.loss_type == "focal_dice" and a.use_rel_pose is True and a.hoi_checkpoint == "h.pth"
    assert a.use_obj_embedding is None and "contact" in seen["cfg"]
