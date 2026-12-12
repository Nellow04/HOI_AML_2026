"""Unit tests for Milestone 1: `models/hamer_wrapper.py` contracts, geometry, and checkpoint loading.

Run from repository root:
    pytest tests/test_part2_hamer.py -v
"""

from __future__ import annotations

import pickle
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.transforms import build_crop_meta
from models.hamer_wrapper import (
    DEFAULT_MANO_HEAD_CFG,
    DEFAULT_VIT_H_CFG,
    HaMeRViT,
    HaMeRWrapper,
    MANOTransformerDecoderHead,
    cam_crop_to_crop_translation,
    cam_crop_to_full_calibrated,
    hamer_rot6d_to_rotmat,
    unflip_left_hand_3d,
)
from utils.geometry import project_points_3d_to_2d
from utils.mano_utils import DEXYCB_FINGERTIP_VERT_INDICES
from utils.metrics import HOIMetricAccumulator


# Lightweight configs for fast CPU unit tests (same 16x12 patch grid as full ViT-H!)
TINY_VIT_CFG = {
    "img_size": (256, 192),
    "patch_size": 16,
    "embed_dim": 64,
    "depth": 2,
    "num_heads": 4,
    "mlp_ratio": 2.0,
    "qkv_bias": True,
    "drop_path_rate": 0.1,
    "ratio": 1,
    "last_norm": True,
}

TINY_HEAD_CFG = {
    "num_hand_joints": 15,
    "joint_rep_type": "6d",
    "transformer_input": "zero",
    "ief_iters": 1,
    "dim": 48,
    "depth": 2,
    "heads": 4,
    "mlp_dim": 64,
    "dim_head": 16,
    "dropout": 0.0,
    "emb_dropout": 0.0,
    "norm": "layer",
    "context_dim": 64,
}


class DummyManoLayer(nn.Module):
    """Differentiable synthetic MANO stand-in returning (B, 778, 3) verts & (B, 21, 3) joints."""

    def __init__(self) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(7)
        base_verts = torch.randn(1, 778, 3, generator=gen) * 0.04
        base_joints = torch.randn(1, 21, 3, generator=gen) * 0.04
        base_joints[:, 0, :] = 0.0  # wrist at origin
        for tip_slot, vert_idx in zip((4, 8, 12, 16, 20), DEXYCB_FINGERTIP_VERT_INDICES):
            base_joints[:, tip_slot, :] = base_verts[:, vert_idx, :]
        self.register_buffer("base_verts", base_verts)
        self.register_buffer("base_joints", base_joints)

    def forward(
        self,
        global_orient: torch.Tensor,
        hand_pose: torch.Tensor,
        betas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = global_orient.shape[0]
        R = global_orient[:, 0]  # (B, 3, 3)
        scale = 1.0 + 0.01 * betas[:, :1].unsqueeze(-1) + 0.001 * hand_pose.mean(dim=(1, 2, 3)).view(B, 1, 1)
        verts = torch.einsum("bij,bnj->bni", R, self.base_verts.expand(B, -1, -1)) * scale
        joints = torch.einsum("bij,bnj->bni", R, self.base_joints.expand(B, -1, -1)) * scale
        return verts, joints


def _write_synthetic_chumpy_mano_right_pkl(target_dir: Path) -> Path:
    """Create a valid minimal `MANO_RIGHT.pkl` wrapped in fake `chumpy.ch.Ch` objects."""
    fake_pkg = types.ModuleType("chumpy")
    fake_mod = types.ModuleType("chumpy.ch")

    class FakeCh:
        def __init__(self, arr: np.ndarray) -> None:
            self.x = arr

    FakeCh.__module__ = "chumpy.ch"
    FakeCh.__name__ = "Ch"
    FakeCh.__qualname__ = "Ch"
    fake_mod.Ch = FakeCh  # type: ignore[attr-defined]
    sys.modules["chumpy"] = fake_pkg
    sys.modules["chumpy.ch"] = fake_mod

    rng = np.random.default_rng(1234)
    v_template = (rng.normal(size=(778, 3)) * 0.04).astype(np.float64)
    shapedirs = (rng.normal(size=(778, 3, 10)) * 0.005).astype(np.float64)
    posedirs = (rng.normal(size=(778, 3, 135)) * 0.002).astype(np.float64)

    # Sparse/dense joint regressor (16, 778) with positive row weights summing to 1
    J_regressor = np.zeros((16, 778), dtype=np.float64)
    for j in range(16):
        J_regressor[j, j] = 1.0

    weights = np.zeros((778, 16), dtype=np.float64)
    weights[:, 0] = 1.0

    # Valid kinematic tree for 16 MANO joints (0=wrist root, 5 fingers x 3 joints)
    parents = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14], dtype=np.int64)
    kintree_table = np.stack([parents, np.arange(16, dtype=np.int64)], axis=0)

    faces = np.zeros((1538, 3), dtype=np.int32)
    faces[:, 1] = 1
    faces[:, 2] = 2

    payload = {
        "v_template": FakeCh(v_template),
        "shapedirs": FakeCh(shapedirs),
        "posedirs": FakeCh(posedirs),
        "J_regressor": J_regressor,
        "weights": FakeCh(weights),
        "kintree_table": kintree_table,
        "f": faces,
        "hands_components": np.eye(45, dtype=np.float64),
        "hands_mean": np.zeros(45, dtype=np.float64),
    }

    pkl_path = target_dir / "MANO_RIGHT.pkl"
    try:
        with pkl_path.open("wb") as f:
            pickle.dump(payload, f)
    finally:
        sys.modules.pop("chumpy.ch", None)
        sys.modules.pop("chumpy", None)
    return pkl_path


# ==============================================================================
# 1. Official Architecture & State-Dict Key Verification (Zero-RAM Meta Check)
# ==============================================================================

def test_full_vith_and_decoder_match_official_hamer_keys_on_meta() -> None:
    """Verify full-scale ViT-H/16 + 6-layer decoder match official `hamer.ckpt` keys & shapes."""
    with torch.device("meta"):
        vit = HaMeRViT(**DEFAULT_VIT_H_CFG)
        head = MANOTransformerDecoderHead(**DEFAULT_MANO_HEAD_CFG)

    vit_sd = vit.state_dict()
    head_sd = head.state_dict()

    # Exact ViT-H/16 geometry from official hamer/models/backbones/vit.py
    assert vit.patch_embed.proj.padding == (2, 2)
    assert vit.patch_embed.proj.stride == (16, 16)
    assert tuple(vit_sd["patch_embed.proj.weight"].shape) == (1280, 3, 16, 16)
    assert tuple(vit_sd["pos_embed"].shape) == (1, 193, 1280)
    assert len(vit.blocks) == 32
    assert "blocks.31.attn.qkv.weight" in vit_sd
    assert tuple(vit_sd["blocks.0.attn.qkv.weight"].shape) == (3840, 1280)
    assert tuple(vit_sd["blocks.0.mlp.fc1.weight"].shape) == (5120, 1280)
    assert "last_norm.weight" in vit_sd

    # Exact MANOTransformerDecoderHead keys from official hamer/models/heads/mano_head.py
    assert tuple(head_sd["init_hand_pose"].shape) == (1, 96)
    assert tuple(head_sd["init_betas"].shape) == (1, 10)
    assert tuple(head_sd["init_cam"].shape) == (1, 3)
    assert tuple(head_sd["decpose.weight"].shape) == (96, 1024)
    assert tuple(head_sd["decshape.weight"].shape) == (10, 1024)
    assert tuple(head_sd["deccam.weight"].shape) == (3, 1024)
    assert tuple(head_sd["transformer.to_token_embedding.weight"].shape) == (1024, 1)
    assert tuple(head_sd["transformer.pos_embedding"].shape) == (1, 1, 1024)
    for layer_idx in range(6):
        prefix = f"transformer.transformer.layers.{layer_idx}"
        assert tuple(head_sd[f"{prefix}.0.fn.to_qkv.weight"].shape) == (1536, 1024)
        assert tuple(head_sd[f"{prefix}.0.fn.to_out.0.weight"].shape) == (1024, 512)
        assert tuple(head_sd[f"{prefix}.1.fn.to_kv.weight"].shape) == (1024, 1280)
        assert tuple(head_sd[f"{prefix}.1.fn.to_q.weight"].shape) == (512, 1024)
        assert tuple(head_sd[f"{prefix}.1.fn.to_out.0.weight"].shape) == (1024, 512)
        assert tuple(head_sd[f"{prefix}.2.fn.net.0.weight"].shape) == (1024, 1024)
        assert tuple(head_sd[f"{prefix}.2.fn.net.3.weight"].shape) == (1024, 1024)


# ==============================================================================
# 2. Constructor, Freezing, Gradient Checkpointing & Feature Extraction Contracts
# ==============================================================================

def test_extract_vit_features_contract_and_slicing() -> None:
    """Verify `(B, 3, 256, 256) -> (B, C, 16, 12)` contract and exact `32:-32` central slice."""
    wrapper = HaMeRWrapper(
        ckpt_dir=None,
        mano_dir=None,
        device="cpu",
        freeze_backbone=True,
        load_weights=False,
        backbone_cfg=TINY_VIT_CFG,
        head_cfg=TINY_HEAD_CFG,
    )
    wrapper.eval()

    torch.manual_seed(0)
    images_256 = torch.randn(3, 3, 256, 256)
    feats_from_256 = wrapper.extract_vit_features(images_256)
    assert feats_from_256.shape == (3, 64, 16, 12)
    assert torch.isfinite(feats_from_256).all()

    # Passing the pre-sliced 256x192 tensor directly must yield bit-identical features
    feats_from_192 = wrapper.extract_vit_features(images_256[:, :, :, 32:-32])
    torch.testing.assert_close(feats_from_256, feats_from_192, atol=0.0, rtol=0.0)

    # Verify compatibility with scripts/cache_vit_features.py pooling contract
    pooled = F.adaptive_avg_pool2d(feats_from_256, (1, 1)).flatten(1)
    assert pooled.shape == (3, 64)

    # Non-standard square input fallback also returns valid spatial grid
    feats_224 = wrapper.extract_vit_features(torch.randn(2, 3, 224, 224))
    assert feats_224.shape == (2, 64, 16, 12)


def test_freeze_backbone_keeps_eval_and_supports_unfreeze_and_grad_checkpointing() -> None:
    """Verify frozen ViT stays in eval mode (no DropPath) while unfrozen mode backpropagates."""
    wrapper = HaMeRWrapper(
        ckpt_dir=None,
        mano_dir=None,
        device="cpu",
        freeze_backbone=True,
        load_weights=False,
        backbone_cfg=TINY_VIT_CFG,
        head_cfg=TINY_HEAD_CFG,
        mano_layer=DummyManoLayer(),
    )

    # Calling wrapper.train() must keep frozen backbone in eval() and requires_grad=False
    wrapper.train()
    assert not wrapper.backbone.training
    assert all(not p.requires_grad for p in wrapper.backbone.parameters())
    assert all(p.requires_grad for p in wrapper.mano_head.parameters())

    # Frozen features are deterministic across repeated calls even while wrapper.training is True
    x = torch.randn(2, 3, 256, 256)
    f1 = wrapper.extract_vit_features(x)
    f2 = wrapper.extract_vit_features(x)
    torch.testing.assert_close(f1, f2, atol=0.0, rtol=0.0)

    # Unfreeze + enable gradient checkpointing for Part 2B fine-tuning
    wrapper.set_backbone_frozen(False)
    wrapper.set_gradient_checkpointing(True)
    wrapper.train()
    assert wrapper.backbone.training
    assert all(p.requires_grad for p in wrapper.backbone.parameters())

    K = torch.tensor([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]]).unsqueeze(0).expand(2, -1, -1)
    crop_meta = torch.tensor([[0.0, 0.0, 0.25, 0.5, 0.5, 0.2, 0.77]]).expand(2, -1)
    is_left = torch.tensor([0, 1], dtype=torch.long)

    out = wrapper.predict_hand(x, crop_meta, K, is_left)
    loss = out["pred_hand_verts"].pow(2).mean() + out["pred_hand_joints"].pow(2).mean()
    loss.backward()

    assert wrapper.mano_head.decpose.weight.grad is not None
    assert wrapper.backbone.patch_embed.proj.weight.grad is not None
    assert torch.isfinite(wrapper.backbone.patch_embed.proj.weight.grad).all()

    # Partial unfreezing: only last 1 block + last_norm trainable; frozen prefix stays in eval()
    wrapper.set_backbone_frozen(True, unfreeze_last_n_blocks=1)
    wrapper.train()
    assert not wrapper.backbone.patch_embed.training
    assert not wrapper.backbone.blocks[0].training
    assert wrapper.backbone.blocks[-1].training
    assert all(not p.requires_grad for p in wrapper.backbone.blocks[0].parameters())
    assert all(p.requires_grad for p in wrapper.backbone.blocks[-1].parameters())
    assert all(p.requires_grad for p in wrapper.backbone.last_norm.parameters())

    # Verify partial_vit + gradient checkpointing skips frozen DropPath and backprops cleanly into tail block
    wrapper.zero_grad(set_to_none=True)
    out_partial = wrapper.predict_hand(x, crop_meta, K, is_left)
    out_partial["pred_hand_verts"].pow(2).mean().backward()
    assert wrapper.backbone.blocks[0].attn.qkv.weight.grad is None
    assert wrapper.backbone.blocks[-1].attn.qkv.weight.grad is not None
    assert torch.isfinite(wrapper.backbone.blocks[-1].attn.qkv.weight.grad).all()

    # Verify set_drop_path_rate updates stochastic depth without altering state_dict keys
    keys_before = list(wrapper.backbone.state_dict().keys())
    wrapper.set_drop_path_rate(0.0)
    assert all(isinstance(blk.drop_path, nn.Identity) for blk in wrapper.backbone.blocks)
    wrapper.set_drop_path_rate(0.15)
    assert wrapper.backbone.blocks[-1].drop_path.drop_prob == pytest.approx(0.15)
    assert list(wrapper.backbone.state_dict().keys()) == keys_before


# ==============================================================================
# 3. Exact Geometric Round-Trip: Crop -> Full-Image DexYCB + Left-Hand Un-Flip
# ==============================================================================

@pytest.mark.parametrize("is_left", [0, 1])
@pytest.mark.parametrize(
    "fx,fy,ppx,ppy,cx,cy,box_size",
    [
        # Standard DexYCB-like RealSense intrinsics, off-center hand + jittered crop
        (615.2, 614.8, 317.4, 243.1, 412.0, 185.0, 176.0),
        # Strongly anisotropic focal lengths & far off-axis principal point
        (580.0, 640.0, 290.0, 265.0, 140.0, 340.0, 128.0),
    ],
)
def test_geometric_roundtrip_crop_to_full_and_left_hand_unflip(
    is_left: int,
    fx: float,
    fy: float,
    ppx: float,
    ppy: float,
    cx: float,
    cy: float,
    box_size: float,
) -> None:
    """Exact analytical round-trip verifying calibrated crop->full conversion & left-hand un-flip."""
    img_w, img_h = 640, 480
    K = np.array([[fx, 0.0, ppx], [0.0, fy, ppy], [0.0, 0.0, 1.0]], dtype=np.float32)

    rng = np.random.default_rng(42 + is_left)
    # Ground-truth hand origin T_gt in original DexYCB camera coordinates (meters)
    T_gt = np.array([0.11 if is_left else -0.09, -0.06, 0.78], dtype=np.float32)
    # Local 3D hand joints/verts around T_gt (in original camera space)
    local_orig = (rng.normal(size=(21, 3)) * 0.04).astype(np.float32)
    local_orig[0] = 0.0  # wrist at hand origin
    gt_joints_cam = local_orig + T_gt.reshape(1, 3)

    # Project ground-truth wrist T_gt into full image pixels using real K
    uv_origin_gt = project_points_3d_to_2d(T_gt.reshape(1, 3), K)[0]
    u_orig, v_orig = float(uv_origin_gt[0]), float(uv_origin_gt[1])

    # Build crop_meta using the EXACT repo function from data/transforms.py
    flipped = bool(is_left == 1)
    crop_meta_np = build_crop_meta(cx, cy, box_size, K, img_w=img_w, img_h=img_h, flipped=flipped)

    # Compute the exact ground-truth HaMeR weak-perspective [s, tx_crop, ty_crop] in crop space
    f_eff = 0.5 * (fx + fy)
    s_gt = (2.0 * f_eff) / (box_size * float(T_gt[2]))
    # In the (horizontally flipped if left) crop, the origin projects to pixel offset:
    u_offset_crop = (cx - u_orig) if flipped else (u_orig - cx)
    v_offset_crop = v_orig - cy
    tx_crop_gt = (2.0 / (box_size * s_gt)) * u_offset_crop
    ty_crop_gt = (2.0 / (box_size * s_gt)) * v_offset_crop
    pred_cam = torch.tensor([[s_gt, tx_crop_gt, ty_crop_gt]], dtype=torch.float32)

    # Canonical right-hand local coordinates predicted by HaMeR (mirrored X when left hand)
    local_canonical = local_orig.copy()
    if flipped:
        local_canonical[:, 0] *= -1.0

    # Run our conversion + un-flip pipeline
    crop_meta_t = torch.from_numpy(crop_meta_np).unsqueeze(0)
    K_t = torch.from_numpy(K).unsqueeze(0)
    is_left_t = torch.tensor([is_left], dtype=torch.long)

    cam_t_eff = cam_crop_to_full_calibrated(pred_cam, crop_meta_t, K_t)
    joints_eff = torch.from_numpy(local_canonical).unsqueeze(0) + cam_t_eff.unsqueeze(1)
    pred_joints_cam = unflip_left_hand_3d(joints_eff, is_left_t)[0].numpy()
    pred_t_full = unflip_left_hand_3d(cam_t_eff, is_left_t)[0].numpy()

    # 1) Exact 3D recovery (< 0.01 mm) for BOTH wrist translation and all 21 joints!
    np.testing.assert_allclose(pred_t_full, T_gt, atol=1e-5)
    np.testing.assert_allclose(pred_joints_cam, gt_joints_cam, atol=1e-5)

    # 2) Exact 2D reprojection through real K (< 0.001 px)
    gt_uv = project_points_3d_to_2d(gt_joints_cam, K)
    pred_uv = project_points_3d_to_2d(pred_joints_cam, K)
    np.testing.assert_allclose(pred_uv, gt_uv, atol=1e-3)


def test_predict_hand_flipped_vs_unflipped_crop_equivalence() -> None:
    """`crop_already_flipped=True` with flipped input must match `crop_already_flipped=False`."""
    wrapper = HaMeRWrapper(
        ckpt_dir=None,
        mano_dir=None,
        device="cpu",
        freeze_backbone=True,
        load_weights=False,
        backbone_cfg=TINY_VIT_CFG,
        head_cfg=TINY_HEAD_CFG,
        mano_layer=DummyManoLayer(),
    )
    wrapper.eval()

    K = np.array([[612.0, 0.0, 325.0], [0.0, 610.0, 238.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cx, cy, box_size = 390.0, 210.0, 160.0

    torch.manual_seed(11)
    raw_crop = torch.randn(1, 3, 256, 256)
    flipped_crop = torch.flip(raw_crop, dims=[-1])

    cmeta_unflipped = torch.from_numpy(build_crop_meta(cx, cy, box_size, K, 640, 480, flipped=False)).unsqueeze(0)
    cmeta_flipped = torch.from_numpy(build_crop_meta(cx, cy, box_size, K, 640, 480, flipped=True)).unsqueeze(0)
    K_t = torch.from_numpy(K).unsqueeze(0)
    is_left = torch.tensor([1], dtype=torch.long)

    with torch.no_grad():
        out_already = wrapper.predict_hand(flipped_crop, cmeta_flipped, K_t, is_left, crop_already_flipped=True)
        out_raw = wrapper.predict_hand(raw_crop, cmeta_unflipped, K_t, is_left, crop_already_flipped=False)

    torch.testing.assert_close(out_already["pred_hand_verts"], out_raw["pred_hand_verts"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_already["pred_hand_joints"], out_raw["pred_hand_joints"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_already["pred_cam_t_full"], out_raw["pred_cam_t_full"], atol=1e-5, rtol=1e-5)


# ==============================================================================
# 4. Chumpy-Free Real smplx.MANOLayer + Checkpoint Loading Without `yacs`
# ==============================================================================

def test_chumpy_free_mano_layer_and_lightning_ckpt_loading_without_yacs() -> None:
    """End-to-end test: chumpy-free `smplx.MANOLayer` + Lightning `.ckpt` with missing `yacs`."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mano_dir = tmp_path / "mano"
        ckpt_dir = tmp_path / "hamer_ckpt" / "checkpoints"
        mano_dir.mkdir(parents=True)
        ckpt_dir.mkdir(parents=True)

        # 1) Write synthetic chumpy-wrapped MANO_RIGHT.pkl
        _write_synthetic_chumpy_mano_right_pkl(mano_dir)

        # 2) Build reference model and save a realistic Lightning `.ckpt` containing a fake `yacs.CfgNode`
        ref = HaMeRWrapper(
            ckpt_dir=None,
            mano_dir=mano_dir,
            device="cpu",
            freeze_backbone=True,
            load_weights=False,
            backbone_cfg=TINY_VIT_CFG,
            head_cfg=TINY_HEAD_CFG,
        )
        ref.eval()

        # Inject fake `yacs.config.CfgNode` so the saved `.ckpt` mimics real PyTorch Lightning `hamer.ckpt`
        fake_yacs = types.ModuleType("yacs")
        fake_yacs_cfg = types.ModuleType("yacs.config")

        class FakeCfgNode(dict):
            pass

        FakeCfgNode.__module__ = "yacs.config"
        FakeCfgNode.__name__ = "CfgNode"
        FakeCfgNode.__qualname__ = "CfgNode"
        fake_yacs_cfg.CfgNode = FakeCfgNode  # type: ignore[attr-defined]
        sys.modules["yacs"] = fake_yacs
        sys.modules["yacs.config"] = fake_yacs_cfg

        state_dict = {}
        for k, v in ref.backbone.state_dict().items():
            state_dict[f"backbone.{k}"] = v.clone()
        for k, v in ref.mano_head.state_dict().items():
            state_dict[f"mano_head.{k}"] = v.clone()
        # Add official Lightning extra keys that must be cleanly ignored
        state_dict["discriminator.fc.weight"] = torch.zeros(1, 10)
        state_dict["mano.v_template"] = torch.zeros(778, 3)
        state_dict["initialized"] = torch.tensor(True)

        ckpt_file = ckpt_dir / "hamer.ckpt"
        try:
            torch.save(
                {"state_dict": state_dict, "hyper_parameters": {"cfg": FakeCfgNode(MODEL="hamer")}},
                str(ckpt_file),
            )
        finally:
            sys.modules.pop("yacs.config", None)
            sys.modules.pop("yacs", None)

        # 3) Load via the EXACT constructor signature used in `scripts/cache_vit_features.py`
        loaded = HaMeRWrapper(
            ckpt_dir=tmp_path / "hamer_ckpt",
            mano_dir=mano_dir,
            device="cpu",
            freeze_backbone=True,
            backbone_cfg=TINY_VIT_CFG,
            head_cfg=TINY_HEAD_CFG,
        )
        loaded.eval()
        assert loaded.loaded_checkpoint_path == ckpt_file

        # Verify bit-exact weight restoration & forward pass through real chumpy-free smplx.MANOLayer
        torch.manual_seed(99)
        images = torch.randn(2, 3, 256, 256)
        K = torch.tensor([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]]).unsqueeze(0).expand(2, -1, -1)
        cmeta = torch.from_numpy(
            np.stack(
                [
                    build_crop_meta(350.0, 220.0, 160.0, K[0].numpy(), 640, 480, flipped=False),
                    build_crop_meta(270.0, 250.0, 150.0, K[1].numpy(), 640, 480, flipped=True),
                ],
                axis=0,
            )
        )
        is_left = torch.tensor([0, 1], dtype=torch.long)

        with torch.no_grad():
            out_ref = ref.predict_hand(images, cmeta, K, is_left)
            out_loaded = loaded.predict_hand(images, cmeta, K, is_left)

        torch.testing.assert_close(out_loaded["pred_hand_verts"], out_ref["pred_hand_verts"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_loaded["pred_hand_joints"], out_ref["pred_hand_joints"], atol=1e-6, rtol=1e-6)

        assert out_loaded["pred_hand_verts"].shape == (2, 778, 3)
        assert out_loaded["pred_hand_joints"].shape == (2, 21, 3)
        assert out_loaded["pred_cam"].shape == (2, 3)
        assert out_loaded["pred_cam_t_full"].shape == (2, 3)
        assert out_loaded["pred_mano_params"]["global_orient"].shape == (2, 1, 3, 3)
        assert out_loaded["pred_mano_params"]["hand_pose"].shape == (2, 15, 3, 3)
        assert out_loaded["pred_mano_params"]["betas"].shape == (2, 10)

        # Verify DexYCB fingertip indices occupy exact slots [4, 8, 12, 16, 20]
        for tip_slot, vert_idx in zip((4, 8, 12, 16, 20), DEXYCB_FINGERTIP_VERT_INDICES):
            torch.testing.assert_close(
                out_loaded["pred_hand_joints"][:, tip_slot, :],
                out_loaded["pred_hand_verts"][:, vert_idx, :],
                atol=1e-6,
                rtol=1e-6,
            )

        # Verify seamless compatibility with `utils/metrics.py::HOIMetricAccumulator`
        acc = HOIMetricAccumulator()
        pred_v = out_loaded["pred_hand_verts"].numpy()
        pred_j = out_loaded["pred_hand_joints"].numpy()
        for i in range(2):
            acc.update_hand(pred_v[i], pred_v[i] + 0.005, pred_j[i], pred_j[i] + 0.005, m_to_mm=True)
        summary = acc.summarize()
        for key in ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ"):
            assert np.isfinite(summary[key]), f"Non-finite metric {key}: {summary[key]}"
        assert summary["RRJ"] == pytest.approx(0.0, abs=1e-3)
        assert summary["PAJ"] == pytest.approx(0.0, abs=1e-2)


def test_missing_checkpoint_raises_actionable_error() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError, match="hamer.ckpt"):
            HaMeRWrapper(ckpt_dir=tmp, mano_dir=None, device="cpu", freeze_backbone=True, load_weights=True)


def test_hamer_rot6d_and_crop_translation_helpers() -> None:
    torch.manual_seed(7)
    r6 = torch.randn(16, 6)
    R = hamer_rot6d_to_rotmat(r6)
    assert R.shape == (16, 3, 3)
    eye = torch.eye(3).unsqueeze(0).expand(16, -1, -1)
    assert (R.transpose(-1, -2) @ R - eye).abs().max().item() < 1e-5
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(16), atol=1e-5, rtol=1e-5)

    cam = torch.tensor([[1.0, 0.05, -0.02]], dtype=torch.float32)
    cam_t = cam_crop_to_crop_translation(cam, focal_length=5000.0, img_size=256)
    assert cam_t[0, 0].item() == pytest.approx(0.05)
    assert cam_t[0, 1].item() == pytest.approx(-0.02)
    assert cam_t[0, 2].item() == pytest.approx(2.0 * 5000.0 / 256.0)


def test_autocast_amp_and_mean_shape_config_discovery() -> None:
    """Verify AMP autocast stability and companion `model_config.yaml` / `mano_mean_params.npz` loading."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        np.savez(
            str(tmp_path / "mano_mean_params.npz"),
            pose=np.tile(np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32), 16),
            shape=np.zeros(10, dtype=np.float32),
            cam=np.array([0.85, 0.01, -0.02], dtype=np.float32),
        )
        head_cfg = dict(TINY_HEAD_CFG, transformer_input="mean_shape", ief_iters=2)
        wrapper = HaMeRWrapper(
            ckpt_dir=tmp_path,
            mano_dir=None,
            device="cpu",
            freeze_backbone=True,
            load_weights=False,
            backbone_cfg=TINY_VIT_CFG,
            head_cfg=head_cfg,
            mano_layer=DummyManoLayer(),
        )
        wrapper.eval()
        assert wrapper.mano_head.init_cam[0, 0].item() == pytest.approx(0.85)
        assert wrapper.mano_head.transformer.to_token_embedding.in_features == 109

        images = torch.randn(2, 3, 256, 256)
        K = torch.tensor([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]]).unsqueeze(0).expand(2, -1, -1)
        cmeta = torch.tensor([[0.0, 0.0, 0.25, 0.5, 0.5, 0.2, 0.77]]).expand(2, -1)
        is_left = torch.tensor([0, 1], dtype=torch.long)

        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = wrapper.predict_hand(images, cmeta, K, is_left)

        assert out["pred_hand_verts"].dtype == torch.float32
        assert out["pred_hand_joints"].dtype == torch.float32
        assert torch.isfinite(out["pred_hand_verts"]).all()
        assert torch.isfinite(out["pred_hand_joints"]).all()
