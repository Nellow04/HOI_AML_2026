"""Standalone HaMeR wrapper (ViT-H backbone + Transformer Decoder + chumpy-free MANO).

Implements the exact architecture and `state_dict` key layout of official
`geopavlakos/hamer` (Pavlakos et al., CVPR 2024) in pure PyTorch with zero
legacy dependencies (`chumpy`, `yacs`, `pytorch-lightning`, `mmcv`, `detectron2`),
running cleanly on Python 3.10-3.13 and Google Colab T4 (16 GB VRAM).

Locked interface contracts honored for Tracks 1-4:
  - Constructor compatible with `scripts/cache_vit_features.py`:
      `HaMeRWrapper(ckpt_dir=..., mano_dir=..., device=..., freeze_backbone=True)`
  - `extract_vit_features(images) -> (B, C, H', W')`:
      Accepts `(B, 3, 256, 256)` ImageNet-normalized RGB crops, applies HaMeR's
      native central 256x192 horizontal crop (`[:, :, :, 32:-32]`), and returns
      `(B, 1280, 16, 12)` spatial ViT-H features.
  - `predict_hand(image, crop_meta, intrinsics, is_left_hand) -> dict`:
      Runs full HaMeR hand mesh recovery, converts weak-perspective crop camera
      parameters into calibrated DexYCB full-image 3D camera coordinates (meters),
      applies exact 3D X-axis un-flipping for left-hand sequences, and returns
      `pred_hand_verts (B, 778, 3)` and `pred_hand_joints (B, 21, 3)` in DexYCB
      21-joint order alongside MANO parameters.
"""

from __future__ import annotations

import contextlib
import logging
import pickle
import types
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as grad_checkpoint
import yaml
from einops import rearrange

from utils.mano_utils import (
    DEXYCB_FINGERTIP_VERT_INDICES,
    SMPLX16_PLUS_5TIPS_TO_DEXYCB21,
    ensure_chumpy_free_mano_pkl,
)

logger = logging.getLogger(__name__)

HAMER_IMAGE_SIZE: int = 256
HAMER_VIT_HEIGHT: int = 256
HAMER_VIT_WIDTH: int = 192
HAMER_DEFAULT_FOCAL_LENGTH: float = 5000.0
HAMER_NUM_HAND_JOINTS: int = 15

# Default HaMeR ViT-H/16 configuration (matches official hamer/models/backbones/vit.py)
DEFAULT_VIT_H_CFG: Dict[str, Any] = {
    "img_size": (256, 192),
    "patch_size": 16,
    "in_chans": 3,
    "embed_dim": 1280,
    "depth": 32,
    "num_heads": 16,
    "mlp_ratio": 4.0,
    "qkv_bias": True,
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.55,
    "ratio": 1,
    "last_norm": True,
}

# Default HaMeR MANOTransformerDecoderHead configuration
# (matches official hamer/configs_hydra/experiment/hamer_vit_transformer.yaml)
DEFAULT_MANO_HEAD_CFG: Dict[str, Any] = {
    "num_hand_joints": HAMER_NUM_HAND_JOINTS,
    "joint_rep_type": "6d",
    "transformer_input": "zero",
    "ief_iters": 1,
    "dim": 1024,
    "depth": 6,
    "heads": 8,
    "mlp_dim": 1024,
    "dim_head": 64,
    "dropout": 0.0,
    "emb_dropout": 0.0,
    "emb_dropout_type": "drop",
    "norm": "layer",
    "context_dim": 1280,
}


# ==============================================================================
# Pure-PyTorch Geometry & Camera Conversion Helpers (Differentiable)
# ==============================================================================

def hamer_rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Convert HaMeR 6D rotation representations `(..., 6)` or `(B, N*6)` to SO(3) `(..., 3, 3)`.

    Matches `hamer/utils/geometry.py::rot6d_to_rotmat` (Zhou et al., CVPR 2019).
    """
    x_2x3 = x.reshape(-1, 2, 3).permute(0, 2, 1).contiguous()
    a1 = x_2x3[:, :, 0]
    a2 = x_2x3[:, :, 1]
    b1 = F.normalize(a1, dim=-1, eps=1e-12)
    b2 = F.normalize(a2 - torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1, dim=-1, eps=1e-12)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def _default_identity_rot6d(num_joints: int = 16) -> torch.Tensor:
    """Return `(1, num_joints * 6)` identity 6D rotation parameters `[1, 0, 0, 0, 1, 0]`."""
    eye6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    return eye6.repeat(num_joints).unsqueeze(0)


def cam_crop_to_crop_translation(
    pred_cam: torch.Tensor,
    focal_length: float = HAMER_DEFAULT_FOCAL_LENGTH,
    img_size: int = HAMER_IMAGE_SIZE,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Convert HaMeR weak-perspective `[s, tx, ty]` to crop-space translation `[tx, ty, tz]`.

    Matches `hamer/models/hamer.py::forward_step` (with default `focal=5000, img_size=256`).
    """
    s = pred_cam[:, 0]
    tx = pred_cam[:, 1]
    ty = pred_cam[:, 2]
    denom = float(img_size) * s
    denom_safe = torch.where(denom.abs() < eps, torch.full_like(denom, eps), denom)
    tz = (2.0 * float(focal_length)) / denom_safe
    return torch.stack([tx, ty, tz], dim=-1)


def cam_crop_to_full_calibrated(
    pred_cam: torch.Tensor,
    crop_meta: torch.Tensor,
    intrinsics: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Map HaMeR weak-perspective crop camera `[s, tx, ty]` to calibrated full-image translation (meters).

    Generalizes official `hamer.utils.renderer.cam_crop_to_full` from the nominal
    `(focal=5000, center=W/2,H/2)` assumption to DexYCB's real calibrated pinhole
    intrinsics `K = [[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]]` and `crop_meta` from
    `data/transforms.py::build_crop_meta`:
      - `crop_meta[:, 0] = (eff_cx - eff_ppx) / fx`
      - `crop_meta[:, 1] = (cy - ppy) / fy`
      - `crop_meta[:, 2] = box_size / fx`

    When `canonical_right_hand=True` and `is_left_hand == 1`, `crop_meta[:, 0]`
    already encodes the horizontally mirrored camera offset `-(cx - ppx) / fx`, so
    the returned translation lies in the mirrored camera frame and must be X-unflipped
    together with the local 3D vertices/joints via `unflip_left_hand_3d`.

    Args:
        pred_cam:   `(B, 3)` tensor `[s, tx_crop, ty_crop]`.
        crop_meta:  `(B, 7)` tensor produced by `data/transforms.py::build_crop_meta`.
        intrinsics: `(B, 3, 3)` real camera intrinsics matrix `K`.

    Returns:
        `(B, 3)` full-image camera translation `[Tx, Ty, Tz]` in meters (in the crop's
        canonical camera frame, i.e., mirrored X for flipped left-hand crops).
    """
    pred_cam_f = pred_cam.float()
    crop_meta_f = crop_meta.float()
    K_f = intrinsics.float()

    fx = torch.clamp(K_f[:, 0, 0], min=eps)
    fy = torch.clamp(K_f[:, 1, 1], min=eps)
    f_eff = 0.5 * (fx + fy)

    # Recover square crop side b = crop_meta[:, 2] * fx and angular offsets directly
    box_size = torch.clamp(crop_meta_f[:, 2] * fx, min=eps)
    s = pred_cam_f[:, 0]
    bs = box_size * s
    bs_safe = torch.where(bs.abs() < eps, torch.where(bs >= 0.0, torch.full_like(bs, eps), torch.full_like(bs, -eps)), bs)

    tz = (2.0 * f_eff) / bs_safe
    tx = (f_eff / fx) * pred_cam_f[:, 1] + tz * crop_meta_f[:, 0]
    ty = (f_eff / fy) * pred_cam_f[:, 2] + tz * crop_meta_f[:, 1]
    return torch.stack([tx, ty, tz], dim=-1)


def unflip_left_hand_3d(
    points_3d: torch.Tensor,
    is_left_hand: torch.Tensor,
) -> torch.Tensor:
    """Invert canonical right-hand X-mirroring for left-hand predictions (`is_left_hand == 1`).

    Args:
        points_3d:    `(B, ..., 3)` 3D coordinates in the mirrored camera frame (meters).
        is_left_hand: `(B,)` binary indicator (`1` / `True` for left hand, `0` / `False` for right).

    Returns:
        `(B, ..., 3)` 3D coordinates in the original DexYCB camera frame (meters).
    """
    is_left = is_left_hand.to(device=points_3d.device, dtype=torch.bool).reshape(-1)
    x_sign = torch.where(
        is_left,
        torch.full((is_left.shape[0],), -1.0, device=points_3d.device, dtype=points_3d.dtype),
        torch.ones((is_left.shape[0],), device=points_3d.device, dtype=points_3d.dtype),
    )
    ones = torch.ones_like(x_sign)
    sign_xyz = torch.stack([x_sign, ones, ones], dim=-1)  # (B, 3)
    while sign_xyz.ndim < points_3d.ndim:
        sign_xyz = sign_xyz.unsqueeze(1)
    return points_3d * sign_xyz


# ==============================================================================
# Checkpoint Loader Safe Against Missing Legacy Metadata Classes (yacs/PL/etc.)
# ==============================================================================

class _IgnoredMetadataStub(dict):
    """Placeholder for optional non-tensor metadata classes (e.g. `yacs.CfgNode`) inside `.ckpt`.

    Inherits from `dict` and supports `append`/`extend` so pickle opcodes (`SETITEM`,
    `SETITEMS`, `APPEND`, `APPENDS`, `BUILD`) succeed for dict-, list-, or object-subclasses.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._args = args
        self._kwargs = kwargs
        self._items: list[Any] = []

    def __setstate__(self, state: Any) -> None:
        self._state = state

    def append(self, item: Any) -> None:
        self._items.append(item)

    def extend(self, items: Iterable[Any]) -> None:
        self._items.extend(items)


class _SafeCheckpointUnpickler(pickle.Unpickler):
    """Unpickler that keeps all PyTorch tensors intact while stubbing missing metadata classes."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, ImportError, AttributeError):
            # Only stub non-PyTorch metadata classes (e.g., yacs.config.CfgNode, omegaconf.*,
            # pytorch_lightning.*, hamer.*) that PyTorch Lightning stores in `hyper_parameters`.
            if module.startswith(("torch", "numpy")):
                raise
            return _IgnoredMetadataStub


def _make_safe_pickle_module() -> types.ModuleType:
    """Create a lightweight pickle-compatible module delegating `Unpickler` to `_SafeCheckpointUnpickler`."""
    mod = types.ModuleType("_hamer_safe_pickle")
    mod.Unpickler = _SafeCheckpointUnpickler  # type: ignore[attr-defined]
    mod.load = lambda f, **kw: _SafeCheckpointUnpickler(f, **kw).load()  # type: ignore[attr-defined]
    mod.loads = pickle.loads  # type: ignore[attr-defined]
    mod.dump = pickle.dump  # type: ignore[attr-defined]
    mod.dumps = pickle.dumps  # type: ignore[attr-defined]
    mod.HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL  # type: ignore[attr-defined]
    mod.DEFAULT_PROTOCOL = pickle.DEFAULT_PROTOCOL  # type: ignore[attr-defined]
    return mod


def load_hamer_state_dict(checkpoint_path: Path | str) -> Dict[str, torch.Tensor]:
    """Load a HaMeR `.ckpt` (PyTorch Lightning) or fine-tuned `.pth` file cleanly on CPU."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"HaMeR checkpoint not found: {path}")

    safe_pickle = _make_safe_pickle_module()
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=safe_pickle)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        # Fallback for older PyTorch versions without `weights_only` argument
        payload = torch.load(str(path), map_location="cpu", pickle_module=safe_pickle)

    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in payload and isinstance(payload[key], Mapping):
                return dict(payload[key])
        return dict(payload)
    raise RuntimeError(f"Unsupported checkpoint payload type in {path}: {type(payload)}")


# ==============================================================================
# Official HaMeR ViT Backbone (Exact state_dict Match with vit.py / ViTPose-H)
# ==============================================================================

def _to_2tuple(val: int | Tuple[int, int]) -> Tuple[int, int]:
    if isinstance(val, int):
        return (val, val)
    return (int(val[0]), int(val[1]))


def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training)


class _ViTMlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class _ViTAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        attn_head_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = attn_head_dim if attn_head_dim is not None else (dim // num_heads)
        self.dim = dim
        all_head_dim = head_dim * self.num_heads
        self.scale = qk_scale or (head_dim**-0.5)

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class _ViTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: Any = nn.LayerNorm,
        attn_head_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = _ViTAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            attn_head_dim=attn_head_dim,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = _ViTMlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class _ViTPatchEmbed(nn.Module):
    """Patch embedding matching official HaMeR `vit.py` (NOTE: `padding=2` when `ratio=1`)."""

    def __init__(
        self,
        img_size: int | Tuple[int, int] = (256, 192),
        patch_size: int | Tuple[int, int] = 16,
        in_chans: int = 3,
        embed_dim: int = 1280,
        ratio: int = 1,
    ) -> None:
        super().__init__()
        img_size_t = _to_2tuple(img_size)
        patch_size_t = _to_2tuple(patch_size)
        self.img_size = img_size_t
        self.patch_size = patch_size_t
        self.patch_shape = (
            int(img_size_t[0] // patch_size_t[0] * ratio),
            int(img_size_t[1] // patch_size_t[1] * ratio),
        )
        self.origin_patch_shape = (
            int(img_size_t[0] // patch_size_t[0]),
            int(img_size_t[1] // patch_size_t[1]),
        )
        self.num_patches = (img_size_t[1] // patch_size_t[1]) * (img_size_t[0] // patch_size_t[0]) * (ratio**2)

        padding = 4 + 2 * (ratio // 2 - 1)  # == 2 when ratio == 1
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size_t,
            stride=(patch_size_t[0] // ratio),
            padding=padding,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x = self.proj(x)
        hp, wp = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)
        return x, (hp, wp)


class HaMeRViT(nn.Module):
    """Vision Transformer backbone matching official `hamer/models/backbones/vit.py`."""

    def __init__(
        self,
        img_size: int | Tuple[int, int] = (256, 192),
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 1280,
        depth: int = 32,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.55,
        norm_layer: Any = None,
        use_checkpoint: bool = False,
        ratio: int = 1,
        last_norm: bool = True,
    ) -> None:
        super().__init__()
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.num_features = self.embed_dim = embed_dim
        self.depth = depth
        self.use_checkpoint = bool(use_checkpoint)

        self.patch_embed = _ViTPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            ratio=ratio,
        )
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        dpr = np.linspace(0.0, float(drop_path_rate), depth).tolist()
        self.blocks = nn.ModuleList(
            [
                _ViTBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        self.last_norm = norm_layer(embed_dim) if last_norm else nn.Identity()
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        embed_frozen = (
            not x.requires_grad
            and not any(p.requires_grad for p in self.patch_embed.parameters())
            and (self.pos_embed is None or not self.pos_embed.requires_grad)
        )
        embed_ctx = torch.no_grad() if embed_frozen else contextlib.nullcontext()
        with embed_ctx:
            x, (hp, wp) = self.patch_embed(x)

            if self.pos_embed is not None:
                pos_patch = self.pos_embed[:, 1:]
                if pos_patch.shape[1] != hp * wp:
                    ori_h, ori_w = self.patch_embed.patch_shape
                    pos_patch = (
                        F.interpolate(
                            pos_patch.reshape(1, ori_h, ori_w, -1).permute(0, 3, 1, 2),
                            size=(hp, wp),
                            mode="bicubic",
                            align_corners=False,
                        )
                        .permute(0, 2, 3, 1)
                        .reshape(1, hp * wp, -1)
                    )
                x = x + pos_patch + self.pos_embed[:, :1]

        for blk in self.blocks:
            blk_trainable = any(p.requires_grad for p in blk.parameters())
            if self.use_checkpoint and blk.training and blk_trainable and torch.is_grad_enabled():
                x = grad_checkpoint.checkpoint(blk, x, use_reentrant=False)
            elif not blk_trainable and not x.requires_grad:
                with torch.no_grad():
                    x = blk(x)
            else:
                x = blk(x)

        x = self.last_norm(x)
        return x.permute(0, 2, 1).reshape(B, -1, hp, wp).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


# ==============================================================================
# Official HaMeR Transformer Decoder Head (Exact Match with pose_transformer.py)
# ==============================================================================

class _PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module, norm: str = "layer") -> None:
        super().__init__()
        if norm == "layer":
            self.norm: nn.Module = nn.LayerNorm(dim)
        elif norm == "batch":
            self.norm = nn.BatchNorm1d(dim)
        elif norm is None:
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unsupported norm type in TransformerDecoder: {norm}")
        self.fn = fn

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.fn(self.norm(x), *args, **kwargs)


class _DecoderFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DecoderSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class _DecoderCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        ctx_dim = context_dim if context_dim is not None else dim
        self.to_kv = nn.Linear(ctx_dim, inner_dim * 2, bias=False)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        ctx = x if context is None else context
        k, v = self.to_kv(ctx).chunk(2, dim=-1)
        q = self.to_q(x)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class _TransformerCrossAttn(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        norm: str = "layer",
        context_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            sa = _DecoderSelfAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ca = _DecoderCrossAttention(
                dim, context_dim=context_dim, heads=heads, dim_head=dim_head, dropout=dropout
            )
            ff = _DecoderFeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(
                nn.ModuleList(
                    [
                        _PreNorm(dim, sa, norm=norm),
                        _PreNorm(dim, ca, norm=norm),
                        _PreNorm(dim, ff, norm=norm),
                    ]
                )
            )

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        for self_attn, cross_attn, ff in self.layers:
            x = self_attn(x) + x
            x = cross_attn(x, context=context) + x
            x = ff(x) + x
        return x


class _DropTokenDropout(nn.Module):
    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.p > 0.0:
            zero_mask = torch.full_like(x[0, :, 0], self.p).bernoulli().bool()
            if zero_mask.any():
                x = x[:, ~zero_mask, :]
        return x


class _TransformerDecoder(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        emb_dropout_type: str = "drop",
        norm: str = "layer",
        context_dim: Optional[int] = None,
        skip_token_embedding: bool = False,
    ) -> None:
        super().__init__()
        if not skip_token_embedding:
            self.to_token_embedding: nn.Module = nn.Linear(token_dim, dim)
        else:
            if token_dim != dim:
                raise ValueError(f"token_dim ({token_dim}) != dim ({dim}) when skip_token_embedding=True")
            self.to_token_embedding = nn.Identity()

        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, dim))
        if emb_dropout_type == "normal":
            self.dropout: nn.Module = nn.Dropout(emb_dropout)
        else:
            self.dropout = _DropTokenDropout(emb_dropout)

        self.transformer = _TransformerCrossAttn(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            norm=norm,
            context_dim=context_dim,
        )

    def forward(self, inp: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.to_token_embedding(inp)
        n = x.shape[1]
        x = self.dropout(x)
        x = x + self.pos_embedding[:, :n]
        return self.transformer(x, context=context)


class MANOTransformerDecoderHead(nn.Module):
    """Cross-attention MANO Transformer Decoder matching `hamer/models/heads/mano_head.py`."""

    def __init__(
        self,
        num_hand_joints: int = HAMER_NUM_HAND_JOINTS,
        joint_rep_type: str = "6d",
        transformer_input: str = "zero",
        ief_iters: int = 1,
        dim: int = 1024,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 1024,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        emb_dropout_type: str = "drop",
        norm: str = "layer",
        context_dim: int = 1280,
        mean_params_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        if joint_rep_type != "6d":
            raise NotImplementedError(f"Only joint_rep_type='6d' is supported, got '{joint_rep_type}'")

        self.num_hand_joints = int(num_hand_joints)
        self.joint_rep_type = joint_rep_type
        self.joint_rep_dim = 6
        self.npose = self.joint_rep_dim * (self.num_hand_joints + 1)
        self.ief_iters = int(ief_iters)
        self.input_is_mean_shape = transformer_input == "mean_shape"

        token_dim = (self.npose + 10 + 3) if self.input_is_mean_shape else 1
        self.transformer = _TransformerDecoder(
            num_tokens=1,
            token_dim=token_dim,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
            emb_dropout_type=emb_dropout_type,
            norm=norm,
            context_dim=context_dim,
        )
        self.decpose = nn.Linear(dim, self.npose)
        self.decshape = nn.Linear(dim, 10)
        self.deccam = nn.Linear(dim, 3)

        if mean_params_path is not None and Path(mean_params_path).exists():
            mean_params = np.load(str(mean_params_path))
            init_hand_pose = torch.from_numpy(mean_params["pose"].astype(np.float32)).reshape(1, -1)
            init_betas = torch.from_numpy(mean_params["shape"].astype(np.float32)).reshape(1, -1)
            init_cam = torch.from_numpy(mean_params["cam"].astype(np.float32)).reshape(1, -1)
        else:
            # Safe defaults (overwritten automatically when loading `hamer.ckpt` state_dict!)
            init_hand_pose = _default_identity_rot6d(self.num_hand_joints + 1)
            init_betas = torch.zeros(1, 10, dtype=torch.float32)
            init_cam = torch.tensor([[0.9, 0.0, 0.0]], dtype=torch.float32)

        self.register_buffer("init_hand_pose", init_hand_pose)
        self.register_buffer("init_betas", init_betas)
        self.register_buffer("init_cam", init_cam)

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Decode spatial ViT features `(B, C, H', W')` into MANO rotation matrices & weak-persp cam."""
        batch_size = x.shape[0]
        tokens = rearrange(x, "b c h w -> b (h w) c")

        pred_hand_pose = self.init_hand_pose.expand(batch_size, -1)
        pred_betas = self.init_betas.expand(batch_size, -1)
        pred_cam = self.init_cam.expand(batch_size, -1)

        for _ in range(self.ief_iters):
            if self.input_is_mean_shape:
                query = torch.cat([pred_hand_pose, pred_betas, pred_cam], dim=1).unsqueeze(1)
            else:
                query = torch.zeros(batch_size, 1, 1, device=tokens.device, dtype=tokens.dtype)

            token_out = self.transformer(query, context=tokens).squeeze(1)
            pred_hand_pose = self.decpose(token_out) + pred_hand_pose
            pred_betas = self.decshape(token_out) + pred_betas
            pred_cam = self.deccam(token_out) + pred_cam

        # Convert 6D pose representations to SO(3) rotation matrices in float32 for numerical stability
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            rotmats = hamer_rot6d_to_rotmat(pred_hand_pose.float()).view(
                batch_size, self.num_hand_joints + 1, 3, 3
            )
            pred_mano_params = {
                "global_orient": rotmats[:, [0]],  # (B, 1, 3, 3)
                "hand_pose": rotmats[:, 1:],       # (B, 15, 3, 3)
                "betas": pred_betas.float(),       # (B, 10)
            }
            pred_cam_f = pred_cam.float()
        return pred_mano_params, pred_cam_f


# ==============================================================================
# Chumpy-Free Right-Hand MANO Layer (DexYCB 21-Joint Order)
# ==============================================================================

class HaMeRManoLayer(nn.Module):
    """Differentiable chumpy-free right-hand `smplx.MANOLayer` outputting DexYCB 21-joint order."""

    def __init__(
        self,
        mano_dir: Path | str,
        fingertip_indices: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        import smplx

        mano_path = Path(mano_dir)
        pkl_path = mano_path if mano_path.is_file() else (mano_path / "MANO_RIGHT.pkl")
        if not pkl_path.exists():
            raise FileNotFoundError(
                f"Missing MANO_RIGHT.pkl at {pkl_path}. Place official MANO_RIGHT.pkl in {mano_dir}."
            )

        clean_pkl = ensure_chumpy_free_mano_pkl(pkl_path)
        self.mano = smplx.MANOLayer(
            model_path=str(clean_pkl),
            is_rhand=True,
            use_pca=False,
            flat_hand_mean=True,
        )
        for p in self.mano.parameters():
            p.requires_grad_(False)

        tips = list(fingertip_indices) if fingertip_indices is not None else list(DEXYCB_FINGERTIP_VERT_INDICES)
        self.register_buffer("fingertip_indices", torch.tensor(tips, dtype=torch.long))
        self.register_buffer(
            "joint_reorder",
            torch.tensor(SMPLX16_PLUS_5TIPS_TO_DEXYCB21, dtype=torch.long),
        )

    @property
    def faces(self) -> np.ndarray:
        return np.asarray(self.mano.faces, dtype=np.int32)

    def forward(
        self,
        global_orient: torch.Tensor,
        hand_pose: torch.Tensor,
        betas: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run differentiable MANO LBS from rotation matrices.

        Args:
            global_orient: `(B, 1, 3, 3)` float32 rotation matrix.
            hand_pose:     `(B, 15, 3, 3)` float32 rotation matrices.
            betas:         `(B, 10)` float32 shape parameters.

        Returns:
            `verts (B, 778, 3)` and `joints (B, 21, 3)` in canonical right-hand local meters
            ordered according to DexYCB's 21-joint skeleton.
        """
        out = self.mano(
            global_orient=global_orient.float(),
            hand_pose=hand_pose.float(),
            betas=betas.float(),
        )
        verts = out.vertices  # (B, 778, 3)
        joints_16 = out.joints[:, :16, :]  # (B, 16, 3)
        tips_5 = torch.index_select(verts, dim=1, index=self.fingertip_indices)  # (B, 5, 3)
        joints_21_raw = torch.cat([joints_16, tips_5], dim=1)  # (B, 21, 3)
        joints_21 = torch.index_select(joints_21_raw, dim=1, index=self.joint_reorder)
        return verts, joints_21


# ==============================================================================
# Discovery Helpers (Checkpoint, Config YAML, Mean Params)
# ==============================================================================

def resolve_hamer_checkpoint(ckpt_dir: Path | str | None, checkpoint_path: Path | str | None = None) -> Optional[Path]:
    """Locate a HaMeR checkpoint (`.ckpt` or `.pth`) from an explicit path or directory tree."""
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Explicit HaMeR checkpoint not found: {p}")
        return p

    if ckpt_dir is None:
        return None

    root = Path(ckpt_dir)
    if root.is_file():
        return root
    if not root.exists():
        return None

    # Preferred standard locations inside `hamer_ckpt/` or unpacked `hamer_demo_data.tar.gz`
    preferred = [
        root / "hamer.ckpt",
        root / "checkpoints" / "hamer.ckpt",
        root / "hamer_ckpts" / "checkpoints" / "hamer.ckpt",
    ]
    for cand in preferred:
        if cand.exists():
            return cand

    for pattern in ("*.ckpt", "*.pth", "*.pt"):
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    return None


def _find_optional_file(search_roots: Iterable[Path], filename: str) -> Optional[Path]:
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.exists():
            return direct
        matches = sorted(root.rglob(filename))
        if matches:
            return matches[0]
    return None


def _parse_hamer_model_config(config_path: Path) -> Dict[str, Any]:
    """Extract MANO_HEAD hyperparameters from official `model_config.yaml` if present."""
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    parsed: Dict[str, Any] = {}
    head = raw.get("MODEL", {}).get("MANO_HEAD", {})
    if "JOINT_REP" in head:
        parsed["joint_rep_type"] = str(head["JOINT_REP"])
    if "TRANSFORMER_INPUT" in head:
        parsed["transformer_input"] = str(head["TRANSFORMER_INPUT"])
    if "IEF_ITERS" in head:
        parsed["ief_iters"] = int(head["IEF_ITERS"])

    td = head.get("TRANSFORMER_DECODER", {})
    for key in ("dim", "depth", "heads", "mlp_dim", "dim_head", "dropout", "emb_dropout", "norm", "context_dim"):
        if key in td:
            parsed[key] = td[key]
    return parsed


def _infer_arch_overrides_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    vit_cfg: Dict[str, Any],
    head_cfg: Dict[str, Any],
) -> None:
    """Auto-infer critical dimensions from a loaded `state_dict` when `model_config.yaml` is absent."""
    # Backbone overrides
    if "backbone.pos_embed" in state_dict:
        vit_cfg["embed_dim"] = int(state_dict["backbone.pos_embed"].shape[-1])
    block_indices = {
        int(k.split(".")[2])
        for k in state_dict
        if k.startswith("backbone.blocks.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
    }
    if block_indices:
        vit_cfg["depth"] = max(block_indices) + 1

    # Decoder head overrides
    tok_w = state_dict.get("mano_head.transformer.to_token_embedding.weight")
    if tok_w is not None:
        head_cfg["dim"] = int(tok_w.shape[0])
        in_dim = int(tok_w.shape[1])
        head_cfg["transformer_input"] = "mean_shape" if in_dim > 1 else "zero"

    kv_w = state_dict.get("mano_head.transformer.transformer.layers.0.1.fn.to_kv.weight")
    if kv_w is not None:
        head_cfg["context_dim"] = int(kv_w.shape[1])

    ff_w = state_dict.get("mano_head.transformer.transformer.layers.0.2.fn.net.0.weight")
    if ff_w is not None:
        head_cfg["mlp_dim"] = int(ff_w.shape[0])

    dec_layer_indices = {
        int(k.split(".")[4])
        for k in state_dict
        if k.startswith("mano_head.transformer.transformer.layers.")
        and len(k.split(".")) > 4
        and k.split(".")[4].isdigit()
    }
    if dec_layer_indices:
        head_cfg["depth"] = max(dec_layer_indices) + 1


# ==============================================================================
# Unified HaMeRWrapper (Public Contract for Tracks 1, 2, 3, and 4)
# ==============================================================================

class HaMeRWrapper(nn.Module):
    """Unified HaMeR interface for ViT-H feature extraction and 3D hand mesh prediction.

    Args:
        ckpt_dir:        Directory containing pretrained HaMeR weights (e.g. `hamer.ckpt`)
                         or direct path to a `.ckpt`/`.pth` checkpoint file.
        mano_dir:        Directory containing `MANO_RIGHT.pkl` (optional if only calling
                         `extract_vit_features`).
        device:          Target torch device (`'cuda'`, `'cpu'`, or `torch.device`).
        freeze_backbone: When True (default), freezes all `ViT-H` backbone weights and
                         keeps the backbone permanently in `.eval()` mode (disabling
                         `DropPath(0.55)`) even when `wrapper.train()` is called.
        checkpoint_path: Optional explicit checkpoint path overriding `ckpt_dir` search.
        load_weights:    If True (default), loads checkpoint weights into backbone & head.
                         Set False for fast synthetic-tensor unit tests.
        gradient_checkpointing: Enable activation checkpointing in ViT blocks for
                         memory-efficient Part 2B fine-tuning on Colab T4 (16 GB).
        backbone_cfg:    Optional dict overriding `DEFAULT_VIT_H_CFG` (e.g. tiny ViT in tests).
        head_cfg:        Optional dict overriding `DEFAULT_MANO_HEAD_CFG`.
        mano_layer:      Optional custom MANO module `(global_orient, hand_pose, betas) -> (verts, joints)`
                         for unit testing without MPI `.pkl` files.
        fingertip_indices: Custom 5 fingertip vertex indices (defaults to DexYCB indices).
        strict_load:     Require 100% matching `backbone.*` and `mano_head.*` keys on load.
    """

    def __init__(
        self,
        ckpt_dir: Path | str | None = None,
        mano_dir: Path | str | None = None,
        device: torch.device | str = "cpu",
        freeze_backbone: bool = True,
        *,
        checkpoint_path: Path | str | None = None,
        load_weights: bool = True,
        gradient_checkpointing: bool = False,
        backbone_cfg: Dict[str, Any] | None = None,
        head_cfg: Dict[str, Any] | None = None,
        mano_layer: nn.Module | None = None,
        fingertip_indices: Sequence[int] | None = None,
        strict_load: bool = True,
    ) -> None:
        super().__init__()
        self._target_device = torch.device(device)
        self.freeze_backbone = bool(freeze_backbone)
        self._freeze_patch_embed = bool(freeze_backbone)
        self._num_frozen_vit_blocks = 0
        self.focal_length = HAMER_DEFAULT_FOCAL_LENGTH
        self.image_size = HAMER_IMAGE_SIZE

        vit_params = dict(DEFAULT_VIT_H_CFG)
        if backbone_cfg:
            vit_params.update(backbone_cfg)
        vit_params["use_checkpoint"] = bool(gradient_checkpointing)

        decoder_params = dict(DEFAULT_MANO_HEAD_CFG)
        if head_cfg:
            decoder_params.update(head_cfg)

        # Resolve checkpoint & optional companion files (`model_config.yaml`, `mano_mean_params.npz`)
        resolved_ckpt = resolve_hamer_checkpoint(ckpt_dir, checkpoint_path=checkpoint_path) if load_weights else None
        search_roots: list[Path] = []
        if resolved_ckpt is not None:
            search_roots.extend([resolved_ckpt.parent, resolved_ckpt.parent.parent])
        if ckpt_dir is not None:
            search_roots.append(Path(ckpt_dir))

        if load_weights and resolved_ckpt is None:
            raise FileNotFoundError(
                f"No HaMeR checkpoint (.ckpt/.pth) found under '{ckpt_dir}'. "
                "Upload `hamer.ckpt` (and optionally `model_config.yaml` / `mano_mean_params.npz` "
                "from `hamer_demo_data.tar.gz`) into MyDrive/HOI_AML_2026/raw/hamer_ckpt/."
            )

        # Parse companion `model_config.yaml` if available (only when user didn't pass custom head_cfg)
        if head_cfg is None:
            cfg_yaml = _find_optional_file(search_roots, "model_config.yaml")
            if cfg_yaml is not None:
                decoder_params.update(_parse_hamer_model_config(cfg_yaml))

        raw_state_dict: Optional[Dict[str, torch.Tensor]] = None
        if load_weights and resolved_ckpt is not None:
            raw_state_dict = load_hamer_state_dict(resolved_ckpt)
            # Only auto-infer architectural sizes when user did not pass explicit test overrides
            if backbone_cfg is None and head_cfg is None:
                _infer_arch_overrides_from_state_dict(raw_state_dict, vit_params, decoder_params)

        mean_params_file = _find_optional_file(search_roots, "mano_mean_params.npz")
        if mean_params_file is not None and "mean_params_path" not in decoder_params:
            decoder_params["mean_params_path"] = mean_params_file

        # Build ViT-H backbone and Transformer Decoder head
        self.backbone = HaMeRViT(**vit_params)
        self.mano_head = MANOTransformerDecoderHead(**decoder_params)
        self.feature_dim = int(self.backbone.embed_dim)

        # Build chumpy-free right-hand MANO layer (or accept injected test layer)
        self.mano: Optional[nn.Module] = None
        self._mano_dir = Path(mano_dir) if mano_dir is not None else None
        if mano_layer is not None:
            self.mano = mano_layer
        elif self._mano_dir is not None:
            pkl_candidate = self._mano_dir if self._mano_dir.is_file() else (self._mano_dir / "MANO_RIGHT.pkl")
            if pkl_candidate.exists():
                self.mano = HaMeRManoLayer(self._mano_dir, fingertip_indices=fingertip_indices)
            else:
                logger.warning(
                    "MANO_RIGHT.pkl not found at %s; `extract_vit_features()` will work, "
                    "but `predict_hand()` requires MANO_RIGHT.pkl.",
                    pkl_candidate,
                )

        # Load checkpoint weights into `backbone` and `mano_head`
        self.loaded_checkpoint_path: Optional[Path] = None
        if raw_state_dict is not None:
            self.load_weights_from_state_dict(raw_state_dict, strict=strict_load)
            self.loaded_checkpoint_path = resolved_ckpt

        # Apply backbone freeze policy and move to target device
        self.set_backbone_frozen(self.freeze_backbone)
        self.to(self._target_device)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def load_weights_from_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
    ) -> Tuple[list[str], list[str]]:
        """Load `backbone.*` and `mano_head.*` weights from a HaMeR or fine-tuned `state_dict`.

        Training-only keys from official Lightning `hamer.ckpt` (`discriminator.*`,
        `mano.*`, `initialized`, loss modules) are cleanly ignored.
        """
        backbone_sd: Dict[str, torch.Tensor] = {}
        head_sd: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            clean_k = k[len("module."):] if k.startswith("module.") else k
            if clean_k.startswith("backbone."):
                backbone_sd[clean_k[len("backbone."):]] = v
            elif clean_k.startswith("mano_head."):
                head_sd[clean_k[len("mano_head."):]] = v

        if not backbone_sd:
            raise KeyError(
                "No 'backbone.*' keys found in checkpoint state_dict. "
                f"Sample keys: {list(state_dict.keys())[:8]}"
            )

        b_res = self.backbone.load_state_dict(backbone_sd, strict=strict)
        missing = [f"backbone.{k}" for k in b_res.missing_keys]
        unexpected = [f"backbone.{k}" for k in b_res.unexpected_keys]

        if head_sd:
            h_res = self.mano_head.load_state_dict(head_sd, strict=strict)
            missing.extend(f"mano_head.{k}" for k in h_res.missing_keys)
            unexpected.extend(f"mano_head.{k}" for k in h_res.unexpected_keys)
        elif strict:
            raise KeyError(
                "No 'mano_head.*' keys found in checkpoint state_dict while `strict=True`."
            )

        return missing, unexpected

    def set_backbone_frozen(self, frozen: bool = True, unfreeze_last_n_blocks: int = 0) -> None:
        """Freeze or selectively unfreeze the ViT-H backbone (for Part 2B & Part 3)."""
        n_blocks = len(self.backbone.blocks)
        self.freeze_backbone = bool(frozen) and (unfreeze_last_n_blocks <= 0)
        if frozen and unfreeze_last_n_blocks <= 0:
            self._freeze_patch_embed = True
            self._num_frozen_vit_blocks = n_blocks
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        elif frozen and unfreeze_last_n_blocks > 0:
            # Partial unfreezing: freeze patch_embed, pos_embed, and earlier blocks; unfreeze tail + last_norm
            n_unfreeze = min(int(unfreeze_last_n_blocks), n_blocks)
            self._freeze_patch_embed = True
            self._num_frozen_vit_blocks = n_blocks - n_unfreeze
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for blk in self.backbone.blocks[-n_unfreeze:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in self.backbone.last_norm.parameters():
                p.requires_grad_(True)
            # Keep frozen prefix in `.eval()` so DropPath(0.55) does not inject noise into frozen blocks
            self.backbone.patch_embed.eval()
            for blk in self.backbone.blocks[: self._num_frozen_vit_blocks]:
                blk.eval()
        else:
            self._freeze_patch_embed = False
            self._num_frozen_vit_blocks = 0
            for p in self.backbone.parameters():
                p.requires_grad_(True)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing inside ViT blocks (saves VRAM on Colab T4)."""
        self.backbone.use_checkpoint = bool(enabled)

    def set_drop_path_rate(self, drop_path_rate: float) -> None:
        """Update stochastic depth (`DropPath`) probabilities across ViT blocks.

        Official HaMeR pretraining uses `drop_path_rate=0.55` for 1M-step training; lowering
        it (e.g., `0.0` or `0.1`) during short Part 2B fine-tuning prevents randomly dropping
        half of the unfrozen tail blocks on every batch (zero state_dict key changes).
        """
        rate = float(drop_path_rate)
        if rate < 0.0 or rate >= 1.0:
            raise ValueError(f"drop_path_rate must be in [0.0, 1.0), got {rate}")
        dpr = np.linspace(0.0, rate, len(self.backbone.blocks)).tolist()
        for blk, p in zip(self.backbone.blocks, dpr):
            blk.drop_path = DropPath(p) if p > 0.0 else nn.Identity()

    def train(self, mode: bool = True) -> "HaMeRWrapper":
        """Override `train()` so frozen ViT blocks stay in `.eval()` (no DropPath noise)."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        else:
            if self._freeze_patch_embed:
                self.backbone.patch_embed.eval()
            for blk in self.backbone.blocks[: self._num_frozen_vit_blocks]:
                blk.eval()
        if self.mano is not None:
            self.mano.eval()
        return self

    def _prepare_vit_input(self, images: torch.Tensor) -> torch.Tensor:
        """Adapt `(B, 3, 256, 256)` batch-contract crops to HaMeR's `(B, 3, 256, 192)` ViT input."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images tensor of shape (B, 3, H, W), got {tuple(images.shape)}")

        _, _, h, w = images.shape
        target_h, target_w = self.backbone.patch_embed.img_size

        # Exact official HaMeR convention: 256x256 square crop -> central 256x192 slice
        if h == HAMER_IMAGE_SIZE and w == HAMER_IMAGE_SIZE and (target_h, target_w) == (256, 192):
            return images[:, :, :, 32:-32]

        if (h, w) == (target_h, target_w):
            return images

        # General fallback preserving square aspect ratio before central crop if square input
        if h == w and target_h > target_w:
            resized = F.interpolate(images, size=(target_h, target_h), mode="bilinear", align_corners=False)
            margin = (target_h - target_w) // 2
            return resized[:, :, :, margin : margin + target_w]

        return F.interpolate(images, size=(target_h, target_w), mode="bilinear", align_corners=False)

    def extract_vit_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract spatial ViT-H feature map `(B, C, H', W')` from `(B, 3, 256, 256)` RGB crops.

        Used directly by `scripts/cache_vit_features.py` (Track 1) and `HOINet` (Track 3).
        For standard ViT-H/16, outputs shape `(B, 1280, 16, 12)`.
        """
        x = self._prepare_vit_input(images)
        if self.freeze_backbone:
            with torch.no_grad():
                return self.backbone(x)
        return self.backbone(x)

    def predict_hand(
        self,
        image: torch.Tensor,
        crop_meta: torch.Tensor,
        intrinsics: torch.Tensor,
        is_left_hand: torch.Tensor,
        *,
        crop_already_flipped: bool = True,
    ) -> Dict[str, Any]:
        """Predict full-image DexYCB camera-space 3D hand mesh (778 verts) and 21 joints (meters).

        Args:
            image:        `(B, 3, 256, 256)` ImageNet-normalized RGB hand crops.
            crop_meta:    `(B, 7)` CLIFF-style crop metadata from `data/transforms.py::build_crop_meta`.
            intrinsics:   `(B, 3, 3)` real DexYCB camera intrinsics `K`.
            is_left_hand: `(B,)` binary indicator (`1` for left hand, `0` for right hand).
            crop_already_flipped: Set True (default) when `DexYCBHOIDataset` ran with
                          `canonical_right_hand=True` (so left-hand crops and `crop_meta[:, 0]`
                          are already horizontally flipped). Set False if passing unflipped
                          left-hand crops directly.

        Returns:
            Dictionary containing:
              - `pred_hand_verts`:        `(B, 778, 3)` float32 in DexYCB camera space (meters)
              - `pred_hand_joints`:       `(B, 21, 3)` float32 in DexYCB 21-joint order (meters)
              - `pred_hand_verts_local`:  `(B, 778, 3)` canonical right-hand local mesh (meters)
              - `pred_hand_joints_local`: `(B, 21, 3)` canonical right-hand local 21 joints (meters)
              - `pred_cam`:               `(B, 3)` weak-perspective `[s, tx, ty]` in crop space
              - `pred_cam_t_crop`:        `(B, 3)` crop-space translation (`focal=5000`)
              - `pred_cam_t_full`:        `(B, 3)` full-image DexYCB translation (meters)
              - `pred_mano_params`:       dict with `global_orient (B,1,3,3)`, `hand_pose (B,15,3,3)`, `betas (B,10)`
              - `vit_features`:           `(B, C, 16, 12)` spatial ViT-H feature map
        """
        if self.mano is None:
            raise RuntimeError(
                "MANO layer is not initialized. Pass a valid `mano_dir` containing `MANO_RIGHT.pkl` "
                "(or an explicit `mano_layer`) to `HaMeRWrapper` before calling `predict_hand()`."
            )

        dev = self.device
        img = image.to(dev)
        cmeta = crop_meta.to(dev)
        K = intrinsics.to(dev)
        is_left = is_left_hand.to(dev)

        if not crop_already_flipped:
            left_mask = is_left.to(dtype=torch.bool).reshape(-1)
            if left_mask.any():
                img = torch.where(left_mask[:, None, None, None], torch.flip(img, dims=[-1]), img)
                cmeta = cmeta.clone()
                cmeta[left_mask, 0] = -cmeta[left_mask, 0]

        vit_features = self.extract_vit_features(img)
        pred_mano_params, pred_cam = self.mano_head(vit_features)

        # Run MANO kinematics + camera geometry in float32 for numerical stability under fp16 AMP
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            verts_local, joints_local = self.mano(
                global_orient=pred_mano_params["global_orient"].float(),
                hand_pose=pred_mano_params["hand_pose"].float(),
                betas=pred_mano_params["betas"].float(),
            )
            pred_cam_t_crop = cam_crop_to_crop_translation(
                pred_cam.float(),
                focal_length=self.focal_length,
                img_size=self.image_size,
            )
            cam_t_eff = cam_crop_to_full_calibrated(pred_cam.float(), cmeta.float(), K.float())

            verts_eff = verts_local + cam_t_eff.unsqueeze(1)
            joints_eff = joints_local + cam_t_eff.unsqueeze(1)

            # Exact 3D X-axis un-flip for left-hand sequences back into DexYCB camera frame
            verts_cam = unflip_left_hand_3d(verts_eff, is_left)
            joints_cam = unflip_left_hand_3d(joints_eff, is_left)
            cam_t_full = unflip_left_hand_3d(cam_t_eff, is_left)

        return {
            "pred_hand_verts": verts_cam,
            "pred_hand_joints": joints_cam,
            "pred_hand_verts_local": verts_local,
            "pred_hand_joints_local": joints_local,
            "pred_cam": pred_cam.float(),
            "pred_cam_t_crop": pred_cam_t_crop,
            "pred_cam_t_full": cam_t_full,
            "pred_mano_params": pred_mano_params,
            "vit_features": vit_features,
        }

    def forward(
        self,
        image: torch.Tensor,
        crop_meta: torch.Tensor,
        intrinsics: torch.Tensor,
        is_left_hand: torch.Tensor,
        *,
        crop_already_flipped: bool = True,
    ) -> Dict[str, Any]:
        return self.predict_hand(
            image=image,
            crop_meta=crop_meta,
            intrinsics=intrinsics,
            is_left_hand=is_left_hand,
            crop_already_flipped=crop_already_flipped,
        )
