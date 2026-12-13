"""Differentiable PyTorch MANO layer, SO(3) math helper, and CPU mock backbone for Part 3.

Lives under `models/` (Lab 3 rule: all `nn.Module` layers live in `models/`, and keeps
`utils/mano_utils.py` and `utils/geometry.py` untouched for zero-conflict parallel Git work).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.mano_utils import (
    DEXYCB_FINGERTIP_VERT_INDICES,
    SMPLX16_PLUS_5TIPS_TO_DEXYCB21,
    ensure_chumpy_free_mano_pkl,
)

VIT_H_EMBED_DIM: int = 1280


def rotmat_to_quat_torch(R: torch.Tensor, canonical_positive_w: bool = True) -> torch.Tensor:
    """Differentiable conversion of (..., 3, 3) SO(3) matrices to unit quaternions (..., 4) (w, x, y, z).

    All 4 Shepperd branches clamp arguments before `sqrt` so unselected `torch.where`
    branches never produce `NaN` gradients during backpropagation.
    """
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = m00 + m11 + m22

    s0 = 2.0 * torch.sqrt(torch.clamp(1.0 + tr, min=1e-8))
    q0 = torch.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], dim=-1)

    s1 = 2.0 * torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-8))
    q1 = torch.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], dim=-1)

    s2 = 2.0 * torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=1e-8))
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], dim=-1)

    s3 = 2.0 * torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=1e-8))
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], dim=-1)

    cond0 = (tr > 0.0).unsqueeze(-1)
    cond1 = ((m00 > m11) & (m00 > m22)).unsqueeze(-1)
    cond2 = (m11 > m22).unsqueeze(-1)

    q = torch.where(cond0, q0, torch.where(cond1, q1, torch.where(cond2, q2, q3)))
    q = F.normalize(q, dim=-1, eps=1e-8)
    if canonical_positive_w:
        sign = torch.where(q[..., :1] < -1e-6, -torch.ones_like(q[..., :1]), torch.ones_like(q[..., :1]))
        q = q * sign
    return q


class MockViTBackbone(nn.Module):
    """Lightweight frozen spatial backbone `(B, 3, H, W) -> (B, C, 16, 16)` for local CPU testing."""

    def __init__(self, out_channels: int = VIT_H_EMBED_DIM) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.GELU(),
            nn.Conv2d(64, self.out_channels, kernel_size=3, stride=4, padding=1, bias=False),
        )
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "MockViTBackbone":
        return super().train(False)

    def extract_vit_features(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.extract_vit_features(image)


class DifferentiableDexYCBMano(nn.Module):
    """Autograd-compatible PyTorch MANO layer matching DexYCB's 48D PCA pose + 3D translation.

    Reuses `ensure_chumpy_free_mano_pkl` and the 45x45 PCA basis from `utils/mano_utils.py`,
    keeping internal MANO weights frozen while letting gradients flow back into predicted
    `mano_pose (B, 48)` and `mano_trans (B, 3)` across mixed right/left-hand batches.
    """

    def __init__(
        self,
        mano_dir: Path | str | None = None,
        use_mock: bool = False,
        fingertip_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.use_mock = bool(use_mock)
        self.fingertip_indices = fingertip_indices or list(DEXYCB_FINGERTIP_VERT_INDICES)

        if self.use_mock:
            gen = torch.Generator().manual_seed(2026)
            v_template = torch.randn(778, 3, generator=gen) * 0.04
            pose_basis = torch.randn(48, 778, 3, generator=gen) * 0.008
            shape_basis = torch.randn(10, 778, 3, generator=gen) * 0.003
            j_weights = torch.softmax(torch.randn(21, 778, generator=gen), dim=-1)
            v_template = v_template - (j_weights[0:1] @ v_template)
            self.register_buffer("mock_v_template", v_template)
            self.register_buffer("mock_pose_basis", pose_basis)
            self.register_buffer("mock_shape_basis", shape_basis)
            self.register_buffer("mock_j_weights", j_weights)
            self.right_layer = None
            self.left_layer = None
            return

        import smplx

        if mano_dir is None:
            raise ValueError("`mano_dir` is required when `use_mock=False`.")
        mano_path = Path(mano_dir)
        layers: Dict[str, nn.Module] = {}
        for side, fname, is_rhand in [
            ("right", "MANO_RIGHT.pkl", True),
            ("left", "MANO_LEFT.pkl", False),
        ]:
            pkl_path = mano_path / fname
            if not pkl_path.exists():
                raise FileNotFoundError(
                    f"Missing {fname} in {mano_path}. Place MANO_RIGHT.pkl and MANO_LEFT.pkl "
                    "in MANO_DIR (or pass `use_mock=True` for unit tests)."
                )
            clean_pkl = ensure_chumpy_free_mano_pkl(pkl_path)
            with clean_pkl.open("rb") as f:
                clean_data = pickle.load(f)
            comps = np.asarray(clean_data["hands_components"], dtype=np.float32)[:45]
            self.register_buffer(f"{side}_pca_comp", torch.from_numpy(comps))

            layer = smplx.create(
                model_path=str(clean_pkl),
                model_type="mano",
                is_rhand=is_rhand,
                use_pca=False,
                flat_hand_mean=False,
            )
            layer.eval()
            for p in layer.parameters():
                p.requires_grad_(False)
            layers[side] = layer

        self.right_layer = layers["right"]
        self.left_layer = layers["left"]

    def train(self, mode: bool = True) -> "DifferentiableDexYCBMano":
        super().train(False)
        if self.right_layer is not None:
            self.right_layer.eval()
        if self.left_layer is not None:
            self.left_layer.eval()
        return self

    def _forward_side_smplx(
        self,
        side: str,
        pose_48: torch.Tensor,
        trans_3: torch.Tensor,
        betas_10: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        layer = self.right_layer if side == "right" else self.left_layer
        pca_comp: torch.Tensor = getattr(self, f"{side}_pca_comp")
        hand_pose_aa = torch.matmul(pose_48[:, 3:48], pca_comp)
        out = layer(
            global_orient=pose_48[:, :3],
            hand_pose=hand_pose_aa,
            betas=betas_10,
            transl=trans_3,
        )
        verts = out.vertices
        tips_5 = verts[:, self.fingertip_indices, :]
        joints_21 = torch.cat([out.joints[:, :16, :], tips_5], dim=1)[:, SMPLX16_PLUS_5TIPS_TO_DEXYCB21, :]
        return verts, joints_21

    def forward(
        self,
        mano_pose: torch.Tensor,
        mano_trans: torch.Tensor,
        mano_betas: Optional[torch.Tensor] = None,
        is_left_hand: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable MANO vertices `(B, 778, 3)` and 21 joints `(B, 21, 3)` in meters."""
        device_type = mano_pose.device.type if mano_pose.device.type in {"cuda", "cpu"} else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            pose_f = mano_pose.float()
            trans_f = mano_trans.float()
            bsz = pose_f.shape[0]

            if mano_betas is None:
                betas_f = pose_f.new_zeros((bsz, 10))
            else:
                betas_f = mano_betas.float()
                if betas_f.ndim == 1:
                    betas_f = betas_f.unsqueeze(0).expand(bsz, -1)

            left_mask = (
                torch.zeros(bsz, dtype=torch.bool, device=pose_f.device)
                if is_left_hand is None
                else is_left_hand.to(device=pose_f.device).bool().view(-1)
            )

            if self.use_mock:
                v_base = self.mock_v_template.unsqueeze(0).expand(bsz, -1, -1).clone()
                if left_mask.any():
                    v_base[left_mask, :, 0] = -v_base[left_mask, :, 0]
                verts = (
                    v_base
                    + torch.einsum("bp,pvc->bvc", pose_f, self.mock_pose_basis)
                    + torch.einsum("bs,svc->bvc", betas_f, self.mock_shape_basis)
                    + trans_f.unsqueeze(1)
                )
                return verts, torch.einsum("jv,bvc->bjc", self.mock_j_weights, verts)

            right_mask = ~left_mask
            if right_mask.all():
                return self._forward_side_smplx("right", pose_f, trans_f, betas_f)
            if left_mask.all():
                return self._forward_side_smplx("left", pose_f, trans_f, betas_f)

            verts = pose_f.new_zeros((bsz, 778, 3))
            joints = pose_f.new_zeros((bsz, 21, 3))
            r_idx = torch.nonzero(right_mask, as_tuple=False).squeeze(-1)
            l_idx = torch.nonzero(left_mask, as_tuple=False).squeeze(-1)

            v_r, j_r = self._forward_side_smplx("right", pose_f[r_idx], trans_f[r_idx], betas_f[r_idx])
            v_l, j_l = self._forward_side_smplx("left", pose_f[l_idx], trans_f[l_idx], betas_f[l_idx])
            return (
                verts.index_copy(0, r_idx, v_r).index_copy(0, l_idx, v_l),
                joints.index_copy(0, r_idx, j_r).index_copy(0, l_idx, j_l),
            )
