"""Part 3 — Joint Hand-Object Interaction Pose Estimation Network (`HOINet`).

Modular PyTorch architecture mirroring Figure 3 of the project specification:
  1. `SharedFeatureEncoder` : frozen ViT-H pooling (+ optional CLIFF `crop_meta`) -> `(B, 512)`
  2. `HandPoseHead`         : Hand Head 1 -> MANO 48D pose + global 3D translation (meters)
  3. `HandJointsHead`       : Hand Head 2 -> 21 wrist-relative 3D hand joints (meters)
  4. `ObjectPoseHead`       : Object Head -> YCB embedding + 3D translation & 3D rotation
  5. `HOINet`               : orchestrates the 4 modules + optional `DifferentiableDexYCBMano`

Locked Track 3 / Track 4 interface contract:
  - `LATENT_DIM = 512`
  - `extract_shared_features(image, crop_meta=None, cached_vit_feat=None) -> (B, 512)`
  - `forward(image, crop_meta, obj_class_idx, ...) -> dict` with mandatory keys:
    `mano_pose`, `mano_trans`, `hand_joints_3d_rel`, `obj_trans`, `obj_quat`, `obj_rotmat`, `shared_feat`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mano_diff import (
    VIT_H_EMBED_DIM,
    DifferentiableDexYCBMano,
    MockViTBackbone,
    rotmat_to_quat_torch,
)
from utils.geometry import NUM_YCB_CLASSES, quat_to_rotmat_torch, rot6d_to_rotmat_torch

LATENT_DIM: int = 512
CROP_META_DIM: int = 7


class _ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block stabilizing 3D coordinate regression."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SharedFeatureEncoder(nn.Module):
    """Frozen ViT-H spatial pooling + optional CLIFF `crop_meta (7D)` fusion -> `(B, 512)`."""

    def __init__(
        self,
        backbone: Optional[nn.Module],
        backbone_dim: int = VIT_H_EMBED_DIM,
        proj_hidden_dim: int = 1024,
        latent_dim: int = LATENT_DIM,
        use_crop_meta: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        if self.backbone is not None:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        self.use_crop_meta = bool(use_crop_meta)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.vit_norm = nn.LayerNorm(int(backbone_dim))

        crop_dim = 64 if self.use_crop_meta else 0
        self.crop_encoder = (
            nn.Sequential(
                nn.Linear(CROP_META_DIM, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            if self.use_crop_meta
            else None
        )
        self.shared_proj = nn.Sequential(
            nn.Linear(int(backbone_dim) + crop_dim, int(proj_hidden_dim)),
            nn.LayerNorm(int(proj_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(proj_hidden_dim), int(latent_dim)),
            nn.LayerNorm(int(latent_dim)),
        )

    def train(self, mode: bool = True) -> "SharedFeatureEncoder":
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def _pool_vit(
        self,
        image: Optional[torch.Tensor],
        cached_vit_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if cached_vit_feat is not None:
            feat = cached_vit_feat
            if feat.ndim == 4:
                feat = self.pool(feat).flatten(1)
            elif feat.ndim == 3:
                feat = feat.mean(dim=1)
            return feat

        if image is None:
            raise ValueError("Provide either `image` or `cached_vit_feat` to HOINet.")
        if self.backbone is None:
            raise RuntimeError("`backbone` is None and no `cached_vit_feat` was supplied.")

        with torch.no_grad():
            raw = self.backbone.extract_vit_features(image) if hasattr(self.backbone, "extract_vit_features") else self.backbone(image)

        if raw.ndim == 4:
            return self.pool(raw).flatten(1).detach()
        if raw.ndim == 3:
            return raw.mean(dim=1).detach()
        if raw.ndim == 2:
            return raw.detach()
        raise ValueError(f"Unsupported ViT feature shape: {tuple(raw.shape)}")

    def forward(
        self,
        image: Optional[torch.Tensor] = None,
        crop_meta: Optional[torch.Tensor] = None,
        cached_vit_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooled = self._pool_vit(image=image, cached_vit_feat=cached_vit_feat)
        dtype = self.vit_norm.weight.dtype
        normed = self.vit_norm(pooled.to(dtype=dtype))
        if self.use_crop_meta and self.crop_encoder is not None:
            c_in = normed.new_zeros((normed.shape[0], CROP_META_DIM)) if crop_meta is None else crop_meta.to(device=normed.device, dtype=dtype)
            fused = torch.cat([normed, self.crop_encoder(c_in)], dim=-1)
        else:
            fused = normed
        return self.shared_proj(fused)


class HandPoseHead(nn.Module):
    """Hand Head 1 (MLP): predicts MANO 48D pose + global 3D translation (meters)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        use_cliff_trans: bool = False,
        default_depth_m: float = 0.65,
        min_depth_m: float = 0.10,
    ) -> None:
        super().__init__()
        self.use_cliff_trans = bool(use_cliff_trans)
        self.default_depth_m = float(default_depth_m)
        self.min_depth_m = float(min_depth_m)
        # Exact inverse softplus so `softplus(0 + z_bias) + min_depth_m == default_depth_m`
        self.z_softplus_bias = math.log(math.expm1(max(self.default_depth_m - self.min_depth_m, 1e-3)))

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            _ResidualMLPBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 48 + 3),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        crop_meta: Optional[torch.Tensor],
        sign_x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.mlp(features)
        mano_pose = out[:, :48]
        raw_t = out[:, 48:51]

        if self.use_cliff_trans and crop_meta is not None:
            # Pinhole back-projection along crop center ray: X = (rx + dx)*Z, Y = (ry + dy)*Z
            z_cam = F.softplus(raw_t[:, 2] + self.z_softplus_bias) + self.min_depth_m
            x_canon = (crop_meta[:, 0] + raw_t[:, 0]) * z_cam
            y_cam = (crop_meta[:, 1] + raw_t[:, 1]) * z_cam
        else:
            x_canon = raw_t[:, 0]
            y_cam = raw_t[:, 1]
            z_cam = raw_t[:, 2] + self.default_depth_m

        canon_trans = torch.stack([x_canon, y_cam, z_cam], dim=-1)
        mano_trans = torch.stack([x_canon * sign_x, y_cam, z_cam], dim=-1)
        return mano_pose, mano_trans, canon_trans


class HandJointsHead(nn.Module):
    """Hand Head 2 (MLP): regresses 21 wrist-relative 3D hand joints (joint 0 anchored at 0)."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            _ResidualMLPBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 21 * 3),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: torch.Tensor, sign_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.mlp(features).view(features.shape[0], 21, 3)
        joints_canon = raw - raw[:, 0:1, :]
        ones = torch.ones_like(sign_x)
        joints_rel = joints_canon * torch.stack([sign_x, ones, ones], dim=-1).unsqueeze(1)
        return joints_rel, joints_canon


class ObjectRGBEncoder(nn.Module):
    """Spatial RGB encoder capturing 3D object orientation cues (`dinov2_vits14` or `resnet18`).

    Preserves a 4x4 spatial feature grid (rather than 1x1 global average pooling) so
    the object head can read 2D spatial edges, corners, and in-plane orientation that
    a frozen hand-only ViT-H backbone ignores.
    """

    def __init__(
        self,
        out_dim: int = 256,
        dropout: float = 0.2,
        pretrained: bool = True,
        freeze_early: bool = True,
        backbone_name: str = "resnet18",
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name).lower()
        self.freeze_early = bool(freeze_early)
        self.out_dim = int(out_dim)

        if self.backbone_name == "dinov2_vits14":
            import timm

            try:
                vit = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=bool(pretrained),
                    dynamic_img_size=True,
                )
            except Exception as exc:  # Offline / air-gapped fallback
                warnings.warn(f"Could not load pretrained DINOv2-Small weights ({exc}); using random init.")
                vit = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=False,
                    dynamic_img_size=True,
                )
            for p in vit.parameters():
                p.requires_grad = False
            vit.eval()
            self.backbone: Optional[nn.Module] = vit
            self.num_prefix_tokens = int(getattr(vit, "num_prefix_tokens", 1))
            embed_dim = int(getattr(vit, "embed_dim", 384))
            self.spatial_conv = nn.Sequential(
                nn.Conv2d(embed_dim, 64, kernel_size=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(1),
            )
            self.fuse = nn.Sequential(
                nn.LayerNorm(embed_dim + 64 * 16),
                nn.Linear(embed_dim + 64 * 16, self.out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.stem = None
            self.high_layers = None
            self.spatial_neck = None
        elif self.backbone_name == "resnet18":
            from torchvision.models import ResNet18_Weights, resnet18

            weights = ResNet18_Weights.DEFAULT if pretrained else None
            try:
                net = resnet18(weights=weights)
            except Exception as exc:  # Offline / air-gapped fallback when loading checkpoints
                warnings.warn(f"Could not load pretrained ResNet-18 weights ({exc}); using random init.")
                net = resnet18(weights=None)

            self.backbone = None
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
            self.high_layers = nn.Sequential(net.layer3, net.layer4)
            self.spatial_neck = nn.Sequential(
                nn.Conv2d(512, 64, kernel_size=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(1),
                nn.LayerNorm(64 * 16),
                nn.Linear(64 * 16, self.out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.spatial_conv = None
            self.fuse = None
            if self.freeze_early:
                for p in self.stem.parameters():
                    p.requires_grad = False
                self.stem.eval()
        else:
            raise ValueError(f"Unsupported obj_rgb_backbone: '{backbone_name}' (use 'dinov2_vits14' or 'resnet18').")

    def train(self, mode: bool = True) -> "ObjectRGBEncoder":
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        if self.stem is not None and self.freeze_early:
            self.stem.eval()
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "dinov2_vits14":
            assert self.backbone is not None and self.spatial_conv is not None and self.fuse is not None
            x = image if image.shape[-2:] == (224, 224) else F.interpolate(
                image, size=(224, 224), mode="bilinear", align_corners=False
            )
            with torch.no_grad():
                tokens = self.backbone.forward_features(x)  # (B, 1 + 256, 384)
            cls_tok = tokens[:, 0]
            patches = tokens[:, self.num_prefix_tokens:]
            bsz, n_tok, dim = patches.shape
            grid = int(round(math.sqrt(n_tok)))
            feat_map = patches.transpose(1, 2).reshape(bsz, dim, grid, grid)
            spatial = self.spatial_conv(feat_map)
            return self.fuse(torch.cat([cls_tok, spatial], dim=-1))

        assert self.stem is not None and self.high_layers is not None and self.spatial_neck is not None
        if self.freeze_early:
            with torch.no_grad():
                x = self.stem(image)
        else:
            x = self.stem(image)
        return self.spatial_neck(self.high_layers(x))


class ObjectPoseHead(nn.Module):
    """Object Head (MLP): YCB category embedding + 3D translation & unit-quaternion / 6D rotation."""

    def __init__(
        self,
        in_dim: int,
        num_obj_classes: int = NUM_YCB_CLASSES,
        obj_emb_dim: int = 64,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        obj_trans_mode: str = "direct",
        obj_rot_mode: str = "quat",
        default_depth_m: float = 0.65,
    ) -> None:
        super().__init__()
        if obj_trans_mode not in {"direct", "hand_residual"}:
            raise ValueError(f"Invalid obj_trans_mode: '{obj_trans_mode}'")
        if obj_rot_mode not in {"quat", "rot6d"}:
            raise ValueError(f"Invalid obj_rot_mode: '{obj_rot_mode}'")

        self.num_obj_classes = int(num_obj_classes)
        self.obj_trans_mode = obj_trans_mode
        self.obj_rot_mode = obj_rot_mode
        self.default_depth_m = float(default_depth_m)

        self.obj_category_emb = nn.Embedding(self.num_obj_classes, int(obj_emb_dim))
        rot_dim = 6 if obj_rot_mode == "rot6d" else 4
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + int(obj_emb_dim), hidden_dim),
            nn.GELU(),
            _ResidualMLPBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3 + rot_dim),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            if obj_rot_mode == "quat":
                self.mlp[-1].bias[3] = 1.0  # identity quaternion (1, 0, 0, 0)
            else:
                self.mlp[-1].bias[3] = 1.0  # identity 6D rotation [1,0,0, 0,1,0]
                self.mlp[-1].bias[7] = 1.0

    def forward(
        self,
        features: torch.Tensor,
        obj_class_idx: torch.Tensor,
        mano_trans: torch.Tensor,
        sign_x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls = obj_class_idx.to(device=features.device, dtype=torch.long).view(-1).clamp(0, self.num_obj_classes - 1)
        out = self.mlp(torch.cat([features, self.obj_category_emb(cls)], dim=-1))
        raw_t, raw_r = out[:, :3], out[:, 3:]

        if self.obj_trans_mode == "hand_residual":
            delta_t = torch.stack([raw_t[:, 0] * sign_x, raw_t[:, 1], raw_t[:, 2]], dim=-1)
            obj_trans = mano_trans.detach() + delta_t
        else:
            obj_trans = torch.stack([raw_t[:, 0] * sign_x, raw_t[:, 1], raw_t[:, 2] + self.default_depth_m], dim=-1)

        if self.obj_rot_mode == "rot6d":
            obj_rotmat = rot6d_to_rotmat_torch(raw_r.float())
            obj_quat = rotmat_to_quat_torch(obj_rotmat, canonical_positive_w=True)
        else:
            obj_quat = F.normalize(raw_r.float(), dim=-1, eps=1e-8)
            obj_rotmat = quat_to_rotmat_torch(obj_quat)
        return obj_trans, obj_quat, obj_rotmat


class HOINet(nn.Module):
    """Joint Hand-Object Interaction Pose Estimation Model (Part 3)."""

    LATENT_DIM: int = LATENT_DIM

    def __init__(
        self,
        backbone: Optional[nn.Module] = None,
        backbone_dim: int = VIT_H_EMBED_DIM,
        latent_dim: int = LATENT_DIM,
        proj_hidden_dim: int = 1024,
        head_hidden_dim: int = 512,
        num_obj_classes: int = NUM_YCB_CLASSES,
        obj_emb_dim: int = 64,
        use_hand_side_emb: bool = False,
        hand_side_emb_dim: int = 16,
        dropout: float = 0.1,
        use_crop_meta: bool = False,
        use_cliff_trans: bool = False,
        obj_trans_mode: str = "direct",
        obj_rot_mode: str = "quat",
        obj_use_hand_pose: bool = False,
        use_obj_rgb_branch: bool = False,
        obj_rgb_backbone: str = "resnet18",
        obj_rgb_dim: int = 256,
        obj_rgb_pretrained: bool = True,
        obj_rgb_freeze_early: bool = True,
        canonical_right_hand_unflip: bool = False,
        default_depth_m: float = 0.65,
        mano_layer: Optional[DifferentiableDexYCBMano] = None,
        joints_source: str = "rel_head",
    ) -> None:
        super().__init__()
        if int(latent_dim) != LATENT_DIM:
            raise ValueError(f"Shared contract locks `latent_dim` to {LATENT_DIM}, got {latent_dim}.")
        if joints_source not in {"mano", "rel_head", "blend"}:
            raise ValueError(f"Invalid joints_source: '{joints_source}'")

        self.use_crop_meta = bool(use_crop_meta)
        self.use_hand_side_emb = bool(use_hand_side_emb)
        self.obj_trans_mode = obj_trans_mode
        self.obj_use_hand_pose = bool(obj_use_hand_pose)
        self.use_obj_rgb_branch = bool(use_obj_rgb_branch)
        self.obj_rgb_dim = int(obj_rgb_dim) if self.use_obj_rgb_branch else 0
        self.canonical_right_hand_unflip = bool(canonical_right_hand_unflip)
        self.mano_layer = mano_layer
        self.joints_source = joints_source
        self._hand_frozen = False

        self.encoder = SharedFeatureEncoder(
            backbone=backbone,
            backbone_dim=backbone_dim,
            proj_hidden_dim=proj_hidden_dim,
            latent_dim=LATENT_DIM,
            use_crop_meta=use_crop_meta,
            dropout=dropout,
        )
        self.obj_rgb_encoder = (
            ObjectRGBEncoder(
                out_dim=self.obj_rgb_dim,
                dropout=dropout,
                pretrained=obj_rgb_pretrained,
                freeze_early=obj_rgb_freeze_early,
                backbone_name=obj_rgb_backbone,
            )
            if self.use_obj_rgb_branch
            else None
        )
        side_dim = int(hand_side_emb_dim) if self.use_hand_side_emb else 0
        self.hand_side_emb = nn.Embedding(2, side_dim) if self.use_hand_side_emb else None

        crop_in = CROP_META_DIM if self.use_crop_meta else 0
        hand_ctx = (3 + 21 * 3) if obj_trans_mode == "hand_residual" else 0
        hand_pose_ctx = 48 if self.obj_use_hand_pose else 0

        self.hand_pose_head = HandPoseHead(
            in_dim=LATENT_DIM + side_dim + crop_in,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
            use_cliff_trans=use_cliff_trans,
            default_depth_m=default_depth_m,
        )
        self.hand_joints_head = HandJointsHead(
            in_dim=LATENT_DIM + side_dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        self.object_pose_head = ObjectPoseHead(
            in_dim=LATENT_DIM + side_dim + crop_in + hand_ctx + hand_pose_ctx + self.obj_rgb_dim,
            num_obj_classes=num_obj_classes,
            obj_emb_dim=obj_emb_dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
            obj_trans_mode=obj_trans_mode,
            obj_rot_mode=obj_rot_mode,
            default_depth_m=default_depth_m,
        )

    @property
    def backbone(self) -> Optional[nn.Module]:
        return self.encoder.backbone

    def freeze_hand_modules(self) -> None:
        """Freeze shared ViT projection and hand heads for Stage-2 object/contact refinement."""
        self._hand_frozen = True
        for mod in (self.encoder, self.hand_pose_head, self.hand_joints_head, self.hand_side_emb):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = False
                mod.eval()

    def train(self, mode: bool = True) -> "HOINet":
        super().train(mode)
        self.encoder.train(mode)
        if self._hand_frozen:
            for mod in (self.encoder, self.hand_pose_head, self.hand_joints_head, self.hand_side_emb):
                if mod is not None:
                    mod.eval()
        if self.obj_rgb_encoder is not None:
            self.obj_rgb_encoder.train(mode)
        if self.mano_layer is not None:
            self.mano_layer.eval()
        return self

    def extract_shared_features(
        self,
        image: Optional[torch.Tensor] = None,
        crop_meta: Optional[torch.Tensor] = None,
        cached_vit_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Locked contract method returning `shared_feat (B, 512)` for HOI heads and `ContactNet`."""
        return self.encoder(image=image, crop_meta=crop_meta, cached_vit_feat=cached_vit_feat)

    def forward(
        self,
        image: Optional[torch.Tensor],
        crop_meta: Optional[torch.Tensor],
        obj_class_idx: torch.Tensor,
        is_left_hand: Optional[torch.Tensor] = None,
        mano_betas: Optional[torch.Tensor] = None,
        cached_vit_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict joint 3D hand + 6D active object pose in DexYCB camera space (meters)."""
        shared_feat = self.extract_shared_features(image=image, crop_meta=crop_meta, cached_vit_feat=cached_vit_feat)
        bsz, dev, dtype = shared_feat.shape[0], shared_feat.device, shared_feat.dtype

        crop_t = None if crop_meta is None else crop_meta.to(device=dev, dtype=dtype)
        crop_feat = shared_feat.new_zeros((bsz, CROP_META_DIM)) if crop_t is None else crop_t

        has_left = is_left_hand is not None
        side_idx = torch.zeros(bsz, dtype=torch.long, device=dev) if not has_left else is_left_hand.to(device=dev, dtype=torch.long).view(-1).clamp(0, 1)
        sign_x = (1.0 - 2.0 * side_idx.to(dtype=dtype)) if (self.canonical_right_hand_unflip and has_left) else torch.ones(bsz, device=dev, dtype=dtype)

        base_feat = torch.cat([shared_feat, self.hand_side_emb(side_idx)], dim=-1) if self.hand_side_emb is not None else shared_feat

        # 1) Hand Head 1 (MANO pose + global 3D translation)
        h1_in = torch.cat([base_feat, crop_feat], dim=-1) if self.use_crop_meta else base_feat
        mano_pose, mano_trans, canon_trans = self.hand_pose_head(h1_in, crop_t, sign_x)

        # 2) Hand Head 2 (21 wrist-relative 3D hand joints)
        hand_joints_3d_rel, joints_canon = self.hand_joints_head(base_feat, sign_x)

        # 3) Object Head (3D translation + rotation)
        obj_parts = [base_feat]
        if self.use_crop_meta:
            obj_parts.append(crop_feat)
        if self.obj_trans_mode == "hand_residual":
            obj_parts.extend([canon_trans.detach(), joints_canon.reshape(bsz, 63).detach()])
        if self.obj_use_hand_pose:
            obj_parts.append(mano_pose.detach())
        if self.obj_rgb_encoder is not None:
            if image is not None and image.ndim == 4 and image.numel() > 0:
                obj_rgb_feat = self.obj_rgb_encoder(image.to(device=dev, dtype=dtype))
            else:
                obj_rgb_feat = shared_feat.new_zeros((bsz, self.obj_rgb_dim))
            obj_parts.append(obj_rgb_feat)
        obj_trans, obj_quat, obj_rotmat = self.object_pose_head(torch.cat(obj_parts, dim=-1), obj_class_idx, mano_trans, sign_x)

        outputs: Dict[str, torch.Tensor] = {
            "mano_pose": mano_pose,
            "mano_trans": mano_trans,
            "hand_joints_3d_rel": hand_joints_3d_rel,
            "obj_trans": obj_trans,
            "obj_quat": obj_quat,
            "obj_rotmat": obj_rotmat,
            "shared_feat": shared_feat,
        }

        # 4) Optional differentiable MANO mesh & absolute 21-joint reconstruction
        if self.mano_layer is not None:
            with torch.set_grad_enabled(not self._hand_frozen and torch.is_grad_enabled()):
                verts_3d, joints_mano = self.mano_layer(mano_pose, mano_trans, mano_betas=mano_betas, is_left_hand=side_idx)
            joints_rel_abs = joints_mano[:, 0:1, :] + hand_joints_3d_rel.float()
            joints_3d = joints_mano if self.joints_source == "mano" else (joints_rel_abs if self.joints_source == "rel_head" else 0.5 * (joints_mano + joints_rel_abs))
            outputs.update({"hand_verts_3d": verts_3d, "hand_joints_3d_mano": joints_mano, "hand_joints_3d": joints_3d})

        return outputs


def build_hoi_model(
    cfg: Dict[str, Any],
    device: torch.device | str = "cpu",
    backbone: Optional[nn.Module] = None,
    use_mock_backbone: bool = False,
    use_mock_mano: bool = False,
    attach_mano: bool = True,
) -> HOINet:
    """Factory building `HOINet` (+ optional `DifferentiableDexYCBMano` & backbone) from YAML config."""
    mcfg = cfg.get("model", {})
    paths = cfg.get("resolved_paths", {})
    btype = str(mcfg.get("backbone_type", "hamer")).lower()
    bdim = int(mcfg.get("backbone_dim", VIT_H_EMBED_DIM))

    resolved_backbone = backbone
    if resolved_backbone is None:
        if use_mock_backbone or btype == "mock":
            resolved_backbone = MockViTBackbone(out_channels=bdim)
        elif btype == "cached_only":
            resolved_backbone = None
        elif btype == "hamer":
            from models.hamer_wrapper import HaMeRWrapper

            resolved_backbone = HaMeRWrapper(
                ckpt_dir=paths["hamer_ckpt_dir"],
                mano_dir=paths["mano_dir"],
                device=device,
                freeze_backbone=True,
            )
        else:
            raise ValueError(f"Unknown model.backbone_type '{btype}'.")

    mano_layer = DifferentiableDexYCBMano(mano_dir=paths.get("mano_dir"), use_mock=use_mock_mano) if attach_mano else None
    unflip = bool(mcfg.get("canonical_right_hand_unflip", cfg.get("dataset", {}).get("canonical_right_hand", False)))

    return HOINet(
        backbone=resolved_backbone,
        backbone_dim=bdim,
        latent_dim=LATENT_DIM,
        proj_hidden_dim=int(mcfg.get("proj_hidden_dim", 1024)),
        head_hidden_dim=int(mcfg.get("head_hidden_dim", 512)),
        num_obj_classes=int(mcfg.get("num_obj_classes", NUM_YCB_CLASSES)),
        obj_emb_dim=int(mcfg.get("obj_emb_dim", 64)),
        use_hand_side_emb=bool(mcfg.get("use_hand_side_emb", False)),
        hand_side_emb_dim=int(mcfg.get("hand_side_emb_dim", 16)),
        dropout=float(mcfg.get("dropout", 0.1)),
        use_crop_meta=bool(mcfg.get("use_crop_meta", False)),
        use_cliff_trans=bool(mcfg.get("use_cliff_trans", False)),
        obj_trans_mode=str(mcfg.get("obj_trans_mode", "direct")),
        obj_rot_mode=str(mcfg.get("obj_rot_mode", "quat")),
        obj_use_hand_pose=bool(mcfg.get("obj_use_hand_pose", False)),
        use_obj_rgb_branch=bool(mcfg.get("use_obj_rgb_branch", False)),
        obj_rgb_backbone=str(mcfg.get("obj_rgb_backbone", "resnet18")),
        obj_rgb_dim=int(mcfg.get("obj_rgb_dim", 256)),
        obj_rgb_pretrained=bool(mcfg.get("obj_rgb_pretrained", True)) and not use_mock_backbone,
        obj_rgb_freeze_early=bool(mcfg.get("obj_rgb_freeze_early", True)),
        canonical_right_hand_unflip=unflip,
        default_depth_m=float(mcfg.get("default_depth_m", 0.65)),
        mano_layer=mano_layer,
        joints_source=str(mcfg.get("joints_source", "rel_head")),
    ).to(device)
