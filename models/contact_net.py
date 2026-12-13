"""Part 4 — Contact Pose Estimation (`ContactNet`) + class-imbalance-aware contact losses.

Architecture (ACTION_PLAN §5.1, Contract 4):

    image, crop_meta ──► HOINet (FROZEN: eval() + requires_grad=False)
                              │
                              ├─ shared_feat (B, 512)  ─────────────────────────┐
                              │                                                 │
                              └─ [opt.] predicted pose: obj_trans − mano_trans, │
                                        obj_quat, mano_pose ─► Linear+LN+GELU ──┤
    obj_class_idx ─► [opt.] nn.Embedding(21, emb_dim) ──────────────────────────┤
                                                                                ▼
                                        MLP head: [Linear → LayerNorm → GELU → Dropout] × L
                                                  → Linear(·, 778) → contact_logits (B, 778)

Losses (`ContactLoss`, ablation on class imbalance — ~10.55% positive vertices, ~1 : 8.5):
    1. `bce`          — vanilla `BCEWithLogitsLoss`.
    2. `weighted_bce` — BCE with `pos_weight` (scalar ≈ 8.48 = (1 − 0.1055) / 0.1055, or a
                        per-vertex (778,) weight vector estimated from Train contact frequencies,
                        in the spirit of the vertex-level class balancing of Ref. [8]).
    3. `focal_dice`   — sigmoid Focal Loss (Lin et al., 2017) + soft Dice Loss (Milletari et al.,
                        2016): the focal term down-weights easy negatives while the Dice term is
                        a differentiable surrogate of F1 / IoU over the sparse contact region.

The HOI backbone is never optimized: only the head (+ optional embedding / pose projection)
is trainable, and only those weights are saved in `contact_*.pth` checkpoints
(`trainable_state_dict()`), which keeps checkpoints at a few MB instead of ~2.5 GB (ViT-H).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_MANO_VERTICES = 778
NUM_OBJ_CLASSES = 21  # 0-based `obj_class_idx` in [0, 20] (DexYCB YCB ids 1..21)
DEFAULT_LATENT_DIM = 512  # Locked `HOINet.LATENT_DIM` contract
DEFAULT_CONTACT_PRIOR = 0.1055  # Mean contact-vertex ratio measured in Phase 1 (37,781 frames)
DEFAULT_MANO_POSE_DIM = 48

VALID_LOSS_TYPES = ("bce", "weighted_bce", "focal_dice")


# ==============================================================================
# ContactNet
# ==============================================================================

def freeze_module(module: nn.Module) -> nn.Module:
    """Put `module` in eval mode and disable gradients on all its parameters."""
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


class ContactNet(nn.Module):
    """Frozen `HOINet` + lightweight MLP head predicting per-vertex contact logits (B, 778)."""

    def __init__(
        self,
        hoi_net: nn.Module | None,
        latent_dim: int = DEFAULT_LATENT_DIM,
        num_vertices: int = NUM_MANO_VERTICES,
        hidden_dims: Sequence[int] = (512, 512),
        dropout: float = 0.1,
        use_obj_embedding: bool = False,
        obj_emb_dim: int = 32,
        num_obj_classes: int = NUM_OBJ_CLASSES,
        use_rel_pose: bool = False,
        mano_pose_dim: int = DEFAULT_MANO_POSE_DIM,
        rel_pose_proj_dim: int = 64,
        rel_trans_scale: float = 10.0,
        prior_prob: float | None = DEFAULT_CONTACT_PRIOR,
    ) -> None:
        super().__init__()
        self.latent_dim = int(getattr(hoi_net, "LATENT_DIM", latent_dim)) if hoi_net is not None else int(latent_dim)
        self.num_vertices = int(num_vertices)
        self.use_obj_embedding = bool(use_obj_embedding)
        self.use_rel_pose = bool(use_rel_pose)
        self.mano_pose_dim = int(mano_pose_dim)
        self.rel_trans_scale = float(rel_trans_scale)

        # `hoi_net` may be None when training purely from cached features (see contact_trainer.py)
        self.hoi_net = freeze_module(hoi_net) if hoi_net is not None else None

        in_dim = self.latent_dim
        if self.use_obj_embedding:
            self.obj_embedding = nn.Embedding(int(num_obj_classes), int(obj_emb_dim))
            in_dim += int(obj_emb_dim)
        if self.use_rel_pose:
            # [obj_trans − mano_trans (3), obj_quat (4), mano_pose (P)]
            self.rel_pose_proj = nn.Sequential(
                nn.Linear(self.geo_feat_dim, int(rel_pose_proj_dim)),
                nn.LayerNorm(int(rel_pose_proj_dim)),
                nn.GELU(),
            )
            in_dim += int(rel_pose_proj_dim)

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, int(h)), nn.LayerNorm(int(h)), nn.GELU(), nn.Dropout(float(dropout))]
            prev = int(h)
        self.head = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, self.num_vertices)

        # Focal-loss style prior initialization: start predicting p ≈ contact prior on every vertex,
        # avoiding a huge initial loss dominated by the 89.5% negative vertices.
        if prior_prob is not None and 0.0 < float(prior_prob) < 1.0:
            nn.init.constant_(self.classifier.bias, math.log(float(prior_prob) / (1.0 - float(prior_prob))))

    # ------------------------------------------------------------------
    # Freezing guarantees
    # ------------------------------------------------------------------
    @property
    def geo_feat_dim(self) -> int:
        return 3 + 4 + self.mano_pose_dim

    def train(self, mode: bool = True) -> "ContactNet":
        """Standard `train()` but the frozen HOI backbone ALWAYS stays in eval mode (BN / Dropout)."""
        super().train(mode)
        if self.hoi_net is not None:
            self.hoi_net.eval()
            for p in self.hoi_net.parameters():
                if p.requires_grad:
                    p.requires_grad_(False)
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("hoi_net.")]

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Weights of the contact head only (keys match `self.state_dict()`, minus `hoi_net.*`)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("hoi_net.")}

    def load_trainable_state_dict(self, state_dict: Mapping[str, torch.Tensor], strict: bool = True) -> None:
        sd = {k: v for k, v in state_dict.items() if not k.startswith("hoi_net.")}
        expected = set(self.trainable_state_dict().keys())
        missing = sorted(expected - set(sd.keys()))
        unexpected = sorted(set(sd.keys()) - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(f"ContactNet head state mismatch | missing={missing} | unexpected={unexpected}")
        self.load_state_dict(sd, strict=False)

    # ------------------------------------------------------------------
    # Feature extraction (frozen HOI) + head
    # ------------------------------------------------------------------
    def build_geo_feat(self, hoi_out: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Relative-pose features from the HOI predictions: [obj_t − hand_t, obj_quat, mano_pose]."""
        rel_t = (hoi_out["obj_trans"] - hoi_out["mano_trans"]).float() * self.rel_trans_scale
        quat = F.normalize(hoi_out["obj_quat"].float(), dim=-1)
        pose = hoi_out["mano_pose"].float().flatten(1)
        if pose.shape[1] != self.mano_pose_dim:
            raise ValueError(
                f"HOINet `mano_pose` has {pose.shape[1]} dims but ContactNet expects mano_pose_dim="
                f"{self.mano_pose_dim}; set `contact.mano_pose_dim` in configs/contact_net.yaml."
            )
        return torch.cat([rel_t, quat, pose], dim=-1)

    @torch.no_grad()
    def extract_features(
        self,
        image: torch.Tensor,
        crop_meta: torch.Tensor,
        obj_class_idx: torch.Tensor | None = None,
        need_geo: bool | None = None,
        is_left_hand: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Run the frozen HOINet; returns `shared_feat (B, 512)` and optionally `geo_feat (B, 7+P)`.

        `is_left_hand` is forwarded to `HOINet.forward` when given (needed if the HOINet uses a
        hand-side embedding). Training and `eval.py` both pass it whenever the batch carries it.
        """
        if self.hoi_net is None:
            raise RuntimeError("ContactNet was built without `hoi_net`: use `forward_from_features(...)`.")
        need_geo = self.use_rel_pose if need_geo is None else bool(need_geo)
        self.hoi_net.eval()
        if need_geo:
            if obj_class_idx is None:
                raise ValueError("`obj_class_idx` is required to run the full HOINet forward (rel-pose).")
            kw = {"is_left_hand": is_left_hand} if is_left_hand is not None else {}
            out = self.hoi_net(image, crop_meta, obj_class_idx, **kw)
            feats = {"shared_feat": out["shared_feat"].float(), "geo_feat": self.build_geo_feat(out)}
        elif hasattr(self.hoi_net, "extract_shared_features"):
            feats = {"shared_feat": self.hoi_net.extract_shared_features(image, crop_meta).float()}
        else:
            out = self.hoi_net(image, crop_meta, obj_class_idx)
            feats = {"shared_feat": out["shared_feat"].float()}
        if feats["shared_feat"].shape[-1] != self.latent_dim:
            raise ValueError(f"shared_feat dim {feats['shared_feat'].shape[-1]} != LATENT_DIM {self.latent_dim}")
        return {k: v.detach() for k, v in feats.items()}

    def forward_from_features(
        self,
        shared_feat: torch.Tensor,
        obj_class_idx: torch.Tensor | None = None,
        geo_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contact head on (pre-computed or cached) frozen features -> `contact_logits (B, 778)`."""
        parts = [shared_feat]
        if self.use_obj_embedding:
            if obj_class_idx is None:
                raise ValueError("use_obj_embedding=True requires `obj_class_idx`.")
            parts.append(self.obj_embedding(obj_class_idx.long()))
        if self.use_rel_pose:
            if geo_feat is None:
                raise ValueError("use_rel_pose=True requires `geo_feat` (predicted relative pose).")
            parts.append(self.rel_pose_proj(geo_feat))
        x = torch.cat([p.to(shared_feat.dtype) for p in parts], dim=-1) if len(parts) > 1 else shared_feat
        return self.classifier(self.head(x))

    def forward(
        self,
        image: torch.Tensor,
        crop_meta: torch.Tensor,
        obj_class_idx: torch.Tensor | None = None,
        is_left_hand: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        feats = self.extract_features(image, crop_meta, obj_class_idx, is_left_hand=is_left_hand)
        logits = self.forward_from_features(feats["shared_feat"], obj_class_idx, feats.get("geo_feat"))
        return {"contact_logits": logits, "shared_feat": feats["shared_feat"]}

    @torch.no_grad()
    def predict_probs(
        self,
        image: torch.Tensor,
        crop_meta: torch.Tensor,
        obj_class_idx: torch.Tensor | None = None,
        is_left_hand: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-vertex contact probabilities `sigmoid(contact_logits)` (B, 778)."""
        out = self.forward(image, crop_meta, obj_class_idx, is_left_hand=is_left_hand)
        return torch.sigmoid(out["contact_logits"].float())


# ==============================================================================
# Class-imbalance-aware contact losses (Ref. [8])
# ==============================================================================

def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float | None = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Element-wise sigmoid focal loss FL(p_t) = −α_t (1 − p_t)^γ log(p_t) (Lin et al., 2017)."""
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    loss = ce * (1.0 - p_t).pow(gamma)
    if alpha is not None and alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Per-sample soft Dice loss 1 − (2 Σ p·g + s) / (Σ p + Σ g + s), averaged over the batch."""
    p = torch.sigmoid(logits).flatten(1)
    g = targets.flatten(1)
    inter = (p * g).sum(dim=1)
    denom = p.sum(dim=1) + g.sum(dim=1)
    return (1.0 - (2.0 * inter + smooth) / (denom + smooth)).mean()


def scalar_pos_weight_from_ratio(pos_ratio: float = DEFAULT_CONTACT_PRIOR) -> float:
    """pos_weight = #neg / #pos = (1 − r) / r  (r = 0.1055 -> 8.48)."""
    r = float(pos_ratio)
    if not 0.0 < r < 1.0:
        raise ValueError(f"pos_ratio must be in (0, 1), got {r}")
    return (1.0 - r) / r


def compute_pos_weight_from_masks(
    masks: torch.Tensor,
    mode: str = "scalar",
    min_weight: float = 1.0,
    max_weight: float = 50.0,
    eps: float = 1.0,
) -> torch.Tensor:
    """Estimate BCE `pos_weight` from Train contact masks (N, 778).

    mode='scalar'     -> 0-dim tensor #neg / #pos over all vertices.
    mode='per_vertex' -> (778,) tensor #neg_v / #pos_v (vertex-level class balancing, clipped to
                         [min_weight, max_weight] so never-touched vertices do not explode).
    """
    m = masks.float()
    if mode == "scalar":
        pos = m.sum()
        neg = m.numel() - pos
        return (neg / pos.clamp_min(eps)).clamp(min_weight, max_weight)
    if mode == "per_vertex":
        pos = m.sum(dim=0)
        neg = m.shape[0] - pos
        return (neg / pos.clamp_min(eps)).clamp(min_weight, max_weight)
    raise ValueError(f"Unknown pos_weight mode '{mode}' (choose 'scalar' or 'per_vertex').")


class ContactLoss(nn.Module):
    """Unified contact loss for the class-imbalance ablation (`bce` / `weighted_bce` / `focal_dice`).

    Always computed in fp32 (safe under fp16 autocast). Returns `(loss, components_dict)`.
    """

    def __init__(
        self,
        loss_type: str = "bce",
        pos_weight: float | torch.Tensor | None = None,
        focal_alpha: float | None = 0.25,
        focal_gamma: float = 2.0,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        dice_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if loss_type not in VALID_LOSS_TYPES:
            raise ValueError(f"loss_type must be one of {VALID_LOSS_TYPES}, got '{loss_type}'")
        self.loss_type = loss_type
        self.focal_alpha = focal_alpha
        self.focal_gamma = float(focal_gamma)
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.dice_smooth = float(dice_smooth)

        if loss_type == "weighted_bce":
            if pos_weight is None:
                pos_weight = scalar_pos_weight_from_ratio(DEFAULT_CONTACT_PRIOR)
            pw = torch.as_tensor(pos_weight, dtype=torch.float32)
        else:
            pw = torch.tensor([], dtype=torch.float32)
        self.register_buffer("pos_weight", pw, persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = logits.float()
        targets = targets.float()
        if self.loss_type == "bce":
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            return loss, {"bce": float(loss.detach())}
        if self.loss_type == "weighted_bce":
            loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight.to(logits.device))
            return loss, {"weighted_bce": float(loss.detach())}
        focal = sigmoid_focal_loss(logits, targets, alpha=self.focal_alpha, gamma=self.focal_gamma).mean()
        dice = soft_dice_loss(logits, targets, smooth=self.dice_smooth)
        loss = self.focal_weight * focal + self.dice_weight * dice
        return loss, {"focal": float(focal.detach()), "dice": float(dice.detach())}


def build_contact_loss(contact_cfg: Mapping[str, Any], pos_weight: float | torch.Tensor | None = None) -> ContactLoss:
    """Build `ContactLoss` from the `contact:` section of configs/contact_net.yaml."""
    loss_cfg = dict(contact_cfg.get("loss", {}))
    loss_type = str(contact_cfg.get("loss_type", "bce"))
    if pos_weight is None and loss_type == "weighted_bce":
        pw_cfg = loss_cfg.get("pos_weight", "auto")
        if isinstance(pw_cfg, (int, float)):
            pos_weight = float(pw_cfg)
        else:
            pos_weight = scalar_pos_weight_from_ratio(float(contact_cfg.get("contact_prior", DEFAULT_CONTACT_PRIOR)))
    alpha = loss_cfg.get("focal_alpha", 0.25)
    return ContactLoss(
        loss_type=loss_type,
        pos_weight=pos_weight,
        focal_alpha=None if alpha is None else float(alpha),
        focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        focal_weight=float(loss_cfg.get("focal_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        dice_smooth=float(loss_cfg.get("dice_smooth", 1.0)),
    )


# ==============================================================================
# Builders (HOINet loading is lazy so this module imports without Track 3 merged)
# ==============================================================================

def _extract_state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in payload and isinstance(payload[k], Mapping):
                return payload[k]
        return payload
    raise RuntimeError(f"Unsupported checkpoint payload type: {type(payload)}")


def hoi_cfg_from_checkpoint(cfg: Mapping[str, Any], ckpt: Any) -> Dict[str, Any]:
    """Return a copy of `cfg` whose `model:` section matches the architecture stored in the HOI checkpoint.

    Track 3 saves `ckpt["model_cfg"]` (from `configs/hoi_*.yaml`) in every `.pth`; without it,
    `build_hoi_model` would use the baseline defaults and `load_state_dict` would fail with size
    mismatches on e.g. `hoi_best.pth` (`use_crop_meta`, `hand_residual`, `rot6d`). A checkpoint
    trained on cached ViT features (`backbone_type: cached_only`) is rebuilt with the real HaMeR
    backbone, since ContactNet consumes images.
    """
    hoi_cfg = dict(cfg)
    model_cfg = dict(cfg.get("model", {}) or {})
    if isinstance(ckpt, Mapping) and isinstance(ckpt.get("model_cfg"), Mapping):
        model_cfg.update(ckpt["model_cfg"])
    if str(model_cfg.get("backbone_type", "")).lower() == "cached_only":
        model_cfg["backbone_type"] = "hamer"
    hoi_cfg["model"] = model_cfg
    return hoi_cfg


def load_frozen_hoi_net(
    cfg: Mapping[str, Any],
    checkpoint_path: str | Path | None,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate Track 3's `HOINet` (lazy import), load `hoi_mvp.pth` / `hoi_best.pth`, and freeze it."""
    try:
        from models import hoi_net as hoi_mod
    except ImportError as exc:
        raise ImportError(
            "models/hoi_net.py (Track 3 — Alessio) is not available on this branch yet. "
            "Merge Part 3 before training/evaluating ContactNet on real HOI features."
        ) from exc

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False) if checkpoint_path else None
    hoi_cfg = hoi_cfg_from_checkpoint(cfg, ckpt)

    if hasattr(hoi_mod, "build_hoi_model"):
        try:  # ContactNet never needs the HOI mesh decoder -> skip the MANO layer when supported
            model = hoi_mod.build_hoi_model(hoi_cfg, device=device, attach_mano=False)
        except TypeError:
            model = hoi_mod.build_hoi_model(hoi_cfg, device=device)
    else:
        model = getattr(hoi_mod, "HOINet")(hoi_cfg)

    if ckpt is not None:
        res = model.load_state_dict(_extract_state_dict(ckpt), strict=False)
        n_missing, n_unexp = len(res.missing_keys), len(res.unexpected_keys)
        if n_unexp:
            warnings.warn(f"[ContactNet] HOINet checkpoint {checkpoint_path}: {n_unexp} unexpected keys ignored.")
        if n_missing:
            warnings.warn(
                f"[ContactNet] HOINet checkpoint {checkpoint_path}: {n_missing} keys not in the checkpoint "
                "(expected for the frozen ViT-H, which is loaded from the HaMeR weights)."
            )
    else:
        warnings.warn("[ContactNet] No HOINet checkpoint given: contact head will sit on an UNTRAINED HOINet.")
    return freeze_module(model.to(device))


def contact_net_kwargs_from_cfg(contact_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    head = dict(contact_cfg.get("head", {}))
    return {
        "latent_dim": int(contact_cfg.get("latent_dim", DEFAULT_LATENT_DIM)),
        "hidden_dims": tuple(int(h) for h in head.get("hidden_dims", (512, 512))),
        "dropout": float(head.get("dropout", 0.1)),
        "use_obj_embedding": bool(contact_cfg.get("use_obj_embedding", False)),
        "obj_emb_dim": int(contact_cfg.get("obj_emb_dim", 32)),
        "use_rel_pose": bool(contact_cfg.get("use_rel_pose", False)),
        "mano_pose_dim": int(contact_cfg.get("mano_pose_dim", DEFAULT_MANO_POSE_DIM)),
        "rel_pose_proj_dim": int(contact_cfg.get("rel_pose_proj_dim", 64)),
        "prior_prob": contact_cfg.get("contact_prior", DEFAULT_CONTACT_PRIOR) if head.get("prior_init", True) else None,
    }


def build_contact_model(
    cfg: Mapping[str, Any],
    device: torch.device | str = "cpu",
    hoi_net: nn.Module | None = None,
    load_hoi: bool = True,
) -> ContactNet:
    """Build `ContactNet` from config (used by `eval.py --task contact` and `contact_trainer.py`).

    The frozen HOINet is loaded from `cfg['contact']['hoi_checkpoint']` unless `hoi_net` is given;
    the contact head weights are then restored by the caller (`load_state_dict(strict=False)`).
    """
    contact_cfg = dict(cfg.get("contact", {}))
    if hoi_net is None and load_hoi:
        hoi_net = load_frozen_hoi_net(cfg, contact_cfg.get("hoi_checkpoint"), device=device)
    model = ContactNet(hoi_net, **contact_net_kwargs_from_cfg(contact_cfg))
    return model.to(device)


# ==============================================================================
# Rebuild a trained ContactNet from its own checkpoint (used by eval.py --task contact)
# ==============================================================================

# `contact:` keys that change the head's architecture: they must come from the checkpoint,
# not from the YAML, or a variant trained with e.g. `--use-rel-pose` cannot be reloaded.
ARCH_CONTACT_KEYS = (
    "latent_dim", "use_obj_embedding", "obj_emb_dim", "use_rel_pose",
    "mano_pose_dim", "rel_pose_proj_dim", "head", "contact_prior",
)


def contact_cfg_from_checkpoint(cfg: Mapping[str, Any], ckpt: Any) -> Dict[str, Any]:
    """Copy of `cfg` whose `contact:` architecture keys (and `hoi_checkpoint`) match `ckpt["meta"]`.

    The HOINet path stored at training time wins when that file exists; otherwise the configured
    one is kept and a warning is emitted, since the head would then sit on different features.
    """
    out = dict(cfg)
    contact_cfg = dict(cfg.get("contact", {}) or {})
    meta = ckpt.get("meta", {}) if isinstance(ckpt, Mapping) else {}
    saved = meta.get("contact_cfg", {}) if isinstance(meta, Mapping) else {}
    if isinstance(saved, Mapping):
        for k in ARCH_CONTACT_KEYS:
            if k in saved:
                contact_cfg[k] = saved[k]

    trained_hoi = meta.get("hoi_checkpoint") if isinstance(meta, Mapping) else None
    configured_hoi = contact_cfg.get("hoi_checkpoint")
    if trained_hoi and str(trained_hoi) not in ("None", ""):
        if Path(str(trained_hoi)).exists():
            if configured_hoi and str(configured_hoi) != str(trained_hoi):
                warnings.warn(
                    f"[ContactNet] Using the HOINet the head was trained on ({trained_hoi}) instead of "
                    f"the configured one ({configured_hoi})."
                )
            contact_cfg["hoi_checkpoint"] = str(trained_hoi)
            saved_mtime = meta.get("hoi_checkpoint_mtime")
            if saved_mtime is not None and int(Path(str(trained_hoi)).stat().st_mtime) != int(saved_mtime):
                warnings.warn(
                    f"[ContactNet] {trained_hoi} was modified after this head was trained: "
                    "contact metrics may be computed on different HOINet features."
                )
        else:
            warnings.warn(
                f"[ContactNet] HOINet used in training ({trained_hoi}) not found; falling back to "
                f"{configured_hoi}. Make sure it is the same checkpoint."
            )
    out["contact"] = contact_cfg
    return out


def load_contact_model_from_checkpoint(
    cfg: Mapping[str, Any],
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    hoi_net: nn.Module | None = None,
) -> ContactNet:
    """Build `ContactNet` with the architecture stored in a `contact_*.pth` and load its head (strict)."""
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    model = build_contact_model(contact_cfg_from_checkpoint(cfg, ckpt), device=device, hoi_net=hoi_net)
    model.load_trainable_state_dict(_extract_state_dict(ckpt), strict=True)
    return model.to(device).eval()
