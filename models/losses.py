"""Part 3 — Multi-Task Loss Suite for Joint Hand-Object Pose Estimation (`HOIMultiTaskLoss`).

Supports both:
  1. **Baseline MVP mode** (`configs/hoi_baseline.yaml`):
     Pure MSE across MANO mesh/parameters (`L_mesh`), 21 relative joints (`L_joints`),
     3D object translation (`L_obj_trans`), object quaternion (`L_obj_rot`), and
     relative hand-object translation (`L_rel_trans`).
  2. **Improved mode** (`configs/hoi_improved.yaml`, configurable ablations):
     - Antipodal-safe quaternion loss (`min(||q - q*||^2, ||q + q*||^2)` or geodesic `1 - |<q, q*>|`)
     - Differentiable YCB surface point-cloud loss (direct proxy for `ADD` / `ADD-S`)
     - Optional 2D reprojection loss via camera `intrinsics`
     - Optional lightweight penetration regularization to keep `PD < 2.0 mm`

Always returns `(total_loss, loss_dict)` so every loss component logs cleanly to W&B.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.geometry import NUM_YCB_CLASSES, YCB_CLASSES, YCB_SYMMETRIC_IDS


def _coord_loss(pred: torch.Tensor, target: torch.Tensor, mode: str = "mse") -> torch.Tensor:
    """Coordinate regression loss in meters (`mse`, `l1`, or `smooth_l1`)."""
    if mode == "mse":
        return F.mse_loss(pred, target)
    if mode == "l1":
        return F.l1_loss(pred, target)
    if mode == "smooth_l1":
        return F.smooth_l1_loss(pred, target, beta=0.02)
    raise ValueError(f"Unsupported coord_loss_type: '{mode}'")


def compute_rotation_loss(
    pred_quat: torch.Tensor,
    gt_quat: torch.Tensor,
    pred_rotmat: Optional[torch.Tensor] = None,
    gt_rotmat: Optional[torch.Tensor] = None,
    mode: str = "antipodal_mse",
    sample_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute 3D rotation loss (`mse`, `antipodal_mse`, `geodesic`, or `rotmat`)."""
    qp = F.normalize(pred_quat.float(), dim=-1, eps=1e-8)
    qg = F.normalize(gt_quat.float(), dim=-1, eps=1e-8)

    if mode == "mse":
        per_sample = (qp - qg).pow(2).mean(dim=-1)
    elif mode == "antipodal_mse":
        d_pos = (qp - qg).pow(2).sum(dim=-1)
        d_neg = (qp + qg).pow(2).sum(dim=-1)
        per_sample = torch.minimum(d_pos, d_neg)
    elif mode == "geodesic":
        dot = (qp * qg).sum(dim=-1).abs().clamp(max=1.0 - 1e-7)
        per_sample = 1.0 - dot
    elif mode == "rotmat":
        if pred_rotmat is None or gt_rotmat is None:
            raise ValueError("`pred_rotmat` and `gt_rotmat` are required when `rot_loss_type='rotmat'`.")
        per_sample = (pred_rotmat.float() - gt_rotmat.float()).pow(2).mean(dim=(-1, -2))
    else:
        raise ValueError(f"Unsupported rot_loss_type: '{mode}'")

    if sample_mask is not None:
        m = sample_mask.to(device=per_sample.device, dtype=torch.bool).view(-1)
        if not bool(m.any()):
            return per_sample.sum() * 0.0
        return per_sample[m].mean()
    return per_sample.mean()


def load_ycb_surface_bank(
    models_dir: Path | str | None = None,
    num_points: int = 256,
    use_mock: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load canonical `(21, num_points, 3)` YCB surface points (meters) and outward unit normals."""
    n_pts = int(num_points)
    pts_bank = np.zeros((NUM_YCB_CLASSES, n_pts, 3), dtype=np.float32)
    nrm_bank = np.zeros((NUM_YCB_CLASSES, n_pts, 3), dtype=np.float32)

    def _fill_sphere(cls_idx: int, radius: float, rng_seed: int) -> None:
        rng = np.random.default_rng(rng_seed)
        dirs = rng.normal(size=(n_pts, 3)).astype(np.float32)
        dirs /= np.clip(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-6, None)
        pts_bank[cls_idx] = dirs * radius
        nrm_bank[cls_idx] = dirs

    if use_mock or models_dir is None or not Path(models_dir).exists():
        for idx in range(NUM_YCB_CLASSES):
            _fill_sphere(idx, radius=0.04 + 0.05 * ((idx % 6) / 5.0), rng_seed=seed + idx)
        return torch.from_numpy(pts_bank), torch.from_numpy(nrm_bank)

    import trimesh
    from data.active_object import YCBModelCache

    cache = YCBModelCache(models_dir=models_dir, num_surface_points=n_pts, seed=seed)
    for ycb_id in sorted(YCB_CLASSES.keys()):
        try:
            mesh = cache.get_mesh(ycb_id)
            pts, face_idx = trimesh.sample.sample_surface(mesh, n_pts, seed=seed + ycb_id)
            pts = np.asarray(pts, dtype=np.float32)
            nrms = np.asarray(mesh.face_normals[face_idx], dtype=np.float32)
            nrms /= np.clip(np.linalg.norm(nrms, axis=-1, keepdims=True), 1e-6, None)
            # Ensure normals consistently point outward from the mesh centroid
            centroid = np.asarray(mesh.centroid, dtype=np.float32).reshape(1, 3)
            if float(((pts - centroid) * nrms).sum(axis=-1).mean()) < 0.0:
                nrms = -nrms
            pts_bank[ycb_id - 1] = pts
            nrm_bank[ycb_id - 1] = nrms
        except FileNotFoundError:
            _fill_sphere(ycb_id - 1, radius=0.05, rng_seed=seed + ycb_id)
    return torch.from_numpy(pts_bank), torch.from_numpy(nrm_bank)


def load_ycb_point_bank(
    models_dir: Path | str | None = None,
    num_points: int = 256,
    use_mock: bool = False,
    seed: int = 42,
) -> torch.Tensor:
    """Load canonical `(NUM_YCB_CLASSES=21, num_points, 3)` float32 object surface points (meters)."""
    pts_bank, _ = load_ycb_surface_bank(models_dir=models_dir, num_points=num_points, use_mock=use_mock, seed=seed)
    return pts_bank


class HOIMultiTaskLoss(nn.Module):
    """Configurable Multi-Task Loss for Part 3 `HOINet` (Baseline MVP & Improved ablations)."""

    def __init__(
        self,
        # Core weights (Baseline & Improved)
        w_mano_pose: float = 1.0,
        w_mano_trans: float = 10.0,
        w_mesh_verts: float = 10.0,
        w_mano_joints: float = 10.0,
        w_joints_rel: float = 10.0,
        w_obj_trans: float = 10.0,
        w_obj_rot: float = 1.0,
        w_rel_trans: float = 10.0,
        # Improved ablation weights (0.0 in Baseline MVP)
        w_obj_points_add: float = 0.0,
        w_obj_rot_add: float = 0.0,
        w_reproj_2d: float = 0.0,
        w_penetration: float = 0.0,
        # Formulation switches
        coord_loss_type: str = "mse",
        rot_loss_type: str = "mse",
        use_symmetric_adds: bool = False,
        mask_rot_on_symmetric: bool = False,
        penetration_margin_m: float = 0.002,
        penetration_max_weight: float = 1.0,
        penetration_hand_grad_scale: float = 0.25,
        penetration_hand_noise_m: float = 0.0,
        img_w: int = 640,
        img_h: int = 480,
        # Optional external geometry helpers
        mano_layer: Optional[nn.Module] = None,
        obj_points_bank: Optional[torch.Tensor] = None,
        obj_normals_bank: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.weights = {
            "mano_pose": float(w_mano_pose),
            "mano_trans": float(w_mano_trans),
            "mesh_verts": float(w_mesh_verts),
            "mano_joints": float(w_mano_joints),
            "joints_rel": float(w_joints_rel),
            "obj_trans": float(w_obj_trans),
            "obj_rot": float(w_obj_rot),
            "rel_trans": float(w_rel_trans),
            "obj_points_add": float(w_obj_points_add),
            "obj_rot_add": float(w_obj_rot_add),
            "reproj_2d": float(w_reproj_2d),
            "penetration": float(w_penetration),
        }
        self.coord_loss_type = coord_loss_type
        self.rot_loss_type = rot_loss_type
        self.use_symmetric_adds = bool(use_symmetric_adds)
        self.mask_rot_on_symmetric = bool(mask_rot_on_symmetric)
        self.penetration_margin_m = float(penetration_margin_m)
        self.penetration_max_weight = float(penetration_max_weight)
        self.penetration_hand_grad_scale = float(penetration_hand_grad_scale)
        self.penetration_hand_noise_m = float(penetration_hand_noise_m)
        self.img_w = float(img_w)
        self.img_h = float(img_h)
        self.mano_layer = mano_layer

        if obj_points_bank is not None:
            pts_f = obj_points_bank.float()
            self.register_buffer("obj_points_bank", pts_f)
            self.register_buffer("obj_bbox_min", pts_f.amin(dim=1))
            self.register_buffer("obj_bbox_max", pts_f.amax(dim=1))
        else:
            self.obj_points_bank = None
            self.obj_bbox_min = None
            self.obj_bbox_max = None

        if obj_normals_bank is not None:
            self.register_buffer("obj_normals_bank", F.normalize(obj_normals_bank.float(), dim=-1, eps=1e-6))
        else:
            self.obj_normals_bank = None

        sym_mask = torch.zeros(NUM_YCB_CLASSES, dtype=torch.bool)
        for ycb_id in YCB_SYMMETRIC_IDS:
            if 1 <= ycb_id <= NUM_YCB_CLASSES:
                sym_mask[ycb_id - 1] = True
        self.register_buffer("sym_class_mask", sym_mask)

    def _transform_object_points(
        self,
        obj_cls: torch.Tensor,
        rotmat: torch.Tensor,
        trans: torch.Tensor,
    ) -> torch.Tensor:
        pts_canon = self.obj_points_bank[obj_cls]  # (B, M, 3)
        return torch.bmm(pts_canon, rotmat.float().transpose(1, 2)) + trans.float().unsqueeze(1)

    def _compute_add_point_loss(
        self,
        pred_R: torch.Tensor,
        pred_t: torch.Tensor,
        gt_R: torch.Tensor,
        gt_t: torch.Tensor,
        obj_cls: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable ADD (or ADD-S for symmetric classes) loss in meters; also returns `pred_pts`."""
        pred_pts = self._transform_object_points(obj_cls, pred_R, pred_t)
        gt_pts = self._transform_object_points(obj_cls, gt_R, gt_t)

        # Standard point-to-point Euclidean distance (exact differentiable ADD in meters)
        per_sample_add = torch.sqrt((pred_pts - gt_pts).pow(2).sum(dim=-1) + 1e-8).mean(dim=-1)

        if self.use_symmetric_adds:
            is_sym = self.sym_class_mask[obj_cls]
            if is_sym.any():
                dists_mat = torch.cdist(pred_pts[is_sym], gt_pts[is_sym], p=2)
                per_sample_adds = dists_mat.min(dim=-1).values.mean(dim=-1)
                per_sample_add = per_sample_add.clone()
                per_sample_add[is_sym] = per_sample_adds

        return per_sample_add.mean(), pred_pts

    def _compute_reproj_2d_loss(
        self,
        pred_joints_3d: torch.Tensor,
        gt_joints_2d: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> torch.Tensor:
        """Normalized 2D projection Smooth-L1 loss on in-frame ground-truth joints."""
        j3 = pred_joints_3d.float()
        K = intrinsics.float()
        z = j3[..., 2:3].clamp(min=0.10)
        uvw = torch.bmm(j3, K.transpose(1, 2))
        uv_pred = uvw[..., :2] / z

        uv_gt = gt_joints_2d.float()
        in_frame = (
            torch.isfinite(uv_gt[..., 0])
            & torch.isfinite(uv_gt[..., 1])
            & (uv_gt[..., 0] >= 0.0)
            & (uv_gt[..., 0] < self.img_w)
            & (uv_gt[..., 1] >= 0.0)
            & (uv_gt[..., 1] < self.img_h)
        )
        if not in_frame.any():
            return j3.sum() * 0.0

        scale = j3.new_tensor([self.img_w, self.img_h])
        pred_norm = uv_pred[in_frame] / scale
        gt_norm = uv_gt[in_frame] / scale
        return F.smooth_l1_loss(pred_norm, gt_norm, beta=0.02)

    def _compute_penetration_loss(
        self,
        pred_hand_verts: torch.Tensor,
        pred_obj_pts: torch.Tensor,
        pred_obj_R: Optional[torch.Tensor] = None,
        pred_obj_t: Optional[torch.Tensor] = None,
        obj_cls: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """GPU penetration penalty targeting Table 2 max-PD using true YCB outward normals."""
        hv_raw = pred_hand_verts.float()
        s = self.penetration_hand_grad_scale
        hv_scaled = hv_raw if s >= 1.0 else ((1.0 - s) * hv_raw.detach() + s * hv_raw)

        # Preferred exact-normal path in canonical object coordinates (matches trimesh PD geometry)
        if (
            self.obj_points_bank is not None
            and self.obj_normals_bank is not None
            and self.obj_bbox_min is not None
            and self.obj_bbox_max is not None
            and pred_obj_R is not None
            and pred_obj_t is not None
            and obj_cls is not None
        ):
            hv_sub = hv_scaled[:, ::4, :]  # (B, 195, 3) fast vectorized fingertip & palm coverage
            hv_obj = torch.bmm(hv_sub - pred_obj_t.float().unsqueeze(1), pred_obj_R.float())

            canon_pts = self.obj_points_bank[obj_cls]  # (B, M, 3)
            canon_nrm = self.obj_normals_bank[obj_cls]  # (B, M, 3)
            dists = torch.cdist(hv_obj, canon_pts, p=2)
            nn_idx = dists.argmin(dim=-1)
            batch_idx = torch.arange(hv_obj.shape[0], device=hv_obj.device).unsqueeze(1)
            nearest_p = canon_pts[batch_idx, nn_idx]
            nearest_n = canon_nrm[batch_idx, nn_idx]

            # Positive signed depth inside watertight object surface (clamped against outlier spikes)
            signed_in = (-((hv_obj - nearest_p) * nearest_n).sum(dim=-1)).clamp(max=0.06)
            bmin = self.obj_bbox_min[obj_cls].unsqueeze(1) - 0.002
            bmax = self.obj_bbox_max[obj_cls].unsqueeze(1) + 0.002
            in_bbox = ((hv_obj >= bmin) & (hv_obj <= bmax)).all(dim=-1)

            pen = F.relu(signed_in - self.penetration_margin_m) * in_bbox.float()
            return self.penetration_max_weight * pen.amax(dim=1).mean() + pen.mean()

        # Fallback path when called directly with only `(pred_hand_verts, pred_obj_pts)`
        hv = hv_scaled[:, ::4, :]
        op = pred_obj_pts.float()
        dists = torch.cdist(hv, op, p=2)
        nn_idx = dists.argmin(dim=-1)
        batch_idx = torch.arange(hv.shape[0], device=hv.device).unsqueeze(1)
        nearest_pts = op[batch_idx, nn_idx]
        obj_center = op.mean(dim=1, keepdim=True)
        out_normal = F.normalize(nearest_pts - obj_center, dim=-1, eps=1e-6)
        signed_in = -((hv - nearest_pts) * out_normal).sum(dim=-1)
        inside_hull = (hv - obj_center).norm(dim=-1) < (nearest_pts - obj_center).norm(dim=-1)
        pen = F.relu(signed_in - self.penetration_margin_m) * inside_hull.float()
        return self.penetration_max_weight * pen.amax(dim=1).mean() + pen.mean()

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        gt_verts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total weighted multi-task loss and per-term scalar dictionary."""
        dev = preds["mano_pose"].device
        device_type = dev.type if dev.type in {"cuda", "cpu"} else "cpu"

        with torch.amp.autocast(device_type=device_type, enabled=False):
            zero = preds["mano_pose"].float().sum() * 0.0
            terms: Dict[str, torch.Tensor] = {}

            # 1. MANO parameter supervision
            terms["mano_pose"] = _coord_loss(preds["mano_pose"].float(), batch["mano_pose"].to(dev).float(), self.coord_loss_type)
            terms["mano_trans"] = _coord_loss(preds["mano_trans"].float(), batch["mano_trans"].to(dev).float(), self.coord_loss_type)

            # 2. 3D MANO mesh vertices & MANO 21 joints supervision (`L_mesh`)
            if "hand_verts_3d" in preds and self.weights["mesh_verts"] > 0.0:
                if gt_verts is None:
                    if "hand_verts_3d" in batch:
                        gt_v = batch["hand_verts_3d"].to(dev).float()
                    elif self.mano_layer is not None:
                        with torch.no_grad():
                            gt_v, _ = self.mano_layer(
                                batch["mano_pose"].to(dev),
                                batch["mano_trans"].to(dev),
                                mano_betas=batch.get("mano_betas").to(dev) if "mano_betas" in batch else None,
                                is_left_hand=batch.get("is_left_hand").to(dev) if "is_left_hand" in batch else None,
                            )
                    else:
                        gt_v = None
                else:
                    gt_v = gt_verts.to(dev).float()

                terms["mesh_verts"] = (
                    _coord_loss(preds["hand_verts_3d"].float(), gt_v, self.coord_loss_type)
                    if gt_v is not None
                    else zero
                )
            else:
                terms["mesh_verts"] = zero

            if "hand_joints_3d_mano" in preds and self.weights["mano_joints"] > 0.0:
                terms["mano_joints"] = _coord_loss(
                    preds["hand_joints_3d_mano"].float(),
                    batch["hand_joints_3d"].to(dev).float(),
                    self.coord_loss_type,
                )
            else:
                terms["mano_joints"] = zero

            # 3. Hand Head 2: 21 wrist-relative 3D joints (`L_joints`)
            terms["joints_rel"] = _coord_loss(
                preds["hand_joints_3d_rel"].float(),
                batch["hand_joints_3d_rel"].to(dev).float(),
                self.coord_loss_type,
            )

            # 4. Object 3D translation & 3D rotation (`L_obj_trans`, `L_obj_rot`)
            gt_obj_t = batch["obj_trans"].to(dev).float()
            gt_obj_q = batch["obj_quat"].to(dev).float()
            gt_obj_R = batch["obj_rotmat"].to(dev).float()
            obj_cls = batch["obj_class_idx"].to(dev).long().view(-1).clamp(0, NUM_YCB_CLASSES - 1)
            rot_mask = (~self.sym_class_mask[obj_cls]) if self.mask_rot_on_symmetric else None

            terms["obj_trans"] = _coord_loss(preds["obj_trans"].float(), gt_obj_t, self.coord_loss_type)
            terms["obj_rot"] = compute_rotation_loss(
                preds["obj_quat"],
                gt_obj_q,
                pred_rotmat=preds.get("obj_rotmat"),
                gt_rotmat=gt_obj_R,
                mode=self.rot_loss_type,
                sample_mask=rot_mask,
            )

            # 5. Relative hand-object translation consistency (`L_rel_trans`)
            if "hand_joints_3d_mano" in preds:
                pred_rel = preds["obj_trans"].float() - preds["hand_joints_3d_mano"][:, 0].float()
                gt_rel = batch["rel_trans"].to(dev).float()
            else:
                pred_rel = preds["obj_trans"].float() - preds["mano_trans"].float()
                gt_rel = gt_obj_t - batch["mano_trans"].to(dev).float()
            terms["rel_trans"] = _coord_loss(pred_rel, gt_rel, self.coord_loss_type)

            # 6. Differentiable YCB point-cloud ADD loss (+ pure-rotation ADD + reuse transformed points)
            pred_obj_pts: Optional[torch.Tensor] = None
            need_pts = self.obj_points_bank is not None and (
                self.weights["obj_points_add"] > 0.0
                or self.weights["obj_rot_add"] > 0.0
                or self.weights["penetration"] > 0.0
            )
            if need_pts and self.weights["obj_points_add"] > 0.0:
                terms["obj_points_add"], pred_obj_pts = self._compute_add_point_loss(
                    preds["obj_rotmat"], preds["obj_trans"], gt_obj_R, gt_obj_t, obj_cls
                )
            else:
                terms["obj_points_add"] = zero
                if need_pts and self.weights["penetration"] > 0.0:
                    pred_obj_pts = self._transform_object_points(obj_cls, preds["obj_rotmat"], preds["obj_trans"])

            if self.obj_points_bank is not None and self.weights["obj_rot_add"] > 0.0:
                zero_t = torch.zeros_like(gt_obj_t)
                terms["obj_rot_add"], _ = self._compute_add_point_loss(
                    preds["obj_rotmat"], zero_t, gt_obj_R, zero_t, obj_cls
                )
            else:
                terms["obj_rot_add"] = zero

            # 7. Optional 2D reprojection loss
            if self.weights["reproj_2d"] > 0.0 and "hand_joints_3d" in preds and "intrinsics" in batch and "hand_joints_2d" in batch:
                terms["reproj_2d"] = self._compute_reproj_2d_loss(
                    preds["hand_joints_3d"], batch["hand_joints_2d"].to(dev), batch["intrinsics"].to(dev)
                )
            else:
                terms["reproj_2d"] = zero

            # 8. Optional penetration regularization
            if self.weights["penetration"] > 0.0 and "hand_verts_3d" in preds and pred_obj_pts is not None:
                hv_pen = preds["hand_verts_3d"]
                if self.training and self.penetration_hand_noise_m > 0.0:
                    noise = torch.randn(hv_pen.shape[0], 1, 3, device=hv_pen.device, dtype=hv_pen.dtype)
                    hv_pen = hv_pen + noise * self.penetration_hand_noise_m
                terms["penetration"] = self._compute_penetration_loss(
                    hv_pen,
                    pred_obj_pts,
                    pred_obj_R=preds["obj_rotmat"],
                    pred_obj_t=preds["obj_trans"],
                    obj_cls=obj_cls,
                )
            else:
                terms["penetration"] = zero

            # Total weighted sum
            total_loss = zero
            for name, val in terms.items():
                w = self.weights[name]
                if w > 0.0:
                    total_loss = total_loss + w * val

            loss_dict = {"total": float(total_loss.detach().item())}
            loss_dict.update({k: float(v.detach().item()) for k, v in terms.items()})
            return total_loss, loss_dict


def build_hoi_loss(
    cfg: Dict[str, Any],
    device: torch.device | str = "cpu",
    mano_layer: Optional[nn.Module] = None,
    use_mock_ycb_points: bool = False,
) -> HOIMultiTaskLoss:
    """Factory creating `HOIMultiTaskLoss` from YAML `loss:` configuration."""
    lcfg = cfg.get("loss", {})
    ds_cfg = cfg.get("dataset", {})
    paths = cfg.get("resolved_paths", {})

    w_add = float(lcfg.get("w_obj_points_add", 0.0))
    w_rot_add = float(lcfg.get("w_obj_rot_add", 0.0))
    w_pen = float(lcfg.get("w_penetration", 0.0))
    pts_bank, nrm_bank = None, None
    if w_add > 0.0 or w_rot_add > 0.0 or w_pen > 0.0:
        pts_bank, nrm_bank = load_ycb_surface_bank(
            models_dir=paths.get("models_dir"),
            num_points=int(lcfg.get("num_obj_points", 256)),
            use_mock=use_mock_ycb_points,
            seed=int(cfg.get("experiment", {}).get("seed", 42)),
        )

    return HOIMultiTaskLoss(
        w_mano_pose=float(lcfg.get("w_mano_pose", 1.0)),
        w_mano_trans=float(lcfg.get("w_mano_trans", 10.0)),
        w_mesh_verts=float(lcfg.get("w_mesh_verts", 10.0)),
        w_mano_joints=float(lcfg.get("w_mano_joints", 10.0)),
        w_joints_rel=float(lcfg.get("w_joints_rel", 10.0)),
        w_obj_trans=float(lcfg.get("w_obj_trans", 10.0)),
        w_obj_rot=float(lcfg.get("w_obj_rot", 1.0)),
        w_rel_trans=float(lcfg.get("w_rel_trans", 10.0)),
        w_obj_points_add=w_add,
        w_obj_rot_add=w_rot_add,
        w_reproj_2d=float(lcfg.get("w_reproj_2d", 0.0)),
        w_penetration=w_pen,
        coord_loss_type=str(lcfg.get("coord_loss_type", "mse")),
        rot_loss_type=str(lcfg.get("rot_loss_type", "mse")),
        use_symmetric_adds=bool(lcfg.get("use_symmetric_adds", False)),
        mask_rot_on_symmetric=bool(lcfg.get("mask_rot_on_symmetric", False)),
        penetration_margin_m=float(lcfg.get("penetration_margin_m", 0.002)),
        penetration_max_weight=float(lcfg.get("penetration_max_weight", 1.0)),
        penetration_hand_grad_scale=float(lcfg.get("penetration_hand_grad_scale", 0.25)),
        penetration_hand_noise_m=float(lcfg.get("penetration_hand_noise_m", 0.0)),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        mano_layer=mano_layer,
        obj_points_bank=pts_bank,
        obj_normals_bank=nrm_bank,
    ).to(device)
