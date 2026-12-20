"""Evaluation metrics suite for HOI_AML_2026 (Tables 1, 2, and 3).

All 3D spatial metrics accept inputs in **millimeters (mm)** (use `m_to_mm=True`
if passing DexYCB meter arrays directly).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from utils.geometry import procrustes_align


def _to_mm(arr: np.ndarray, m_to_mm: bool) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    return arr * 1000.0 if m_to_mm else arr


# ==============================================================================
# 3D Hand Joint & Mesh Metrics (Tables 1 & 2)
# ==============================================================================

def compute_mpjpe(pred_j: np.ndarray, gt_j: np.ndarray, m_to_mm: bool = False) -> float:
    """Mean Per-Joint Position Error (mm) over (21, 3) joints."""
    p = _to_mm(pred_j, m_to_mm)
    g = _to_mm(gt_j, m_to_mm)
    return float(np.linalg.norm(p - g, axis=-1).mean())


def compute_rrj(pred_j: np.ndarray, gt_j: np.ndarray, root_idx: int = 0, m_to_mm: bool = False) -> float:
    """Root-Relative Joint Error (mm), subtracting the wrist joint (index 0)."""
    p = _to_mm(pred_j, m_to_mm)
    g = _to_mm(gt_j, m_to_mm)
    p_rel = p - p[root_idx : root_idx + 1]
    g_rel = g - g[root_idx : root_idx + 1]
    return float(np.linalg.norm(p_rel - g_rel, axis=-1).mean())


def compute_paj(pred_j: np.ndarray, gt_j: np.ndarray, m_to_mm: bool = False) -> float:
    """Procrustes-Aligned MPJPE (PA-MPJPE / PAJ, mm)."""
    p = _to_mm(pred_j, m_to_mm)
    g = _to_mm(gt_j, m_to_mm)
    p_aligned = procrustes_align(p, g, with_scale=True)
    return float(np.linalg.norm(p_aligned - g, axis=-1).mean())


def compute_mpvpe(pred_v: np.ndarray, gt_v: np.ndarray, m_to_mm: bool = False) -> float:
    """Mean Per-Vertex Position Error (mm) over (778, 3) MANO vertices."""
    p = _to_mm(pred_v, m_to_mm)
    g = _to_mm(gt_v, m_to_mm)
    return float(np.linalg.norm(p - g, axis=-1).mean())


def compute_rrv(
    pred_v: np.ndarray,
    gt_v: np.ndarray,
    pred_root: np.ndarray | None = None,
    gt_root: np.ndarray | None = None,
    m_to_mm: bool = False,
) -> float:
    """Root-Relative Vertex Error (mm).

    Centers vertices by `pred_root` / `gt_root` (wrist joint) when provided,
    otherwise falls back to vertex centroid centering.
    """
    p = _to_mm(pred_v, m_to_mm)
    g = _to_mm(gt_v, m_to_mm)
    p_r = _to_mm(pred_root, m_to_mm).reshape(1, 3) if pred_root is not None else p.mean(axis=0, keepdims=True)
    g_r = _to_mm(gt_root, m_to_mm).reshape(1, 3) if gt_root is not None else g.mean(axis=0, keepdims=True)
    return float(np.linalg.norm((p - p_r) - (g - g_r), axis=-1).mean())


def compute_pav(pred_v: np.ndarray, gt_v: np.ndarray, m_to_mm: bool = False) -> float:
    """Procrustes-Aligned MPVPE (PA-MPVPE / PAV, mm)."""
    p = _to_mm(pred_v, m_to_mm)
    g = _to_mm(gt_v, m_to_mm)
    p_aligned = procrustes_align(p, g, with_scale=True)
    return float(np.linalg.norm(p_aligned - g, axis=-1).mean())


def compute_auc_pck(errors_mm: np.ndarray, max_thresh_mm: float = 50.0, num_steps: int | None = None) -> float:
    """Area Under the 3D PCK curve over [0, max_thresh_mm] normalized to [0, 1].

    When `num_steps is None` (default), computes the exact continuous integral
    `mean(clip(1 - err / max_thresh_mm, 0, 1))`, eliminating grid discretization bias.
    When `num_steps` is an integer, evaluates trapezoidal integration on `num_steps + 1` points.
    """
    errs = np.asarray(errors_mm, dtype=np.float64).reshape(-1)
    if errs.size == 0:
        return 0.0
    if num_steps is None:
        return float(np.clip(1.0 - errs / float(max_thresh_mm), 0.0, 1.0).mean())
    thresholds = np.linspace(0.0, max_thresh_mm, num_steps + 1)
    pck = np.array([(errs <= t).mean() for t in thresholds], dtype=np.float64)
    auc = float(0.5 * np.sum((pck[:-1] + pck[1:]) * np.diff(thresholds)) / max_thresh_mm)
    return auc


# ==============================================================================
# 6D Object Pose & Physical Plausibility Metrics (Table 2)
# ==============================================================================

def compute_add(
    pred_R: np.ndarray,
    pred_t: np.ndarray,
    gt_R: np.ndarray,
    gt_t: np.ndarray,
    model_points: np.ndarray,
    symmetric: bool = False,
    m_to_mm: bool = False,
) -> float:
    """Average 3D Distance of Model Points (ADD, or ADD-S if `symmetric=True`) in mm.

    Args:
        pred_R, gt_R: (3, 3) rotation matrices.
        pred_t, gt_t: (3,) translation vectors.
        model_points: (M, 3) 3D points sampled on the canonical YCB object surface.
    """
    pts = _to_mm(model_points, m_to_mm)
    pt = _to_mm(pred_t, m_to_mm).reshape(1, 3)
    gt = _to_mm(gt_t, m_to_mm).reshape(1, 3)
    pred_pts = pts @ np.asarray(pred_R, dtype=np.float64).T + pt
    gt_pts = pts @ np.asarray(gt_R, dtype=np.float64).T + gt

    if not symmetric:
        return float(np.linalg.norm(pred_pts - gt_pts, axis=-1).mean())
    from scipy.spatial import cKDTree

    tree = cKDTree(gt_pts)
    dists, _ = tree.query(pred_pts, k=1)
    return float(dists.mean())


def compute_penetration_depth(
    hand_verts: np.ndarray,
    obj_mesh,
    obj_R: np.ndarray,
    obj_t: np.ndarray,
    mode: str = "max",
    m_to_mm: bool = False,
) -> float:
    """Compute hand-into-object Penetration Depth (PD) in mm.

    Transforms `hand_verts` into the canonical object frame (faster than copying
    the object mesh every frame!) and queries `trimesh.proximity.signed_distance`
    (positive = inside watertight object surface in trimesh).

    Args:
        hand_verts: (778, 3) predicted hand vertices.
        obj_mesh:   `trimesh.Trimesh` object mesh in canonical object coordinates (meters).
        obj_R:      (3, 3) object rotation in camera coordinates.
        obj_t:      (3,) object translation in camera coordinates (same unit as `hand_verts`).
        mode:       'max' (maximum penetration depth per frame, 0 if no penetration) or
                    'mean' (mean depth over penetrating vertices, 0 if none).
    """
    import trimesh

    hv = np.asarray(hand_verts, dtype=np.float64)
    ot = np.asarray(obj_t, dtype=np.float64).reshape(1, 3)
    oR = np.asarray(obj_R, dtype=np.float64)

    # Bring hand vertices into canonical object coordinates (in meters to match obj_mesh)
    if not m_to_mm:
        hv_m = hv / 1000.0
        ot_m = ot / 1000.0
    else:
        hv_m = hv
        ot_m = ot

    hv_obj = (hv_m - ot_m) @ oR  # R^T (x - t)

    # Exact zero-approximation acceleration:
    # 1) Any point outside the object's AABB cannot lie inside the watertight surface.
    # 2) Query `contains()` before `closest_point()` so expensive triangle-BVH distance
    #    queries run ONLY on the few vertices actually penetrating the mesh (~20-50x faster
    #    than calling `signed_distance` on all 778 vertices, with identical numerical output).
    bounds = getattr(obj_mesh, "bounds", None)
    if bounds is not None:
        bmin = np.asarray(bounds[0], dtype=np.float64) - 1e-6
        bmax = np.asarray(bounds[1], dtype=np.float64) + 1e-6
        in_aabb = np.all((hv_obj >= bmin) & (hv_obj <= bmax), axis=-1)
        if not np.any(in_aabb):
            return 0.0
        hv_obj = hv_obj[in_aabb]

    if hasattr(obj_mesh, "contains"):
        inside = np.asarray(obj_mesh.contains(hv_obj), dtype=np.bool_)
        if not np.any(inside):
            return 0.0
        _, dists_m, _ = trimesh.proximity.closest_point(obj_mesh, hv_obj[inside])
        penetrating_mm = np.asarray(dists_m, dtype=np.float64) * 1000.0
        penetrating_mm = penetrating_mm[penetrating_mm > 0.0]
    else:
        signed_dists_m = trimesh.proximity.signed_distance(obj_mesh, hv_obj)
        penetrating_mm = signed_dists_m[signed_dists_m > 0.0] * 1000.0

    if penetrating_mm.size == 0:
        return 0.0
    if mode == "mean":
        return float(penetrating_mm.mean())
    return float(penetrating_mm.max())


# ==============================================================================
# Per-Vertex Contact Classification Metrics (Part 4 — Table 3)
# ==============================================================================

def compute_contact_metrics(
    pred_probs: np.ndarray,
    gt_binary: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute Precision, Recall, F1-Score, and IoU for 778-vertex contact prediction."""
    pred = (np.asarray(pred_probs) >= threshold).astype(np.bool_)
    gt = (np.asarray(gt_binary) > 0.5).astype(np.bool_)

    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }


# ==============================================================================
# Batch / Dataset Metric Accumulator
# ==============================================================================

@dataclass
class HOIMetricAccumulator:
    """Accumulates per-sample hand, object, and penetration metrics across an evaluation split."""

    mpvpe: List[float] = field(default_factory=list)
    rrv: List[float] = field(default_factory=list)
    pav: List[float] = field(default_factory=list)
    mpjpe: List[float] = field(default_factory=list)
    rrj: List[float] = field(default_factory=list)
    paj: List[float] = field(default_factory=list)
    add: List[float] = field(default_factory=list)
    pd: List[float] = field(default_factory=list)
    all_vertex_errors_mm: List[np.ndarray] = field(default_factory=list)
    all_joint_errors_mm: List[np.ndarray] = field(default_factory=list)
    all_pa_vertex_errors_mm: List[np.ndarray] = field(default_factory=list)
    all_pa_joint_errors_mm: List[np.ndarray] = field(default_factory=list)

    def update_hand(
        self,
        pred_verts: np.ndarray,
        gt_verts: np.ndarray,
        pred_joints: np.ndarray,
        gt_joints: np.ndarray,
        m_to_mm: bool = False,
    ) -> None:
        pv = _to_mm(pred_verts, m_to_mm)
        gv = _to_mm(gt_verts, m_to_mm)
        pj = _to_mm(pred_joints, m_to_mm)
        gj = _to_mm(gt_joints, m_to_mm)

        v_err = np.linalg.norm(pv - gv, axis=-1)
        j_err = np.linalg.norm(pj - gj, axis=-1)
        pv_pa = procrustes_align(pv, gv, with_scale=True)
        pj_pa = procrustes_align(pj, gj, with_scale=True)
        v_pa_err = np.linalg.norm(pv_pa - gv, axis=-1)
        j_pa_err = np.linalg.norm(pj_pa - gj, axis=-1)

        self.mpvpe.append(float(v_err.mean()))
        self.rrv.append(compute_rrv(pv, gv, pred_root=pj[0], gt_root=gj[0], m_to_mm=False))
        self.pav.append(float(v_pa_err.mean()))
        self.mpjpe.append(float(j_err.mean()))
        self.rrj.append(compute_rrj(pj, gj, root_idx=0, m_to_mm=False))
        self.paj.append(float(j_pa_err.mean()))

        self.all_vertex_errors_mm.append(v_err.astype(np.float32))
        self.all_joint_errors_mm.append(j_err.astype(np.float32))
        self.all_pa_vertex_errors_mm.append(v_pa_err.astype(np.float32))
        self.all_pa_joint_errors_mm.append(j_pa_err.astype(np.float32))

    def update_object(
        self,
        pred_R: np.ndarray,
        pred_t: np.ndarray,
        gt_R: np.ndarray,
        gt_t: np.ndarray,
        model_points: np.ndarray,
        symmetric: bool = False,
        pred_hand_verts: np.ndarray | None = None,
        obj_mesh=None,
        pd_mode: str = "max",
        m_to_mm: bool = False,
    ) -> None:
        self.add.append(
            compute_add(pred_R, pred_t, gt_R, gt_t, model_points, symmetric=symmetric, m_to_mm=m_to_mm)
        )
        if pred_hand_verts is not None and obj_mesh is not None:
            self.pd.append(
                compute_penetration_depth(
                    pred_hand_verts, obj_mesh, pred_R, pred_t, mode=pd_mode, m_to_mm=m_to_mm
                )
            )

    def summarize(self) -> Dict[str, float]:
        def _mean(xs: List[float]) -> float:
            return float(np.mean(xs)) if xs else float("nan")

        v_errs = np.concatenate(self.all_vertex_errors_mm) if self.all_vertex_errors_mm else np.array([])
        j_errs = np.concatenate(self.all_joint_errors_mm) if self.all_joint_errors_mm else np.array([])
        v_pa_errs = np.concatenate(self.all_pa_vertex_errors_mm) if self.all_pa_vertex_errors_mm else np.array([])
        j_pa_errs = np.concatenate(self.all_pa_joint_errors_mm) if self.all_pa_joint_errors_mm else np.array([])

        return {
            "MPVPE": _mean(self.mpvpe),
            "RRV": _mean(self.rrv),
            "PAV": _mean(self.pav),
            "AUCV": compute_auc_pck(v_errs, max_thresh_mm=50.0),
            "AUCV_PA": compute_auc_pck(v_pa_errs, max_thresh_mm=50.0),
            "MPJPE": _mean(self.mpjpe),
            "RRJ": _mean(self.rrj),
            "PAJ": _mean(self.paj),
            "AUCJ": compute_auc_pck(j_errs, max_thresh_mm=50.0),
            "AUCJ_PA": compute_auc_pck(j_pa_errs, max_thresh_mm=50.0),
            "ADD": _mean(self.add),
            "PD": _mean(self.pd),
            "num_samples": float(len(self.mpjpe)),
        }
