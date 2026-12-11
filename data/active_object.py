"""Active Object detection, 3D mesh-to-mesh distance, visibility filtering, and Contact Map GT.

Implements TA-confirmed Phase 1 filtering rules:
  1. Hand present in 3D (`joint_3d != -1`)
  2. In-frame visibility (`>= min_visible_joints` 2D hand joints inside [0, 640) x [0, 480))
  3. Active contact (3D Euclidean point-to-surface distance between hand mesh and active YCB
     object mesh <= `contact_thresh_mm`, default 5.0 mm — TA approved 2-5 mm).

Also saves per-vertex 778-bit contact masks directly reused by Phase 4 (`ContactNet`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree

from utils.geometry import YCB_CLASSES, count_visible_joints


@dataclass
class FrameValidityResult:
    hand_present: bool
    num_visible_joints: int
    min_dist_mm: float
    is_active_contact: bool
    is_valid: bool
    contact_mask_778: np.ndarray  # (778,) uint8 binary {0, 1}
    num_contact_verts: int


class YCBModelCache:
    """Loads and caches canonical 3D YCB triangle meshes, surface point clouds, and proximity queries."""

    def __init__(self, models_dir: Path | str, num_surface_points: int = 2048, seed: int = 42) -> None:
        self.models_dir = Path(models_dir)
        self.num_surface_points = num_surface_points
        self.seed = seed
        self._meshes: Dict[int, object] = {}
        self._surface_points: Dict[int, np.ndarray] = {}
        self._surface_kdtrees: Dict[int, cKDTree] = {}
        self._proximity: Dict[int, object] = {}

    def _resolve_obj_path(self, ycb_id: int) -> Path:
        name = YCB_CLASSES.get(int(ycb_id))
        if name is None:
            raise KeyError(f"Unknown YCB ID: {ycb_id}")
        obj_dir = self.models_dir / name
        for candidate in ("textured_simple.obj", "textured.obj", "nontextured.ply"):
            p = obj_dir / candidate
            if p.exists():
                return p
        raise FileNotFoundError(
            f"No 3D mesh (.obj/.ply) found for YCB object {ycb_id} ({name}) under {obj_dir}. "
            "Download models.tar.gz from https://dex-ycb.github.io/."
        )

    def get_mesh(self, ycb_id: int):
        """Return canonical `trimesh.Trimesh` for `ycb_id` (vertices in meters)."""
        ycb_id = int(ycb_id)
        if ycb_id not in self._meshes:
            import trimesh

            mesh_path = self._resolve_obj_path(ycb_id)
            loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
            if isinstance(loaded, trimesh.Scene):
                loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
            self._meshes[ycb_id] = loaded
        return self._meshes[ycb_id]

    def get_surface_points(self, ycb_id: int) -> np.ndarray:
        """Return canonical (M, 3) float32 surface points in meters (used for ADD & fast pre-check)."""
        ycb_id = int(ycb_id)
        if ycb_id not in self._surface_points:
            name = YCB_CLASSES[ycb_id]
            pts_xyz = self.models_dir / name / "points.xyz"
            if pts_xyz.exists():
                pts = np.loadtxt(str(pts_xyz), dtype=np.float32)
                if pts.shape[0] > self.num_surface_points:
                    rng = np.random.default_rng(self.seed + ycb_id)
                    idx = rng.choice(pts.shape[0], size=self.num_surface_points, replace=False)
                    pts = pts[idx]
            else:
                import trimesh

                mesh = self.get_mesh(ycb_id)
                pts, _ = trimesh.sample.sample_surface(mesh, self.num_surface_points, seed=self.seed + ycb_id)
                pts = np.asarray(pts, dtype=np.float32)
            self._surface_points[ycb_id] = pts
            self._surface_kdtrees[ycb_id] = cKDTree(pts)
        return self._surface_points[ycb_id]

    def get_surface_kdtree(self, ycb_id: int) -> cKDTree:
        ycb_id = int(ycb_id)
        if ycb_id not in self._surface_kdtrees:
            self.get_surface_points(ycb_id)
        return self._surface_kdtrees[ycb_id]

    def get_proximity_query(self, ycb_id: int):
        ycb_id = int(ycb_id)
        if ycb_id not in self._proximity:
            import trimesh

            self._proximity[ycb_id] = trimesh.proximity.ProximityQuery(self.get_mesh(ycb_id))
        return self._proximity[ycb_id]


def compute_hand_to_object_distances_mm(
    hand_verts_m: np.ndarray,
    pose_y_3x4: np.ndarray,
    model_cache: YCBModelCache,
    ycb_id: int,
    fast_reject_margin_mm: float = 20.0,
    contact_thresh_mm: float = 5.0,
    exact_surface: bool = True,
) -> np.ndarray:
    """Compute Euclidean point-to-surface distances (mm) from 778 MANO vertices to a YCB mesh.

    Transforms hand vertices into the canonical object frame (avoiding mesh copying)
    and uses a fast KDTree pre-check before exact triangle-surface proximity queries.
    """
    hv = np.asarray(hand_verts_m, dtype=np.float64)
    R = np.asarray(pose_y_3x4[:, :3], dtype=np.float64)
    t = np.asarray(pose_y_3x4[:, 3], dtype=np.float64).reshape(1, 3)

    # Canonical object frame: x_obj = R^T (x_cam - t)
    hv_obj = (hv - t) @ R

    tree = model_cache.get_surface_kdtree(ycb_id)
    approx_dists_mm, _ = tree.query(hv_obj, k=1)
    approx_dists_mm = approx_dists_mm * 1000.0

    if (not exact_surface) or float(approx_dists_mm.min()) > (contact_thresh_mm + fast_reject_margin_mm):
        return approx_dists_mm.astype(np.float32)

    prox = model_cache.get_proximity_query(ycb_id)
    _, exact_dists_m, _ = prox.on_surface(hv_obj)
    return (np.asarray(exact_dists_m, dtype=np.float64) * 1000.0).astype(np.float32)


def evaluate_frame_validity(
    joint_3d: np.ndarray,
    joint_2d: np.ndarray,
    pose_y_active: np.ndarray,
    hand_verts_m: np.ndarray | None,
    model_cache: YCBModelCache | None,
    active_ycb_id: int,
    contact_thresh_mm: float = 5.0,
    min_visible_joints: int = 1,
    img_w: int = 640,
    img_h: int = 480,
    exact_surface: bool = True,
) -> FrameValidityResult:
    """Evaluate all 3 TA-approved validity criteria for a single DexYCB frame."""
    j3d = np.asarray(joint_3d, dtype=np.float32).reshape(21, 3)
    j2d = np.asarray(joint_2d, dtype=np.float32).reshape(21, 2)
    empty_mask = np.zeros(778, dtype=np.uint8)

    # 1. Hand presence check (DexYCB sets joint_3d to all -1 when hand is absent)
    hand_present = bool(not np.all(j3d == -1.0) and np.all(np.isfinite(j3d)))
    if not hand_present:
        return FrameValidityResult(False, 0, float("inf"), False, False, empty_mask, 0)

    # 2. In-frame visibility check (TA-confirmed: >= 1 joint inside [0, 640) x [0, 480))
    n_vis = count_visible_joints(j2d, img_w=img_w, img_h=img_h)
    if n_vis < min_visible_joints:
        return FrameValidityResult(True, n_vis, float("inf"), False, False, empty_mask, 0)

    # 3. 3D mesh-to-mesh active contact check (TA-confirmed: 2-5 mm threshold)
    if hand_verts_m is None or model_cache is None:
        return FrameValidityResult(True, n_vis, float("nan"), True, True, empty_mask, 0)

    dists_mm = compute_hand_to_object_distances_mm(
        hand_verts_m=hand_verts_m,
        pose_y_3x4=pose_y_active,
        model_cache=model_cache,
        ycb_id=active_ycb_id,
        contact_thresh_mm=contact_thresh_mm,
        exact_surface=exact_surface,
    )
    min_dist_mm = float(dists_mm.min())
    contact_mask = (dists_mm <= contact_thresh_mm).astype(np.uint8)
    n_contact = int(contact_mask.sum())
    is_active = n_contact > 0
    return FrameValidityResult(
        hand_present=True,
        num_visible_joints=n_vis,
        min_dist_mm=min_dist_mm,
        is_active_contact=is_active,
        is_valid=is_active,
        contact_mask_778=contact_mask,
        num_contact_verts=n_contact,
    )
