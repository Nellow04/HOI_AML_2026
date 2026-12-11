"""3D geometry, rotations, camera projection, Procrustes alignment, and DexYCB constants."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

# Official DexYCB YCB object ID -> folder name mapping (IDs 1..21)
YCB_CLASSES: dict[int, str] = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}

NUM_YCB_CLASSES: int = len(YCB_CLASSES)

# Standard BOP / YCB-Video symmetric objects (useful for ADD-S and error analysis)
YCB_SYMMETRIC_IDS: set[int] = {13, 16, 19, 20, 21}

# DexYCB / OpenPose 21-joint hand skeleton edges (wrist=0, thumb=1..4, index=5..8,
# middle=9..12, ring=13..16, pinky=17..20)
HAND_SKELETON_EDGES: list[tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
]

FINGER_COLORS_RGB: list[tuple[int, int, int]] = [
    (255, 64, 64),    # Thumb  (red)
    (255, 180, 0),    # Index  (amber)
    (46, 204, 113),   # Middle (green)
    (52, 152, 219),   # Ring   (blue)
    (155, 89, 182),   # Pinky  (purple)
]


def load_camera_intrinsics(calibration_dir: Path, serial: str, resolution: str = "640x480") -> np.ndarray:
    """Load the 3x3 camera intrinsics matrix K from DexYCB calibration/intrinsics/.

    Handles DexYCB's `!!python/tuple` YAML tag safely via a SafeLoader subclass.
    """
    import yaml

    class _DexYCBSafeLoader(yaml.SafeLoader):
        pass

    _DexYCBSafeLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node)),
    )

    yml_path = calibration_dir / "intrinsics" / f"{serial}_{resolution}.yml"
    if not yml_path.exists():
        raise FileNotFoundError(f"Camera intrinsics file not found: {yml_path}")
    with yml_path.open("r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=_DexYCBSafeLoader)
    color = data["color"]
    K = np.array(
        [
            [color["fx"], 0.0, color["ppx"]],
            [0.0, color["fy"], color["ppy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K


def project_points_3d_to_2d(pts_3d: np.ndarray, K: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Project 3D points (..., 3) in camera coordinates into 2D pixels (..., 2)."""
    pts_3d = np.asarray(pts_3d, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    z = np.where(np.abs(pts_3d[..., 2:3]) < eps, eps, pts_3d[..., 2:3])
    uvw = pts_3d @ K.T
    uv = uvw[..., :2] / z
    return uv.astype(np.float32)


def rotmat_to_quat_np(R: np.ndarray, canonical_positive_w: bool = True) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a normalized unit quaternion (w, x, y, z) using Shepperd's method."""
    R = np.asarray(R, dtype=np.float64)
    trace = np.trace(R)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm > 1e-12:
        q /= norm
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if canonical_positive_w and q[0] < 0.0:
        q = -q
    return q.astype(np.float32)


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) (..., 4) in (w, x, y, z) format to 3x3 rotation matrix(es) (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.clip(norm, 1e-12, None)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    R = np.stack(
        [
            np.stack([r00, r01, r02], axis=-1),
            np.stack([r10, r11, r12], axis=-1),
            np.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )
    return R.astype(np.float32)


def quat_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    """Differentiable conversion of (..., 4) (w, x, y, z) quaternions to (..., 3, 3) rotation matrices."""
    q = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-8)
    w, x, y, z = q.unbind(dim=-1)

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def rot6d_to_rotmat_torch(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert Zhou et al. continuous 6D rotation representation (..., 6) to SO(3) matrices (..., 3, 3)."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1, eps=1e-8)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(a2 - proj, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def procrustes_align(pred: np.ndarray, gt: np.ndarray, with_scale: bool = True) -> np.ndarray:
    """Compute similarity (scale + rotation + translation) Procrustes alignment of pred (N, 3) onto gt (N, 3).

    Returns aligned `pred_hat` with shape (N, 3) and guaranteed proper rotation det(R) = +1.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) arrays of equal shape, got pred={pred.shape}, gt={gt.shape}")

    mu_pred = pred.mean(axis=0, keepdims=True)
    mu_gt = gt.mean(axis=0, keepdims=True)
    x = pred - mu_pred
    y = gt - mu_gt

    var_x = float(np.sum(x * x))
    if var_x < 1e-12:
        return np.broadcast_to(mu_gt, pred.shape).astype(np.float32).copy()

    # Cross-covariance matrix (3, 3)
    cov = y.T @ x
    U, s_vals, Vt = np.linalg.svd(cov)

    # Guard against reflection so det(R) = +1
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    Z = np.diag([1.0, 1.0, det_sign])
    R = U @ Z @ Vt

    if with_scale:
        scale = float(np.sum(s_vals * np.array([1.0, 1.0, det_sign])) / var_x)
    else:
        scale = 1.0

    aligned = scale * (x @ R.T) + mu_gt
    return aligned.astype(np.float32)


def compute_hand_bbox(
    joints_2d: np.ndarray,
    img_w: int = 640,
    img_h: int = 480,
    seg_mask: np.ndarray | None = None,
    scale_factor: float = 1.6,
    min_box_size: float = 48.0,
) -> Tuple[float, float, float]:
    """Compute a hand-centered square bounding box (cx, cy, box_size) in pixel coordinates.

    Uses in-frame 2D hand joints when available, falling back to all projected joints
    or the segmentation hand mask (`seg == 255`) when joints are partially occluded/truncated.
    """
    j2d = np.asarray(joints_2d, dtype=np.float32)
    valid = (
        np.isfinite(j2d[:, 0])
        & np.isfinite(j2d[:, 1])
        & (j2d[:, 0] >= 0.0)
        & (j2d[:, 0] < float(img_w))
        & (j2d[:, 1] >= 0.0)
        & (j2d[:, 1] < float(img_h))
    )

    if valid.sum() >= 3:
        pts = j2d[valid]
    elif seg_mask is not None and np.any(seg_mask == 255):
        ys, xs = np.where(seg_mask == 255)
        pts = np.stack([xs, ys], axis=-1).astype(np.float32)
    else:
        pts = np.clip(j2d, [0.0, 0.0], [float(img_w - 1), float(img_h - 1)])

    x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
    x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    raw_size = max(x_max - x_min, y_max - y_min, min_box_size)
    box_size = max(raw_size * scale_factor, min_box_size)
    return cx, cy, box_size


def count_visible_joints(joints_2d: np.ndarray, img_w: int = 640, img_h: int = 480) -> int:
    """Count how many of the 21 projected 2D hand joints lie strictly inside [0, img_w) x [0, img_h)."""
    j2d = np.asarray(joints_2d, dtype=np.float32)
    in_bounds = (
        np.isfinite(j2d[:, 0])
        & np.isfinite(j2d[:, 1])
        & (j2d[:, 0] >= 0.0)
        & (j2d[:, 0] < float(img_w))
        & (j2d[:, 1] >= 0.0)
        & (j2d[:, 1] < float(img_h))
    )
    return int(np.sum(in_bounds))
