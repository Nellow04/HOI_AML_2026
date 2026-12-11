"""Headless 2D/3D visualization utilities for Figures 2, 4, and 5 of the project report.

Uses pure Matplotlib + OpenCV z-sorted triangle rasterization so rendering works
reliably on Google Colab, Linux HPC, and Windows without OpenGL / EGL issues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.geometry import (
    FINGER_COLORS_RGB,
    HAND_SKELETON_EDGES,
    YCB_CLASSES,
    project_points_3d_to_2d,
)


def draw_hand_skeleton_2d(
    image_rgb: np.ndarray,
    joints_2d: np.ndarray,
    radius: int = 3,
    thickness: int = 2,
) -> np.ndarray:
    """Draw 21 DexYCB hand joints and bones onto a copy of `image_rgb` (H, W, 3) uint8."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    pts = np.asarray(joints_2d, dtype=np.float32)

    for edge_idx, (i, j) in enumerate(HAND_SKELETON_EDGES):
        finger_idx = edge_idx // 4
        color = FINGER_COLORS_RGB[finger_idx]
        p1, p2 = pts[i], pts[j]
        if np.all(np.isfinite(p1)) and np.all(np.isfinite(p2)):
            cv2.line(
                canvas,
                (int(round(p1[0])), int(round(p1[1]))),
                (int(round(p2[0])), int(round(p2[1]))),
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )

    for idx, p in enumerate(pts):
        if np.all(np.isfinite(p)) and 0 <= p[0] < w and 0 <= p[1] < h:
            color = (255, 255, 255) if idx == 0 else FINGER_COLORS_RGB[(idx - 1) // 4]
            cv2.circle(canvas, (int(round(p[0])), int(round(p[1]))), radius, color, -1, lineType=cv2.LINE_AA)
    return canvas


def draw_object_axes_3d(
    image_rgb: np.ndarray,
    pose_3x4: np.ndarray,
    K: np.ndarray,
    axis_length_m: float = 0.06,
    label: Optional[str] = None,
) -> np.ndarray:
    """Project and draw 3D RGB coordinate axes (X=red, Y=green, Z=blue) for an object pose [R|t]."""
    canvas = image_rgb.copy()
    R = pose_3x4[:, :3]
    t = pose_3x4[:, 3]
    axes_obj = np.array(
        [
            [0.0, 0.0, 0.0],
            [axis_length_m, 0.0, 0.0],
            [0.0, axis_length_m, 0.0],
            [0.0, 0.0, axis_length_m],
        ],
        dtype=np.float32,
    )
    axes_cam = axes_obj @ R.T + t.reshape(1, 3)
    if axes_cam[0, 2] <= 0.01:
        return canvas
    pts_2d = project_points_3d_to_2d(axes_cam, K)
    origin = tuple(np.round(pts_2d[0]).astype(int))
    axis_colors = [(255, 40, 40), (40, 230, 40), (40, 120, 255)]
    for k, color in enumerate(axis_colors, start=1):
        tip = tuple(np.round(pts_2d[k]).astype(int))
        cv2.line(canvas, origin, tip, color, 2, lineType=cv2.LINE_AA)
    if label:
        cv2.putText(
            canvas,
            label,
            (origin[0] + 4, max(origin[1] - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def rasterize_mesh_overlay(
    image_rgb: np.ndarray,
    verts_cam: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    base_color_rgb: tuple[int, int, int],
    alpha: float = 0.65,
) -> np.ndarray:
    """Headless painter's-algorithm shaded 3D mesh overlay with transparency `alpha` (Fig. 4)."""
    overlay = image_rgb.copy()
    verts = np.asarray(verts_cam, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)

    pts_2d = project_points_3d_to_2d(verts, K)
    tri_3d = verts[faces]  # (F, 3, 3)
    tri_z = tri_3d[:, :, 2].mean(axis=1)
    valid = tri_z > 0.05
    if not np.any(valid):
        return overlay

    tri_3d = tri_3d[valid]
    tri_z = tri_z[valid]
    tri_2d = pts_2d[faces[valid]]

    # Simple directional shading along camera viewing direction for clear 3D depth perception
    e1 = tri_3d[:, 1] - tri_3d[:, 0]
    e2 = tri_3d[:, 2] - tri_3d[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.clip(norms, 1e-8, None)
    light_dir = np.array([0.0, -0.3, -1.0], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    shade = np.clip(0.35 + 0.65 * np.abs(normals @ light_dir), 0.25, 1.0)

    # Sort back-to-front (painter's algorithm)
    order = np.argsort(-tri_z)
    mesh_layer = image_rgb.copy()
    mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    base_col = np.array(base_color_rgb, dtype=np.float32)

    for idx in order:
        poly = np.round(tri_2d[idx]).astype(np.int32).reshape(-1, 1, 2)
        col = tuple(int(c) for c in np.clip(base_col * shade[idx], 0, 255))
        cv2.fillConvexPoly(mesh_layer, poly, col, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask, poly, 1)

    fg = mask > 0
    blended = image_rgb.astype(np.float32)
    blended[fg] = (1.0 - alpha) * blended[fg] + alpha * mesh_layer[fg].astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def plot_inspection_sample(
    image_rgb: np.ndarray,
    depth_mm: np.ndarray,
    joints_2d: np.ndarray,
    pose_y: np.ndarray,
    ycb_ids: list[int],
    active_obj_idx: int,
    K: np.ndarray,
    title: str = "",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Render Figure 2-style 3-panel inspection plot: RGB | Depth (mm) | RGB + Hand Joints + Object Axes."""
    annotated = draw_hand_skeleton_2d(image_rgb, joints_2d)
    for idx, ycb_id in enumerate(ycb_ids):
        short_name = YCB_CLASSES.get(int(ycb_id), str(ycb_id)).split("_", 1)[0]
        tag = f"*{short_name}" if idx == active_obj_idx else short_name
        annotated = draw_object_axes_3d(annotated, pose_y[idx], K, label=tag)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].imshow(image_rgb)
    axes[0].set_title("RGB Frame")
    axes[0].axis("off")

    depth_valid = np.where(depth_mm > 0, depth_mm, np.nan)
    im_d = axes[1].imshow(depth_valid, cmap="viridis")
    axes[1].set_title("Depth (mm)")
    axes[1].axis("off")
    fig.colorbar(im_d, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(annotated)
    axes[2].set_title("2D Hand Joints + 6D Object Poses (*active)")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def render_hoi_scene_overlay(
    image_rgb: np.ndarray,
    K: np.ndarray,
    hand_verts_cam: Optional[np.ndarray] = None,
    hand_faces: Optional[np.ndarray] = None,
    hand_joints_3d: Optional[np.ndarray] = None,
    obj_verts_cam: Optional[np.ndarray] = None,
    obj_faces: Optional[np.ndarray] = None,
    hand_color_rgb: tuple[int, int, int] = (46, 175, 80),
    obj_color_rgb: tuple[int, int, int] = (52, 110, 185),
    alpha: float = 0.65,
    draw_skeleton: bool = True,
) -> np.ndarray:
    """Unified Z-sorted painter's-algorithm overlay of MANO hand + YCB object meshes (Fig. 4).

    Sorting hand and object triangles jointly by depth correctly depicts mutual occlusions
    and visual interpenetrations without requiring OpenGL / EGL.
    """
    tri_3d_parts: list[np.ndarray] = []
    tri_2d_parts: list[np.ndarray] = []
    tri_col_parts: list[np.ndarray] = []

    def _append_mesh(verts: np.ndarray, faces: np.ndarray, color_rgb: tuple[int, int, int]) -> None:
        v = np.asarray(verts, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32)
        t3d = v[f]  # (F, 3, 3)
        tz = t3d[:, :, 2].mean(axis=1)
        valid = tz > 0.05
        if not np.any(valid):
            return
        t3d = t3d[valid]
        pts_2d = project_points_3d_to_2d(v, K)
        t2d = pts_2d[f[valid]]

        e1 = t3d[:, 1] - t3d[:, 0]
        e2 = t3d[:, 2] - t3d[:, 0]
        normals = np.cross(e1, e2)
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = normals / np.clip(norms, 1e-8, None)
        light_dir = np.array([0.1, -0.3, -1.0], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        shade = np.clip(0.35 + 0.65 * np.abs(normals @ light_dir), 0.25, 1.0)

        base = np.array(color_rgb, dtype=np.float32).reshape(1, 3)
        cols = np.clip(base * shade[:, None], 0, 255).astype(np.uint8)
        tri_3d_parts.append(t3d)
        tri_2d_parts.append(t2d)
        tri_col_parts.append(cols)

    if hand_verts_cam is not None and hand_faces is not None:
        _append_mesh(hand_verts_cam, hand_faces, hand_color_rgb)
    if obj_verts_cam is not None and obj_faces is not None:
        _append_mesh(obj_verts_cam, obj_faces, obj_color_rgb)

    if not tri_3d_parts:
        out = image_rgb.copy()
    else:
        all_3d = np.concatenate(tri_3d_parts, axis=0)
        all_2d = np.concatenate(tri_2d_parts, axis=0)
        all_col = np.concatenate(tri_col_parts, axis=0)
        all_z = all_3d[:, :, 2].mean(axis=1)
        order = np.argsort(-all_z)  # Back-to-front

        mesh_layer = image_rgb.copy()
        mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        for idx in order:
            poly = np.round(all_2d[idx]).astype(np.int32).reshape(-1, 1, 2)
            col = (int(all_col[idx, 0]), int(all_col[idx, 1]), int(all_col[idx, 2]))
            cv2.fillConvexPoly(mesh_layer, poly, col, lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(mask, poly, 1)

        fg = mask > 0
        blended = image_rgb.astype(np.float32)
        blended[fg] = (1.0 - alpha) * blended[fg] + alpha * mesh_layer[fg].astype(np.float32)
        out = np.clip(blended, 0, 255).astype(np.uint8)

    if draw_skeleton and hand_joints_3d is not None:
        j2d = project_points_3d_to_2d(hand_joints_3d, K)
        out = draw_hand_skeleton_2d(out, j2d, radius=2, thickness=1)
    return out


def plot_hoi_comparison(
    image_rgb: np.ndarray,
    gt_overlay: np.ndarray,
    pred_overlay: Optional[np.ndarray] = None,
    title: str = "",
    pred_subtitle: str = "Predicted Meshes + Pose",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 2-panel (RGB | GT) or 3-panel (RGB | GT | Pred) Figure 4 qualitative panel."""
    panels = [("Original RGB", image_rgb), ("Ground Truth Meshes + Pose", gt_overlay)]
    if pred_overlay is not None:
        panels.append((pred_subtitle, pred_overlay))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.6))
    for ax, (subtitle, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=10)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=10.5)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

