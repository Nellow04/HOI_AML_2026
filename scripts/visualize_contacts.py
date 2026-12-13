"""Figure 5 — per-vertex hand contact maps on the MANO mesh (Predicted vs. Ground Truth).

Headless (Matplotlib `Agg`) orthographic painter's-algorithm renderer: no OpenGL / EGL needed,
so it runs identically on Colab, Linux and Windows. Each panel shows the 778-vertex MANO mesh
from automatically computed palmar / dorsal / thumb-side views (derived from the 21 joints).

Rows (whatever is available):
    1. Ground truth contact mask (<= 5 mm mesh-to-mesh distance, Phase 1)
    2. Predicted contact probability heatmap  sigmoid(contact_logits)
    3. Error map at threshold tau: TP / FP / FN / TN

Modes:
    # Synthetic sanity check (no data, no MANO needed)
    python scripts/visualize_contacts.py --mode demo --out-dir outputs/fig5_demo

    # GT contact maps right after Gate 1 (needs index, contact_maps.npz, MANO, calibration)
    python scripts/visualize_contacts.py --mode gt --split val --num-frames 6 --out-dir outputs/fig5_gt

    # Predictions from `eval.py --task contact --save-preds preds.npz` (after training)
    python scripts/visualize_contacts.py --mode preds --preds outputs/contact_val_preds.npz \
        --split val --select spread --num-frames 6 --out-dir outputs/fig5_pred
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Okabe–Ito colour-blind-safe palette for the categorical error map
BASE_GRAY = np.array(to_rgb("#d9d9d9"))
CONTACT_RGB = np.array(to_rgb("#D55E00"))  # GT contact (vermillion)
ERROR_COLORS = {
    0: np.array(to_rgb("#d9d9d9")),  # TN
    1: np.array(to_rgb("#009E73")),  # TP (bluish green)
    2: np.array(to_rgb("#E69F00")),  # FP (orange)
    3: np.array(to_rgb("#0072B2")),  # FN (blue)
}
ERROR_LABELS = {1: "TP", 2: "FP", 3: "FN", 0: "TN"}
HEATMAP_CMAP = "inferno_r"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


# ==============================================================================
# Geometry helpers
# ==============================================================================

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def compute_view_frames(
    joints: Optional[np.ndarray] = None,
    is_left: bool = False,
) -> Dict[str, np.ndarray]:
    """Return {view_name: R (3, 3)} whose rows are (right, up, towards-viewer) in mesh coordinates.

    With DexYCB 21 joints (0 wrist, 2 thumb MCP, 5 index MCP, 9 middle MCP, 17 pinky MCP):
    palm normal n = (index_MCP − wrist) × (pinky_MCP − wrist) for a right hand (negated for
    a left hand, whose MANO mesh is mirrored); 'up' points from the wrist to the middle MCP.
    """
    if joints is None:
        up, n, lat = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        names = ("front", "back", "side")
    else:
        j = np.asarray(joints, dtype=np.float64).reshape(21, 3)
        n = _unit(np.cross(j[5] - j[0], j[17] - j[0]))
        if is_left:
            n = -n
        up = j[9] - j[0]
        up = _unit(up - np.dot(up, n) * n)
        lat = _unit(np.cross(up, n))
        thumb = j[2] - j[0]
        if np.dot(thumb, lat) < 0:  # make the side view look at the thumb side
            lat = -lat
        names = ("palmar", "dorsal", "thumb side")

    frames: Dict[str, np.ndarray] = {}
    for name, z in zip(names, (n, -n, lat)):
        right = _unit(np.cross(up, z))
        frames[name] = np.stack([right, up, z], axis=0)
    return frames


def contact_error_categories(pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    """Per-vertex category: 0 = TN, 1 = TP, 2 = FP, 3 = FN."""
    p = np.asarray(pred_bin).astype(bool)
    g = np.asarray(gt_bin).astype(bool)
    cat = np.zeros(p.shape, dtype=np.int64)
    cat[p & g] = 1
    cat[p & ~g] = 2
    cat[~p & g] = 3
    return cat


def face_values_mean(values: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)[faces].mean(axis=1)


def face_categories_majority(cats: np.ndarray, faces: np.ndarray, n_cats: int = 4) -> np.ndarray:
    """Majority vote over each triangle's 3 vertices (ties -> highest-priority non-TN class)."""
    fc = np.asarray(cats)[faces]  # (F, 3)
    counts = np.stack([(fc == c).sum(axis=1) for c in range(n_cats)], axis=1).astype(np.float64)
    counts[:, 1:] += 1e-3 * np.arange(1, n_cats)[None, :]  # tie-break: FN > FP > TP > TN
    return counts.argmax(axis=1)


def render_mesh_panel(
    ax: plt.Axes,
    verts: np.ndarray,
    faces: np.ndarray,
    face_rgb: np.ndarray,
    R: np.ndarray,
    center: Optional[np.ndarray] = None,
    half_extent: Optional[float] = None,
    ambient: float = 0.45,
) -> None:
    """Orthographic, Lambert-shaded, depth-sorted rendering of a triangle mesh into a 2D axis."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    c = v.mean(axis=0) if center is None else np.asarray(center, dtype=np.float64)
    vv = (v - c) @ np.asarray(R, dtype=np.float64).T  # (V, 3): x right, y up, z towards viewer
    tri = vv[f]  # (F, 3, 3)

    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    # Make normals point outwards regardless of the mesh winding (signed volume > 0 <=> outward)
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        normals = -normals
    normals /= np.clip(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12, None)
    shade = ambient + (1.0 - ambient) * np.clip(normals[:, 2], 0.0, 1.0)
    cols = np.clip(np.asarray(face_rgb, dtype=np.float64) * shade[:, None], 0.0, 1.0)

    visible = normals[:, 2] > 0.0  # back-face culling (no see-through seams)
    order = np.where(visible)[0][np.argsort(tri[visible][:, :, 2].mean(axis=1))]  # far -> near
    polys = tri[order][:, :, :2]
    pc = PolyCollection(polys, facecolors=cols[order], edgecolors=cols[order], linewidths=0.15, antialiaseds=True)
    ax.add_collection(pc)

    ext = float(half_extent) if half_extent is not None else float(np.abs(vv[:, :2]).max()) * 1.05
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_aspect("equal")
    ax.axis("off")


# ==============================================================================
# Figure 5 composer
# ==============================================================================

def plot_contact_figure(
    verts: np.ndarray,
    faces: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    pred_probs: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    joints: Optional[np.ndarray] = None,
    is_left: bool = False,
    rgb_crop: Optional[np.ndarray] = None,
    title: str = "",
    save_path: Path | str | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compose a Figure 5 panel: rows = {GT, Pred heatmap, Error map}, columns = 3 views (+ RGB)."""
    if gt_mask is None and pred_probs is None:
        raise ValueError("Provide at least one of `gt_mask` or `pred_probs`.")
    n_v = verts.shape[0]
    for name, arr in (("gt_mask", gt_mask), ("pred_probs", pred_probs)):
        if arr is not None and np.asarray(arr).reshape(-1).shape[0] != n_v:
            raise ValueError(f"{name} has {np.asarray(arr).size} values but mesh has {n_v} vertices")

    frames = compute_view_frames(joints, is_left=is_left)
    rows: List[Tuple[str, np.ndarray]] = []
    if gt_mask is not None:
        g = (np.asarray(gt_mask).reshape(-1) > 0.5).astype(np.float64)
        fv = face_values_mean(g, faces)[:, None]
        rows.append((f"Ground truth\n({int(g.sum())} / {n_v} verts)", BASE_GRAY * (1 - fv) + CONTACT_RGB * fv))
    if pred_probs is not None:
        p = np.clip(np.asarray(pred_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
        cmap = plt.get_cmap(HEATMAP_CMAP)
        fv = face_values_mean(p, faces)
        heat = np.asarray(cmap(0.15 + 0.85 * fv))[:, :3]
        w = np.clip(fv / 0.15, 0.0, 1.0)[:, None]  # fade near-zero probabilities into the gray base
        rows.append(("Predicted p(contact)", BASE_GRAY * (1 - w) + heat * w))
        if gt_mask is not None:
            cats = contact_error_categories(p >= threshold, np.asarray(gt_mask).reshape(-1) > 0.5)
            fcat = face_categories_majority(cats, faces)
            err_rgb = np.stack([ERROR_COLORS[int(c)] for c in range(4)])[fcat]
            tp, fp, fn = int((cats == 1).sum()), int((cats == 2).sum()), int((cats == 3).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            iou = tp / max(tp + fp + fn, 1)
            rows.append((f"Error @ τ={threshold:.2f}\nF1={f1:.2f}  IoU={iou:.2f}", err_rgb))

    with_rgb = rgb_crop is not None
    n_cols = len(frames) + int(with_rgb)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(2.6 * n_cols, 2.6 * len(rows)), squeeze=False)

    center = verts.mean(axis=0)
    half_ext = max(
        float(np.abs((verts - center) @ R.T)[:, :2].max()) for R in frames.values()
    ) * 1.05

    for r, (row_label, face_rgb) in enumerate(rows):
        if with_rgb:
            ax = axes[r, 0]
            if r == 0:
                ax.imshow(rgb_crop)
                ax.set_title("RGB crop", fontsize=9)
            ax.axis("off")
        for c, (view_name, R) in enumerate(frames.items()):
            ax = axes[r, c + int(with_rgb)]
            render_mesh_panel(ax, verts, faces, face_rgb, R, center=center, half_extent=half_ext)
            if r == 0:
                ax.set_title(view_name, fontsize=9)
        first_mesh_ax = axes[r, int(with_rgb)]
        first_mesh_ax.text(-0.04, 0.5, row_label, transform=first_mesh_ax.transAxes, rotation=90,
                           ha="right", va="center", fontsize=8.5)

    if pred_probs is not None:
        sm = plt.cm.ScalarMappable(cmap=HEATMAP_CMAP, norm=plt.Normalize(0, 1))
        heat_row = 1 if gt_mask is not None else 0
        cb = fig.colorbar(sm, ax=list(axes[heat_row, int(with_rgb):]), fraction=0.025, pad=0.01)
        cb.set_label("p(contact)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        if gt_mask is not None:
            handles = [Patch(color=ERROR_COLORS[k], label=ERROR_LABELS[k]) for k in (1, 2, 3, 0)]
            axes[-1, -1].legend(handles=handles, loc="lower right", fontsize=7, frameon=False, ncol=2)

    if title:
        fig.suptitle(title, fontsize=10)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=dpi, bbox_inches="tight")
    return fig


# ==============================================================================
# Data helpers
# ==============================================================================

def make_synthetic_hand_mesh(n_lat: int = 20, n_lon: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Closed ellipsoid 'palm-like' mesh for demos/tests (no MANO needed)."""
    verts = [np.array([0.0, 0.0, 1.0])]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for k in range(n_lon):
            ph = 2 * np.pi * k / n_lon
            verts.append(np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))
    verts.append(np.array([0.0, 0.0, -1.0]))
    v = np.stack(verts) * np.array([0.04, 0.09, 0.02])
    faces = []
    for k in range(n_lon):
        faces.append([0, 1 + k, 1 + (k + 1) % n_lon])
    for i in range(n_lat - 2):
        a0, b0 = 1 + i * n_lon, 1 + (i + 1) * n_lon
        for k in range(n_lon):
            k1 = (k + 1) % n_lon
            faces.append([a0 + k, b0 + k, b0 + k1])
            faces.append([a0 + k, b0 + k1, a0 + k1])
    last = len(verts) - 1
    base = 1 + (n_lat - 2) * n_lon
    for k in range(n_lon):
        faces.append([base + k, last, base + (k + 1) % n_lon])
    return v.astype(np.float32), np.asarray(faces, dtype=np.int32)


def denormalize_crop(image_chw: np.ndarray) -> np.ndarray:
    img = np.transpose(np.asarray(image_chw, dtype=np.float64), (1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def per_frame_f1(probs: np.ndarray, gt: np.ndarray, threshold: float) -> np.ndarray:
    p = probs >= threshold
    g = gt > 0.5
    tp = (p & g).sum(1)
    fp = (p & ~g).sum(1)
    fn = (~p & g).sum(1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def select_frames(scores: np.ndarray, num: int, strategy: str, seed: int = 0) -> np.ndarray:
    """Indices into `scores` (per-frame F1): best / worst / random / spread (quantiles: successes + failures)."""
    n = len(scores)
    num = min(num, n)
    order = np.argsort(-scores)
    if strategy == "best":
        return order[:num]
    if strategy == "worst":
        return order[::-1][:num]
    if strategy == "random":
        return np.random.default_rng(seed).choice(n, size=num, replace=False)
    if strategy == "spread":
        return order[np.unique(np.linspace(0, n - 1, num).round().astype(int))]
    raise ValueError(f"Unknown selection strategy '{strategy}'")


def load_frame_geometry(sample: Mapping, mano_layer, canonical_pose: bool = True):
    """MANO verts/joints/faces for a `DexYCBHOIDataset` sample (global orient + transl zeroed if canonical)."""
    pose_m = np.concatenate([np.asarray(sample["mano_pose"]), np.asarray(sample["mano_trans"])]).astype(np.float32)
    if canonical_pose:
        pose_m[:3] = 0.0
        pose_m[48:51] = 0.0
    side = "left" if int(sample["is_left_hand"]) == 1 else "right"
    verts, joints = mano_layer.forward_dexycb_pose(pose_m, np.asarray(sample["mano_betas"]), side=side)
    return verts, joints, mano_layer.get_faces(side), side == "left"


def _build_dataset(cfg, split: str, index_path: str | None, contact_maps_path: str | None):
    from data.dexycb_dataset import DexYCBHOIDataset
    from eval import resolve_contact_maps_path, resolve_index_path

    idx = resolve_index_path(cfg, explicit_path=index_path)
    cm = resolve_contact_maps_path(cfg, explicit_path=contact_maps_path, index_path=idx)
    if cm is None:
        raise FileNotFoundError("contact_maps.npz not found (pass --contact-maps-path).")
    paths, ds_cfg = cfg["resolved_paths"], cfg["dataset"]
    return DexYCBHOIDataset(
        index_path=idx, split=split, dexycb_dir=paths["dexycb_dir"], calibration_dir=paths["calibration_dir"],
        crop_size=int(ds_cfg.get("crop_size", 256)), canonical_right_hand=False, aug_cfg=None,
        contact_maps_path=cm,
    )


# ==============================================================================
# CLI
# ==============================================================================

def run_demo(out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    verts, faces = make_synthetic_hand_mesh()
    rng = np.random.default_rng(0)
    d = np.linalg.norm(verts - verts[np.argmax(verts[:, 2])], axis=1)
    gt = (d < 0.03).astype(np.float32)
    pred = np.clip(np.exp(-((d / 0.035) ** 2)) + 0.08 * rng.standard_normal(len(d)), 0, 1)
    dst = out_dir / f"fig5_demo.{fmt}"
    fig = plot_contact_figure(verts, faces, gt, pred, threshold=0.5, title="Synthetic demo", save_path=dst, dpi=dpi)
    plt.close(fig)
    return [dst]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Render Figure 5 contact maps (Pred vs GT) on the MANO mesh.")
    ap.add_argument("--mode", choices=["demo", "gt", "preds"], default="demo")
    ap.add_argument("--config", default="configs/contact_net.yaml")
    ap.add_argument("--profile", default="cpu_debug")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--index-path", default=None)
    ap.add_argument("--contact-maps-path", default=None)
    ap.add_argument("--preds", default=None, help="`.npz` from eval.py --task contact --save-preds")
    ap.add_argument("--threshold", type=float, default=None, help="tau (default: value stored in --preds, else 0.5)")
    ap.add_argument("--num-frames", type=int, default=6)
    ap.add_argument("--select", choices=["best", "worst", "random", "spread"], default="spread")
    ap.add_argument("--camera-pose", action="store_true", help="Keep camera-space global orientation (default canonical).")
    ap.add_argument("--no-rgb", action="store_true")
    ap.add_argument("--out-dir", default="outputs/fig5")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--format", choices=["png", "pdf"], default="png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "demo":
        for p in run_demo(out_dir, args.dpi, args.format):
            print(f"[fig5] saved {p}")
        return

    from utils.config import load_config
    from utils.mano_utils import DexYCBManoLayer

    cfg = load_config(args.config, profile=args.profile)
    dataset = _build_dataset(cfg, args.split, args.index_path, args.contact_maps_path)
    mano = DexYCBManoLayer(cfg["resolved_paths"]["mano_dir"], device="cpu")
    rowid_to_idx = {int(r): i for i, r in enumerate(dataset.records["row_id"].tolist())}

    if args.mode == "preds":
        if not args.preds:
            raise ValueError("--mode preds requires --preds <path.npz>")
        bundle = np.load(args.preds)
        probs = bundle["pred_contact_probs"].astype(np.float32)
        gts = bundle["gt_contact_masks"].astype(np.float32)
        row_ids = bundle["row_ids"].astype(np.int64)
        tau = float(args.threshold if args.threshold is not None else bundle.get("threshold", np.array([0.5]))[0])
        chosen = select_frames(per_frame_f1(probs, gts, tau), args.num_frames, args.select, seed=args.seed)
        items = [(int(row_ids[i]), probs[i], gts[i]) for i in chosen]
    else:
        tau = float(args.threshold if args.threshold is not None else 0.5)
        rng = np.random.default_rng(args.seed)
        picks = rng.choice(len(dataset), size=min(args.num_frames, len(dataset)), replace=False)
        items = [(int(dataset.records.iloc[int(i)]["row_id"]), None, None) for i in picks]

    for row_id, prob, gt in items:
        if row_id not in rowid_to_idx:
            print(f"[fig5] row_id {row_id} not in split '{args.split}', skipping")
            continue
        sample = dataset[rowid_to_idx[row_id]]
        verts, joints, faces, is_left = load_frame_geometry(sample, mano, canonical_pose=not args.camera_pose)
        gt_mask = gt if gt is not None else sample["contact_mask"].numpy()
        rec = dataset.records.iloc[rowid_to_idx[row_id]]
        title = f"{rec.get('seq_name', rec.get('sequence', ''))} | cam {rec['serial']} | row {row_id} | {'L' if is_left else 'R'} hand"
        dst = out_dir / f"fig5_{args.mode}_{args.split}_row{row_id}.{args.format}"
        fig = plot_contact_figure(
            verts, faces, gt_mask=gt_mask, pred_probs=prob, threshold=tau, joints=joints, is_left=is_left,
            rgb_crop=None if args.no_rgb else denormalize_crop(sample["image"].numpy()),
            title=title, save_path=dst, dpi=args.dpi,
        )
        plt.close(fig)
        print(f"[fig5] saved {dst}")


if __name__ == "__main__":
    main()
