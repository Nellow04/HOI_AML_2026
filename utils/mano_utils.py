"""MANO parametric hand model wrapper aligned with DexYCB's 51D PCA pose format.

Uses `smplx` with a built-in zero-dependency chumpy-free unpickler so official MPI
`MANO_RIGHT.pkl` / `MANO_LEFT.pkl` load cleanly on Python 3.10-3.13 and NumPy 1.26-2.x
without installing legacy `chumpy`.
"""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

# Mapping from smplx native 16 MANO joints (0=wrist, 1-3=index, 4-6=middle,
# 7-9=pinky, 10-12=ring, 13-15=thumb) + 5 appended fingertip vertices
# (indices 16=thumb_tip, 17=index_tip, 18=middle_tip, 19=ring_tip, 20=pinky_tip)
# into DexYCB / OpenPose 21-joint order:
#   0: wrist
#   1-4: thumb (CMC, MCP, IP, tip)
#   5-8: index (MCP, PIP, DIP, tip)
#   9-12: middle (MCP, PIP, DIP, tip)
#   13-16: ring (MCP, PIP, DIP, tip)
#   17-20: pinky (MCP, PIP, DIP, tip)
SMPLX16_PLUS_5TIPS_TO_DEXYCB21: list[int] = [
    0,
    13, 14, 15, 16,
    1, 2, 3, 17,
    4, 5, 6, 18,
    10, 11, 12, 19,
    7, 8, 9, 20,
]

# Standard manopth / DexYCB fingertip vertex indices on the 778-vertex MANO mesh
# [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
DEXYCB_FINGERTIP_VERT_INDICES: list[int] = [745, 317, 444, 556, 673]


# ==============================================================================
# Zero-Dependency Chumpy-Free Unpickler (Python 3.12 / 3.13 + NumPy 2.x Safe)
# ==============================================================================

class _ChumpyStub:
    """Placeholder class capturing legacy `chumpy.*` object state during unpickling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _ChumpyFreeUnpickler(pickle.Unpickler):
    """Unpickler that intercepts missing `chumpy.*` classes without importing `chumpy`."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "chumpy" or module.startswith("chumpy."):
            return _ChumpyStub
        return super().find_class(module, name)


def _unwrap_chumpy_obj(obj: Any) -> Any:
    """Recursively convert `_ChumpyStub` instances into plain NumPy arrays."""
    if isinstance(obj, _ChumpyStub):
        state = obj.__dict__
        # chumpy.ch.Ch stores its raw ndarray in `x` (or `r` / `_x`)
        for attr in ("x", "r", "_x"):
            if attr in state:
                val = _unwrap_chumpy_obj(state[attr])
                if isinstance(val, np.ndarray):
                    return np.array(val)
        # chumpy.reordering.Select / Reshape / Transpose store `a` (+ `idxs`, `preferred_shape`, `axes`)
        if "a" in state:
            base = _unwrap_chumpy_obj(state["a"])
            if isinstance(base, np.ndarray):
                res = np.array(base)
                if "idxs" in state and state["idxs"] is not None:
                    idxs = np.asarray(state["idxs"])
                    res = np.array(res.ravel()[idxs])
                if "axes" in state and state["axes"] is not None:
                    res = np.transpose(res, axes=state["axes"])
                for shape_key in ("preferred_shape", "newshape", "shape"):
                    target_shape = state.get(shape_key)
                    if target_shape is not None:
                        res = res.reshape(tuple(int(d) for d in target_shape))
                        break
                return np.array(res)
        # Fallback if pickled via __reduce__ positional args
        for arg in state.get("_args", ()):
            val = _unwrap_chumpy_obj(arg)
            if isinstance(val, np.ndarray):
                return np.array(val)
        return None

    if isinstance(obj, dict):
        cleaned: Dict[Any, Any] = {}
        for k, v in obj.items():
            key = k.decode("latin1") if isinstance(k, bytes) else k
            val = _unwrap_chumpy_obj(v)
            if val is not None:
                cleaned[key] = val
        return cleaned

    if isinstance(obj, list):
        return [_unwrap_chumpy_obj(v) for v in obj]

    if isinstance(obj, tuple):
        return tuple(_unwrap_chumpy_obj(v) for v in obj)

    return obj


def ensure_chumpy_free_mano_pkl(pkl_path: Path | str, cache_dir: Path | str | None = None) -> Path:
    """Load an MPI MANO `.pkl` without `chumpy` and write a pure-NumPy `.pkl` cache for `smplx`.

    Works across Python 3.10-3.13 and NumPy 1.26-2.x.
    """
    src = Path(pkl_path)
    out_dir = Path(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "hoi_mano_clean_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / src.name

    # Reuse cached clean file only if newer than source AND passes shape validation
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime and dst.stat().st_size > 0:
        try:
            with dst.open("rb") as f:
                cached = pickle.load(f)
            if (
                isinstance(cached, dict)
                and isinstance(cached.get("v_template"), np.ndarray)
                and cached["v_template"].ndim == 2
                and isinstance(cached.get("shapedirs"), np.ndarray)
                and cached["shapedirs"].ndim == 3
            ):
                return dst
        except Exception:
            pass

    with src.open("rb") as f:
        raw_data = _ChumpyFreeUnpickler(f, encoding="latin1").load()

    clean_data = _unwrap_chumpy_obj(raw_data)
    if (
        not isinstance(clean_data, dict)
        or "v_template" not in clean_data
        or "shapedirs" not in clean_data
        or np.asarray(clean_data["shapedirs"]).ndim != 3
    ):
        raise RuntimeError(
            f"Unexpected MANO pickle structure in {src}: "
            f"v_template={getattr(clean_data.get('v_template'), 'shape', None) if isinstance(clean_data, dict) else None}, "
            f"shapedirs={getattr(clean_data.get('shapedirs'), 'shape', None) if isinstance(clean_data, dict) else None}"
        )

    with dst.open("wb") as f:
        pickle.dump(clean_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return dst


# ==============================================================================
# DexYCB MANO Layer Wrapper
# ==============================================================================

def load_subject_betas(calibration_dir: Path, mano_calib_name: str) -> np.ndarray:
    """Load the 10-dimensional calibrated MANO shape vector `betas` for a DexYCB subject."""
    import yaml

    yml_path = calibration_dir / f"mano_{mano_calib_name}" / "mano.yml"
    if not yml_path.exists():
        raise FileNotFoundError(f"MANO calibration file not found: {yml_path}")
    with yml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return np.asarray(data["betas"], dtype=np.float32).reshape(10)


class DexYCBManoLayer:
    """Thin wrapper around smplx.MANO for right & left hands matching DexYCB ground truth."""

    def __init__(
        self,
        mano_dir: Path | str,
        device: torch.device | str = "cpu",
        fingertip_indices: list[int] | None = None,
    ) -> None:
        import smplx

        self.mano_dir = Path(mano_dir)
        self.device = torch.device(device)
        self.fingertip_indices = fingertip_indices or list(DEXYCB_FINGERTIP_VERT_INDICES)

        self.layers: Dict[str, torch.nn.Module] = {}
        self.hand_components: Dict[str, torch.Tensor] = {}
        for side, fname, is_rhand in [
            ("right", "MANO_RIGHT.pkl", True),
            ("left", "MANO_LEFT.pkl", False),
        ]:
            pkl_path = self.mano_dir / fname
            if not pkl_path.exists():
                raise FileNotFoundError(
                    f"Missing {fname} in {self.mano_dir}. Register free at https://mano.is.tue.mpg.de/ "
                    "and place MANO_RIGHT.pkl and MANO_LEFT.pkl in dataset/mano/."
                )
            clean_pkl = ensure_chumpy_free_mano_pkl(pkl_path)
            with clean_pkl.open("rb") as f:
                clean_data = pickle.load(f)
            # Load the 45x45 PCA basis explicitly: smplx silently disables `use_pca`
            # whenever `num_pca_comps == 45`, which breaks DexYCB's 45-PCA `pose_m`!
            comps = np.asarray(clean_data["hands_components"], dtype=np.float32)[:45]
            self.hand_components[side] = torch.from_numpy(comps).to(self.device)

            layer = smplx.create(
                model_path=str(clean_pkl),
                model_type="mano",
                is_rhand=is_rhand,
                use_pca=False,
                flat_hand_mean=False,
            ).to(self.device)
            layer.eval()
            for p in layer.parameters():
                p.requires_grad_(False)
            self.layers[side] = layer

    def get_faces(self, side: str = "right") -> np.ndarray:
        """Return triangle faces (1538, 3) int32 for the MANO mesh."""
        return np.asarray(self.layers[side].faces, dtype=np.int32)

    @torch.no_grad()
    def forward_dexycb_pose(
        self,
        pose_m: np.ndarray | torch.Tensor,
        betas: np.ndarray | torch.Tensor,
        side: str = "right",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Reconstruct 3D MANO mesh vertices (B, 778, 3) and 21 joints (B, 21, 3) in camera meters.

        Args:
            pose_m: (..., 51) DexYCB MANO pose [global_orient(3), hand_pca(45), transl(3)].
            betas:  (..., 10) Subject shape parameters from calibration/mano_*/mano.yml.
            side:   'right' or 'left'.
        """
        single = False
        if isinstance(pose_m, np.ndarray):
            pose_t = torch.from_numpy(pose_m.astype(np.float32)).to(self.device)
        else:
            pose_t = pose_m.to(device=self.device, dtype=torch.float32)

        if pose_t.ndim == 1:
            pose_t = pose_t.unsqueeze(0)
            single = True

        batch_size = pose_t.shape[0]
        if isinstance(betas, np.ndarray):
            betas_t = torch.from_numpy(betas.astype(np.float32)).to(self.device)
        else:
            betas_t = betas.to(device=self.device, dtype=torch.float32)
        if betas_t.ndim == 1:
            betas_t = betas_t.unsqueeze(0).expand(batch_size, -1)

        global_orient = pose_t[:, :3]
        hand_pca = pose_t[:, 3:48]
        transl = pose_t[:, 48:51]

        # Explicitly project DexYCB's 45 PCA coefficients to 45 full axis-angle rotations
        hand_pose_aa = torch.matmul(hand_pca, self.hand_components[side])

        out = self.layers[side](
            global_orient=global_orient,
            hand_pose=hand_pose_aa,
            betas=betas_t,
            transl=transl,
        )
        verts = out.vertices  # (B, 778, 3)
        joints_16 = out.joints[:, :16, :]  # (B, 16, 3)
        tips_5 = verts[:, self.fingertip_indices, :]  # (B, 5, 3)
        joints_21_raw = torch.cat([joints_16, tips_5], dim=1)
        joints_21 = joints_21_raw[:, SMPLX16_PLUS_5TIPS_TO_DEXYCB21, :]

        verts_np = verts.detach().cpu().numpy().astype(np.float32)
        joints_np = joints_21.detach().cpu().numpy().astype(np.float32)
        if single:
            return verts_np[0], joints_np[0]
        return verts_np, joints_np

    def verify_against_gt(
        self,
        pose_m: np.ndarray,
        betas: np.ndarray,
        side: str,
        gt_joint_3d: np.ndarray,
    ) -> dict[str, float]:
        """Compare reconstructed 21 joints against DexYCB `joint_3d` (error reported in mm)."""
        _, pred_j = self.forward_dexycb_pose(pose_m.reshape(-1), betas, side=side)
        gt_j = np.asarray(gt_joint_3d, dtype=np.float32).reshape(21, 3)
        per_joint_mm = np.linalg.norm(pred_j - gt_j, axis=-1) * 1000.0
        return {
            "mean_error_mm": float(per_joint_mm.mean()),
            "max_error_mm": float(per_joint_mm.max()),
            "wrist_error_mm": float(per_joint_mm[0]),
            "tips_mean_error_mm": float(per_joint_mm[[4, 8, 12, 16, 20]].mean()),
        }
