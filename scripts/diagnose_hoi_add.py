"""Part 3 Diagnostic Script: Decompose HOI Validation ADD, Translation, Rotation & PD Errors.

Runs strictly on the Validation split (`--split val`, Lab 4 hygiene) against any
saved `HOINet` checkpoint (`hoi_mvp.pth`, `hoi_best.pth`, `hoi_dinov2.pth`, etc.),
automatically rebuilding the exact model architecture from `ckpt["model_cfg"]`.

Produces:
  1. All 10 official Table 2 metrics vs. Baseline targets (PASS / FAIL per metric)
  2. Exact ADD decomposition:
     - Full ADD vs. ADD-S (symmetric-aware on YCB_SYMMETRIC_IDS)
     - Pure Translation error (`||t_pred - t_gt||`, `|dx|, |dy|, |dz|`, signed bias)
     - Pure Rotation error (`ADD_rot_only` with GT translation + geodesic angle deg)
     - Relative Hand->Object offset error vs. inherited hand wrist depth error
  3. Per-YCB-object breakdown (all 10 Val objects sorted by worst ADD, marking [SYM])
  4. Right vs. Left hand & per-camera breakdown
  5. Optional `.json` diagnostics report & `.npz` predictions for `scripts/render_qualitative.py`

Usage (Colab T4 — ~20s with --cached-features-dir, ~90s end-to-end):
    python scripts/diagnose_hoi_add.py \
        --checkpoint /content/drive/MyDrive/HOI_AML_2026/checkpoints/hoi_best.pth \
        --config configs/hoi_improved.yaml \
        --profile colab_t4 \
        --cached-features-dir /content/drive/MyDrive/HOI_AML_2026/preprocessed/vit_features \
        --save-json /content/drive/MyDrive/HOI_AML_2026/figures/hoi_v2_val_diagnosis.json \
        --save-preds /content/drive/MyDrive/HOI_AML_2026/figures/hoi_v2_val_preds.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import (
    TABLE2_BASELINE_ROW,
    _extract_state_dict,
    _hoi_cfg_from_checkpoint,
    _HOI_FROZEN_CKPT_PREFIXES,
    reconstruct_gt_hand_batch,
    resolve_index_path,
)
from utils.geometry import YCB_CLASSES, YCB_SYMMETRIC_IDS, quat_to_rotmat_np
from utils.metrics import (
    HOIMetricAccumulator,
    compute_add,
)


def _compute_pd_max_and_mean(
    hand_verts_m: np.ndarray,
    obj_mesh: Any,
    obj_R: np.ndarray,
    obj_t_m: np.ndarray,
) -> Tuple[float, float]:
    """Exact AABB-filtered `contains -> closest_point` returning `(pd_max_mm, pd_mean_mm)`."""
    import trimesh

    hv_m = np.asarray(hand_verts_m, dtype=np.float64)
    ot_m = np.asarray(obj_t_m, dtype=np.float64).reshape(1, 3)
    oR = np.asarray(obj_R, dtype=np.float64)
    hv_obj = (hv_m - ot_m) @ oR

    bounds = getattr(obj_mesh, "bounds", None)
    if bounds is not None:
        bmin = np.asarray(bounds[0], dtype=np.float64) - 1e-6
        bmax = np.asarray(bounds[1], dtype=np.float64) + 1e-6
        in_aabb = np.all((hv_obj >= bmin) & (hv_obj <= bmax), axis=-1)
        if not np.any(in_aabb):
            return 0.0, 0.0
        hv_obj = hv_obj[in_aabb]

    if hasattr(obj_mesh, "contains"):
        inside = np.asarray(obj_mesh.contains(hv_obj), dtype=np.bool_)
        if not np.any(inside):
            return 0.0, 0.0
        _, dists_m, _ = trimesh.proximity.closest_point(obj_mesh, hv_obj[inside])
        penetrating_mm = np.asarray(dists_m, dtype=np.float64) * 1000.0
        penetrating_mm = penetrating_mm[penetrating_mm > 0.0]
    else:
        signed_dists_m = trimesh.proximity.signed_distance(obj_mesh, hv_obj)
        penetrating_mm = signed_dists_m[signed_dists_m > 0.0] * 1000.0

    if penetrating_mm.size == 0:
        return 0.0, 0.0
    return float(penetrating_mm.max()), float(penetrating_mm.mean())


# ==============================================================================
# Pure Math Helpers (Unit-Testable)
# ==============================================================================

def geodesic_angle_deg(pred_R: np.ndarray, gt_R: np.ndarray) -> float:
    """Geodesic SO(3) rotation error in degrees between two (3, 3) rotation matrices."""
    rel = np.asarray(pred_R, dtype=np.float64).T @ np.asarray(gt_R, dtype=np.float64)
    cos_val = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def decompose_add_sample(
    pred_R: np.ndarray,
    pred_t_m: np.ndarray,
    gt_R: np.ndarray,
    gt_t_m: np.ndarray,
    pred_wrist_m: np.ndarray,
    gt_wrist_m: np.ndarray,
    model_points_m: np.ndarray,
    is_symmetric: bool = False,
) -> Dict[str, float]:
    """Decompose single-frame ADD (mm) into translation, rotation, relative offset, and symmetry."""
    pR = np.asarray(pred_R, dtype=np.float64)
    gR = np.asarray(gt_R, dtype=np.float64)
    pt = np.asarray(pred_t_m, dtype=np.float64).reshape(3)
    gt = np.asarray(gt_t_m, dtype=np.float64).reshape(3)
    pw = np.asarray(pred_wrist_m, dtype=np.float64).reshape(3)
    gw = np.asarray(gt_wrist_m, dtype=np.float64).reshape(3)
    pts = np.asarray(model_points_m, dtype=np.float64)

    add_full = compute_add(pR, pt, gR, gt, pts, symmetric=False, m_to_mm=True)
    add_sym_all = compute_add(pR, pt, gR, gt, pts, symmetric=True, m_to_mm=True)
    add_s_mixed = add_sym_all if is_symmetric else add_full

    # Pure translation (substituting GT rotation) & pure rotation (substituting GT translation)
    diff_t_mm = (pt - gt) * 1000.0
    trans_err_mm = float(np.linalg.norm(diff_t_mm))
    add_rot_only = compute_add(pR, gt, gR, gt, pts, symmetric=False, m_to_mm=True)
    add_rot_only_sym = (
        compute_add(pR, gt, gR, gt, pts, symmetric=True, m_to_mm=True) if is_symmetric else add_rot_only
    )

    # Hand-to-object relative offset error vs. inherited hand global wrist error
    pred_rel_m = pt - pw
    gt_rel_m = gt - gw
    diff_rel_mm = (pred_rel_m - gt_rel_m) * 1000.0
    rel_trans_err_mm = float(np.linalg.norm(diff_rel_mm))

    wrist_diff_mm = (pw - gw) * 1000.0
    wrist_err_mm = float(np.linalg.norm(wrist_diff_mm))

    # Counterfactual ADD if the hand wrist global position were exact (isolates object head quality)
    obj_t_with_gt_wrist = gw + pred_rel_m
    add_with_gt_wrist = compute_add(pR, obj_t_with_gt_wrist, gR, gt, pts, symmetric=False, m_to_mm=True)

    rot_deg = geodesic_angle_deg(pR, gR)

    return {
        "add": float(add_full),
        "add_s": float(add_s_mixed),
        "add_s_all": float(add_sym_all),
        "trans_err": float(trans_err_mm),
        "trans_dx": float(diff_t_mm[0]),
        "trans_dy": float(diff_t_mm[1]),
        "trans_dz": float(diff_t_mm[2]),
        "trans_abs_dx": float(abs(diff_t_mm[0])),
        "trans_abs_dy": float(abs(diff_t_mm[1])),
        "trans_abs_dz": float(abs(diff_t_mm[2])),
        "rel_trans_err": float(rel_trans_err_mm),
        "rel_abs_dx": float(abs(diff_rel_mm[0])),
        "rel_abs_dy": float(abs(diff_rel_mm[1])),
        "rel_abs_dz": float(abs(diff_rel_mm[2])),
        "wrist_err": float(wrist_err_mm),
        "wrist_abs_dz": float(abs(wrist_diff_mm[2])),
        "add_rot_only": float(add_rot_only),
        "add_rot_only_sym": float(add_rot_only_sym),
        "add_with_gt_wrist": float(add_with_gt_wrist),
        "rot_deg": float(rot_deg),
    }


def _group_stats(records: List[Dict[str, Any]]) -> Dict[str, float]:
    def _mean(key: str) -> float:
        vals = [float(r[key]) for r in records if key in r and not math.isnan(float(r[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    rot_vals = np.array([float(r["rot_deg"]) for r in records], dtype=np.float64) if records else np.array([])
    pd_vals = np.array(
        [float(r["pd"]) for r in records if "pd" in r and not math.isnan(float(r["pd"]))], dtype=np.float64
    )

    out: Dict[str, float] = {
        "n": float(len(records)),
        "mpvpe": _mean("mpvpe"),
        "mpjpe": _mean("mpjpe"),
        "add": _mean("add"),
        "add_s": _mean("add_s"),
        "add_s_all": _mean("add_s_all"),
        "trans_err": _mean("trans_err"),
        "trans_dx": _mean("trans_dx"),
        "trans_dy": _mean("trans_dy"),
        "trans_dz": _mean("trans_dz"),
        "trans_abs_dx": _mean("trans_abs_dx"),
        "trans_abs_dy": _mean("trans_abs_dy"),
        "trans_abs_dz": _mean("trans_abs_dz"),
        "rel_trans_err": _mean("rel_trans_err"),
        "rel_abs_dx": _mean("rel_abs_dx"),
        "rel_abs_dy": _mean("rel_abs_dy"),
        "rel_abs_dz": _mean("rel_abs_dz"),
        "wrist_err": _mean("wrist_err"),
        "wrist_abs_dz": _mean("wrist_abs_dz"),
        "add_rot_only": _mean("add_rot_only"),
        "add_rot_only_sym": _mean("add_rot_only_sym"),
        "add_with_gt_wrist": _mean("add_with_gt_wrist"),
        "rot_deg_mean": float(rot_vals.mean()) if rot_vals.size else float("nan"),
        "rot_deg_median": float(np.median(rot_vals)) if rot_vals.size else float("nan"),
        "rot_deg_p90": float(np.percentile(rot_vals, 90)) if rot_vals.size else float("nan"),
        "rot_gt45_pct": float((rot_vals > 45.0).mean() * 100.0) if rot_vals.size else float("nan"),
        "rot_gt90_pct": float((rot_vals > 90.0).mean() * 100.0) if rot_vals.size else float("nan"),
        "rot_gt135_pct": float((rot_vals > 135.0).mean() * 100.0) if rot_vals.size else float("nan"),
        "pd": float(pd_vals.mean()) if pd_vals.size else float("nan"),
        "pd_mean_verts": _mean("pd_mean"),
        "pd_nonzero_pct": float((pd_vals > 0.0).mean() * 100.0) if pd_vals.size else float("nan"),
        "pd_p90": float(np.percentile(pd_vals, 90)) if pd_vals.size else float("nan"),
    }
    return out


def summarize_diagnostics(
    table2_summary: Mapping[str, float],
    records: List[Dict[str, Any]],
    object_diameters_mm: Optional[Mapping[int, float]] = None,
) -> Dict[str, Any]:
    """Aggregate global, per-object, right/left, and per-camera diagnostic statistics."""
    overall = _group_stats(records)

    # Per YCB object
    by_obj: Dict[int, List[Dict[str, Any]]] = {}
    for r in records:
        by_obj.setdefault(int(r["obj_id"]), []).append(r)

    per_object: List[Dict[str, Any]] = []
    for ycb_id, recs in by_obj.items():
        st = _group_stats(recs)
        per_object.append(
            {
                "ycb_id": ycb_id,
                "name": YCB_CLASSES.get(ycb_id, f"ycb_{ycb_id:02d}"),
                "symmetric": ycb_id in YCB_SYMMETRIC_IDS,
                "diameter_mm": float(object_diameters_mm.get(ycb_id, float("nan"))) if object_diameters_mm else float("nan"),
                **st,
            }
        )
    per_object.sort(key=lambda row: row["add"], reverse=True)

    # Right vs Left hand
    per_side: Dict[str, Dict[str, float]] = {}
    for side_label, flag in (("right", 0), ("left", 1)):
        recs = [r for r in records if int(r["is_left_hand"]) == flag]
        if recs:
            per_side[side_label] = _group_stats(recs)

    # Per camera serial (when available)
    by_cam: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        cam = r.get("serial")
        if cam:
            by_cam.setdefault(str(cam), []).append(r)
    per_camera: List[Dict[str, Any]] = []
    for serial, recs in sorted(by_cam.items()):
        per_camera.append({"serial": serial, **_group_stats(recs)})
    per_camera.sort(key=lambda row: row["add"], reverse=True)

    # Baseline pass/fail comparison
    higher_is_better = {"AUCV", "AUCJ"}
    baseline_check: Dict[str, Dict[str, Any]] = {}
    for metric in ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ", "ADD", "PD"):
        base_val = float(TABLE2_BASELINE_ROW[metric])
        cur_val = float(table2_summary.get(metric, float("nan")))
        if math.isnan(cur_val):
            passed = None
        elif metric in higher_is_better:
            passed = cur_val > base_val
        else:
            passed = cur_val < base_val
        baseline_check[metric] = {
            "value": cur_val,
            "baseline": base_val,
            "delta": cur_val - base_val if not math.isnan(cur_val) else float("nan"),
            "beats_baseline": passed,
        }

    return {
        "table2": dict(table2_summary),
        "baseline_check": baseline_check,
        "overall": overall,
        "per_object": per_object,
        "per_side": per_side,
        "per_camera": per_camera,
    }


# ==============================================================================
# Pretty Console Reporting
# ==============================================================================

def _fmt(v: float, prec: int = 2, signed: bool = False) -> str:
    if v is None or math.isnan(float(v)):
        return "NA"
    return f"{float(v):+.{prec}f}" if signed else f"{float(v):.{prec}f}"


def print_diagnostic_report(report: Mapping[str, Any], ckpt_label: str) -> None:
    print("\n" + "=" * 98)
    print(f"HOI VALIDATION DIAGNOSTIC REPORT — {ckpt_label}")
    print("=" * 98)

    # 1. Table 2 vs Baseline
    print("\n[1] OFFICIAL TABLE 2 METRICS vs. BASELINE (minimum targets to beat)")
    print(f"{'Metric':<8} {'Model':>10} {'Baseline':>10} {'Delta':>10} {'Status':>10}")
    print("-" * 52)
    bcheck = report["baseline_check"]
    n_pass, n_checked = 0, 0
    for m in ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ", "ADD", "PD"):
        row = bcheck[m]
        status = "SKIPPED" if row["beats_baseline"] is None else ("PASS" if row["beats_baseline"] else "FAIL <<<")
        if row["beats_baseline"] is not None:
            n_checked += 1
            n_pass += int(bool(row["beats_baseline"]))
        print(f"{m:<8} {_fmt(row['value']):>10} {_fmt(row['baseline']):>10} {_fmt(row['delta'], signed=True):>10} {status:>10}")
    print("-" * 52)
    print(f"Scorecard: {n_pass}/{n_checked} metrics beat Baseline.")

    # 2. ADD Decomposition
    ov = report["overall"]
    print("\n[2] ADD & PENETRATION DECOMPOSITION (all distances in mm, angles in deg)")
    print(f"  Full ADD (standard Table 2)      : {_fmt(ov['add'])} mm  (Baseline: 96.90 mm)")
    print(f"  ADD-S (sym on YCB_SYMMETRIC_IDS) : {_fmt(ov['add_s'])} mm  (symmetry gap = {_fmt(ov['add'] - ov['add_s'])} mm)")
    print(f"  ADD-S (all objects)              : {_fmt(ov['add_s_all'])} mm")
    print(f"  --- Pure Translation vs. Pure Rotation ---")
    print(f"  Pure Translation ||t - t*||      : {_fmt(ov['trans_err'])} mm  "
          f"(|dx|={_fmt(ov['trans_abs_dx'])}, |dy|={_fmt(ov['trans_abs_dy'])}, |dz|={_fmt(ov['trans_abs_dz'])} | "
          f"bias dx={_fmt(ov['trans_dx'])}, dy={_fmt(ov['trans_dy'])}, dz={_fmt(ov['trans_dz'])})")
    print(f"  Pure Rotation ADD (using GT t)   : {_fmt(ov['add_rot_only'])} mm  "
          f"(sym-aware: {_fmt(ov['add_rot_only_sym'])} mm)")
    print(f"  Geodesic Rotation Error          : mean={_fmt(ov['rot_deg_mean'], 1)} deg | "
          f"median={_fmt(ov['rot_deg_median'], 1)} deg | p90={_fmt(ov['rot_deg_p90'], 1)} deg | "
          f">45°={_fmt(ov['rot_gt45_pct'], 1)}% | >90°={_fmt(ov['rot_gt90_pct'], 1)}% | >135°={_fmt(ov['rot_gt135_pct'], 1)}%")
    print(f"  --- Hand Depth Inheritance vs. Object Relative Offset ---")
    print(f"  Hand Wrist Global Error          : {_fmt(ov['wrist_err'])} mm  (wrist |dz|={_fmt(ov['wrist_abs_dz'])} mm)")
    print(f"  Relative Offset (t_o - wrist)    : {_fmt(ov['rel_trans_err'])} mm  "
          f"(|dx|={_fmt(ov['rel_abs_dx'])}, |dy|={_fmt(ov['rel_abs_dy'])}, |dz|={_fmt(ov['rel_abs_dz'])})")
    print(f"  Counterfactual ADD w/ GT Wrist   : {_fmt(ov['add_with_gt_wrist'])} mm  "
          f"(hand-depth tax = {_fmt(ov['add'] - ov['add_with_gt_wrist'])} mm)")
    print(f"  --- Physical Plausibility (PD) ---")
    print(f"  PD (mode=max, Table 2)           : {_fmt(ov['pd'])} mm  (Baseline: 2.42 mm) | "
          f"mode=mean={_fmt(ov['pd_mean_verts'])} mm | >0mm={_fmt(ov['pd_nonzero_pct'], 1)}% | p90={_fmt(ov['pd_p90'])} mm")

    # 3. Per-Object Breakdown
    print("\n[3] PER-OBJECT BREAKDOWN ON VALIDATION (sorted by worst ADD)")
    hdr = (
        f"{'Object':<25} {'Sym':>3} {'N':>5} {'Diam':>6} {'MPVPE':>7} "
        f"{'ADD':>7} {'ADD-S':>7} {'Trans':>7} {'RelT':>7} {'RotADD':>7} {'Rot°':>6} {'PD':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for row in report["per_object"]:
        sym_tag = "YES" if row["symmetric"] else "no"
        print(
            f"{row['name']:<25} {sym_tag:>3} {int(row['n']):>5} {_fmt(row['diameter_mm'], 0):>6} "
            f"{_fmt(row['mpvpe']):>7} {_fmt(row['add']):>7} {_fmt(row['add_s']):>7} "
            f"{_fmt(row['trans_err']):>7} {_fmt(row['rel_trans_err']):>7} "
            f"{_fmt(row['add_rot_only']):>7} {_fmt(row['rot_deg_mean'], 1):>6} {_fmt(row['pd']):>6}"
        )

    # 4. Right vs Left
    print("\n[4] RIGHT vs. LEFT HAND BREAKDOWN")
    for side in ("right", "left"):
        if side in report["per_side"]:
            s = report["per_side"][side]
            print(
                f"  {side.upper():<5} (N={int(s['n']):>4}): MPVPE={_fmt(s['mpvpe'])} mm | "
                f"wrist|dz|={_fmt(s['wrist_abs_dz'])} mm | ADD={_fmt(s['add'])} mm | "
                f"Trans={_fmt(s['trans_err'])} mm | RelT={_fmt(s['rel_trans_err'])} mm | "
                f"RotADD={_fmt(s['add_rot_only'])} mm | Rot={_fmt(s['rot_deg_mean'], 1)}° | PD={_fmt(s['pd'])} mm"
            )

    # 5. Per-Camera
    if report["per_camera"]:
        print("\n[5] PER-CAMERA BREAKDOWN (sorted by worst ADD)")
        for cam in report["per_camera"]:
            print(
                f"  cam {cam['serial']} (N={int(cam['n']):>3}): MPVPE={_fmt(cam['mpvpe'])} | "
                f"ADD={_fmt(cam['add'])} | Trans={_fmt(cam['trans_err'])} (|dz|={_fmt(cam['trans_abs_dz'])}) | "
                f"RotADD={_fmt(cam['add_rot_only'])} ({_fmt(cam['rot_deg_mean'], 1)}°) | PD={_fmt(cam['pd'])}"
            )

    # 6. Actionable Bottleneck Diagnosis
    print("\n[6] AUTOMATED BOTTLENECK VERDICT")
    dom = "TRANSLATION" if ov["trans_err"] >= ov["add_rot_only"] else "ROTATION"
    print(f"  -> Primary ADD driver : {dom} (Trans={_fmt(ov['trans_err'])} mm vs. RotOnlyADD={_fmt(ov['add_rot_only'])} mm)")
    sym_gap = ov["add"] - ov["add_s"]
    if sym_gap > 3.0:
        print(f"  -> Symmetry penalty   : +{_fmt(sym_gap)} mm on symmetric YCB objects (switching sym loss to ADD-S helps!)")
    if ov["add"] - ov["add_with_gt_wrist"] > 10.0:
        print(f"  -> Hand-depth tax     : +{_fmt(ov['add'] - ov['add_with_gt_wrist'])} mm inherited from wrist depth error")
    if ov["rel_trans_err"] > 35.0:
        print(f"  -> Relative-offset err: {_fmt(ov['rel_trans_err'])} mm (ObjectHead struggles to locate object center relative to wrist)")
    if ov["rot_gt90_pct"] > 20.0:
        print(f"  -> Severe rot flips   : {_fmt(ov['rot_gt90_pct'], 1)}% of frames have >90° rotation error (need richer spatial object cues / wider crop!)")
    top3 = ", ".join(f"{r['name']} ({_fmt(r['add'])} mm)" for r in report["per_object"][:3])
    print(f"  -> Top-3 worst objects: {top3}")
    print("=" * 98 + "\n")


# ==============================================================================
# Model Loading & Evaluation Loop
# ==============================================================================

def _load_model_for_diagnosis(
    cfg: Dict[str, Any],
    ckpt_path: str,
    device: torch.device,
    use_cached_vit: bool,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    from models.hoi_net import build_hoi_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hoi_cfg = _hoi_cfg_from_checkpoint(cfg, ckpt)
    build_cfg = dict(hoi_cfg)
    if use_cached_vit:
        build_cfg["model"] = dict(hoi_cfg.get("model", {}), backbone_type="cached_only")

    need_mano = bool(hoi_cfg.get("model", {}).get("use_phys_proj", False))
    model = build_hoi_model(build_cfg, device=device, attach_mano=need_mano)
    incomp = model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    if incomp.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in {ckpt_path}: {incomp.unexpected_keys[:10]}")
    bad_missing = [k for k in incomp.missing_keys if not k.startswith(_HOI_FROZEN_CKPT_PREFIXES)]
    if bad_missing:
        raise RuntimeError(f"Missing trainable keys in {ckpt_path}: {bad_missing[:10]}")
    return model.to(device).eval(), hoi_cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decompose HOINet Validation ADD / PD / per-object errors.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to HOINet checkpoint (.pth).")
    parser.add_argument("--config", type=str, default="configs/hoi_improved.yaml", help="YAML config path.")
    parser.add_argument("--profile", type=str, default=None, help="Hardware profile (default: colab_t4).")
    parser.add_argument("--index-path", type=str, default=None, help="Path to valid_frames.parquet.")
    parser.add_argument("--crops-dir", type=str, default=None, help="Compact crops directory (or $DEXYCB_CROPS_DIR).")
    parser.add_argument(
        "--cached-features-dir",
        type=str,
        default=None,
        help="Optional directory containing `vit_pooled_val.npz` for 5x faster diagnosis without loading ViT-H.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Optional eval batch size override.")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional batch cap for smoke tests.")
    parser.add_argument("--skip-pd", action="store_true", help="Skip CPU trimesh PD for ultra-fast ADD-only check.")
    parser.add_argument("--save-json", type=str, default=None, help="Save full diagnostic breakdown JSON.")
    parser.add_argument("--save-preds", type=str, default=None, help="Save `.npz` bundle for render_qualitative.py.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from data.active_object import YCBModelCache
    from data.dexycb_dataset import DexYCBHOIDataset
    from models.hoi_trainer import CachedFeatureDataset
    from utils.config import load_config
    from utils.mano_utils import DexYCBManoLayer
    from utils.seed import get_amp_dtype, get_device, set_seed

    cfg = load_config(args.config, profile=args.profile)
    set_seed(int(cfg.get("experiment", {}).get("seed", 42)))
    device = get_device()
    amp_dtype = get_amp_dtype(cfg["hardware"]["precision"], device)
    paths = cfg["resolved_paths"]
    ds_cfg = cfg["dataset"]
    hw = cfg["hardware"]

    use_cached = bool(args.cached_features_dir)
    model, hoi_cfg = _load_model_for_diagnosis(cfg, args.checkpoint, device=device, use_cached_vit=use_cached)
    need_image = bool(hoi_cfg.get("model", {}).get("use_obj_rgb_branch", False)) or (not use_cached)

    canonical_right_hand = bool(ds_cfg.get("canonical_right_hand", False))
    index_path = resolve_index_path(cfg, explicit_path=args.index_path)
    crops_dir = args.crops_dir or os.environ.get("DEXYCB_CROPS_DIR")

    base_ds = DexYCBHOIDataset(
        index_path=index_path,
        split="val",  # STRICTLY Val-only (Lab 4 hygiene)
        dexycb_dir=paths["dexycb_dir"],
        calibration_dir=paths["calibration_dir"],
        crop_size=int(ds_cfg.get("crop_size", 256)),
        img_w=int(ds_cfg.get("image_width", 640)),
        img_h=int(ds_cfg.get("image_height", 480)),
        canonical_right_hand=canonical_right_hand,
        aug_cfg=None,
        crops_dir=crops_dir,
    )
    # Build row_id -> camera serial lookup for per-camera breakdown
    row_to_serial = {
        int(rid): str(ser)
        for rid, ser in zip(base_ds.records["row_id"].tolist(), base_ds.records["serial"].tolist())
    }

    eval_ds: Any = base_ds
    if use_cached:
        val_npz = Path(args.cached_features_dir) / "vit_pooled_val.npz"
        eval_ds = CachedFeatureDataset(base_ds, val_npz, need_image=need_image)
        print(f"[diagnose_hoi_add] Using cached ViT-H features from {val_npz} (need_image={need_image})")

    bs = int(args.batch_size or hw.get("eval_batch_size", hw["batch_size"]))
    nw = int(hw.get("num_workers", 2))
    loader = DataLoader(
        eval_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=bool(hw.get("pin_memory", True)) and device.type == "cuda",
        persistent_workers=bool(hw.get("persistent_workers", True)) and nw > 0,
        drop_last=False,
    )

    gt_mano = DexYCBManoLayer(mano_dir=paths["mano_dir"], device=device)
    model_cache = YCBModelCache(models_dir=paths["models_dir"])

    # Precompute approximate object diameters (mm) from canonical surface points
    obj_diameters_mm: Dict[int, float] = {}
    for ycb_id in sorted(set(int(x) for x in base_ds.records["active_ycb_id"].unique())):
        pts_m = model_cache.get_surface_points(ycb_id)
        ext = pts_m.max(axis=0) - pts_m.min(axis=0)
        obj_diameters_mm[ycb_id] = float(np.linalg.norm(ext) * 1000.0)

    acc = HOIMetricAccumulator()
    records: List[Dict[str, Any]] = []
    collect_preds = bool(args.save_preds)
    row_id_list, pred_v_list, pred_j_list, pred_R_list, pred_t_list = [], [], [], [], []

    total_batches = min(len(loader), args.max_batches) if args.max_batches else len(loader)
    with torch.no_grad():
        for b_idx, batch in enumerate(tqdm(loader, total=total_batches, desc="Diagnosing HOI (val)")):
            if args.max_batches is not None and b_idx >= args.max_batches:
                break

            raw_img = batch.get("image")
            has_img = raw_img is not None and raw_img.ndim == 4 and raw_img.numel() > 0
            images = raw_img.to(device, non_blocking=True) if has_img else None
            crop_meta = batch["crop_meta"].to(device, non_blocking=True)
            obj_class_idx = batch["obj_class_idx"].to(device, non_blocking=True)
            cached_t = batch["cached_vit_feat"].to(device, non_blocking=True) if "cached_vit_feat" in batch else None

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(
                    image=images,
                    crop_meta=crop_meta,
                    obj_class_idx=obj_class_idx,
                    is_left_hand=batch["is_left_hand"].to(device, non_blocking=True),
                    mano_betas=batch["mano_betas"].to(device, non_blocking=True),
                    cached_vit_feat=cached_t,
                )

            pred_verts, pred_joints_mano = reconstruct_gt_hand_batch(
                gt_mano,
                out["mano_pose"].detach().cpu(),
                out["mano_trans"].detach().cpu(),
                batch["mano_betas"],
                batch["is_left_hand"],
            )
            if "hand_joints_3d_rel" in out:
                j_rel = out["hand_joints_3d_rel"].detach().cpu().numpy().astype(np.float32)
                pred_joints = j_rel + pred_joints_mano[:, 0:1, :]
            else:
                pred_joints = pred_joints_mano

            pred_R_batch = (
                out["obj_rotmat"].detach().cpu().numpy().astype(np.float32)
                if "obj_rotmat" in out
                else quat_to_rotmat_np(out["obj_quat"].detach().cpu().numpy().astype(np.float32)).astype(np.float32)
            )
            pred_t_batch = out["obj_trans"].detach().cpu().numpy().astype(np.float32)

            gt_verts, _ = reconstruct_gt_hand_batch(
                gt_mano,
                batch["mano_pose"],
                batch["mano_trans"],
                batch["mano_betas"],
                batch["is_left_hand"],
            )
            gt_joints = batch["hand_joints_3d"].detach().cpu().numpy().astype(np.float32)
            gt_R_batch = batch["obj_rotmat"].detach().cpu().numpy().astype(np.float32)
            gt_t_batch = batch["obj_trans"].detach().cpu().numpy().astype(np.float32)
            obj_ids = batch["obj_id"].detach().cpu().numpy().astype(np.int64)
            is_left_np = batch["is_left_hand"].detach().cpu().numpy().reshape(-1).astype(np.int64)
            row_ids = batch["row_id"].detach().cpu().numpy().astype(np.int64)

            for i in range(pred_verts.shape[0]):
                ycb_id = int(obj_ids[i])
                pts_m = model_cache.get_surface_points(ycb_id)
                obj_mesh = None if args.skip_pd else model_cache.get_mesh(ycb_id)

                acc.update_hand(pred_verts[i], gt_verts[i], pred_joints[i], gt_joints[i], m_to_mm=True)
                decomp = decompose_add_sample(
                    pred_R=pred_R_batch[i],
                    pred_t_m=pred_t_batch[i],
                    gt_R=gt_R_batch[i],
                    gt_t_m=gt_t_batch[i],
                    pred_wrist_m=pred_joints[i, 0],
                    gt_wrist_m=gt_joints[i, 0],
                    model_points_m=pts_m,
                    is_symmetric=(ycb_id in YCB_SYMMETRIC_IDS),
                )
                acc.add.append(decomp["add"])

                if obj_mesh is not None:
                    pd_max, pd_mean = _compute_pd_max_and_mean(
                        pred_verts[i], obj_mesh, pred_R_batch[i], pred_t_batch[i]
                    )
                    acc.pd.append(pd_max)
                else:
                    pd_max, pd_mean = float("nan"), float("nan")

                records.append(
                    {
                        "row_id": int(row_ids[i]),
                        "obj_id": ycb_id,
                        "is_left_hand": int(is_left_np[i]),
                        "serial": row_to_serial.get(int(row_ids[i]), ""),
                        "mpvpe": float(acc.mpvpe[-1]),
                        "mpjpe": float(acc.mpjpe[-1]),
                        "pd": pd_max,
                        "pd_mean": pd_mean,
                        **decomp,
                    }
                )

            if collect_preds:
                row_id_list.append(row_ids)
                pred_v_list.append(pred_verts)
                pred_j_list.append(pred_joints)
                pred_R_list.append(pred_R_batch)
                pred_t_list.append(pred_t_batch)

    table2_summary = acc.summarize()
    report = summarize_diagnostics(table2_summary, records, object_diameters_mm=obj_diameters_mm)

    # Save JSON and `.npz` BEFORE printing so computed results are never lost
    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "model_cfg": hoi_cfg.get("model", {}),
            "split": "val",
            "report": report,
        }
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved diagnostic JSON -> {out_json}")

    if args.save_preds and row_id_list:
        out_npz = Path(args.save_preds)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        n_total = len(acc.mpjpe)
        pd_arr = (
            np.asarray(acc.pd, dtype=np.float32)
            if len(acc.pd) == n_total
            else np.zeros(n_total, dtype=np.float32)
        )
        np.savez_compressed(
            str(out_npz),
            row_ids=np.concatenate(row_id_list, axis=0),
            pred_hand_verts=np.concatenate(pred_v_list, axis=0),
            pred_hand_joints=np.concatenate(pred_j_list, axis=0),
            pred_obj_rotmat=np.concatenate(pred_R_list, axis=0),
            pred_obj_trans=np.concatenate(pred_t_list, axis=0),
            mpjpe=np.asarray(acc.mpjpe, dtype=np.float32),
            mpvpe=np.asarray(acc.mpvpe, dtype=np.float32),
            add=np.asarray(acc.add, dtype=np.float32),
            pd=pd_arr,
        )
        print(f"Saved qualitative predictions bundle -> {out_npz}")

    print_diagnostic_report(report, ckpt_label=str(args.checkpoint))


if __name__ == "__main__":
    main()
