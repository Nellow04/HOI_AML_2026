"""Deterministic HaMeR-unseen 80/10/10 sequence splitting for DexYCB Subject-01."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

from utils.geometry import YCB_SYMMETRIC_IDS


def assign_hamer_s0_unseen_splits(
    seq_infos: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split Subject-01's 100 scenes (20 objects x 5 trials) into 80/10/10 avoiding HaMeR leakage.

    - Trials 0..3 of each grasped object (80 scenes, seen by pretrained HaMeR in DexYCB s0_train) -> Train (80%)
    - Trial 4 of each grasped object (20 scenes, UNSEEN by pretrained HaMeR) -> 10 Val (10%) + 10 Test (10%),
      balanced across handedness (`right`/`left`) and object symmetry (`YCB_SYMMETRIC_IDS`).
    """
    by_obj: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for info in seq_infos:
        by_obj[int(info["active_ycb_id"])].append(info)

    train_seqs: List[Dict[str, Any]] = []
    unseen_candidates: List[Dict[str, Any]] = []

    for ycb_id in sorted(by_obj.keys()):
        trials = sorted(by_obj[ycb_id], key=lambda x: x["seq_name"])
        if len(trials) != 5:
            print(f"[WARN] Object {ycb_id} has {len(trials)} trials (expected 5); holding out last trial.")
        for t_idx, seq in enumerate(trials):
            seq_copy = dict(seq)
            seq_copy["trial_idx"] = t_idx
            if t_idx < len(trials) - 1:
                train_seqs.append(seq_copy)
            else:
                unseen_candidates.append(seq_copy)

    # Stratify unseen 5th trials across (mano_side, is_symmetric) between Val and Test
    rng = np.random.default_rng(seed)
    strata: Dict[Tuple[str, bool], List[Dict[str, Any]]] = defaultdict(list)
    for seq in unseen_candidates:
        key = (seq["mano_side"], int(seq["active_ycb_id"]) in YCB_SYMMETRIC_IDS)
        strata[key].append(seq)

    val_seqs: List[Dict[str, Any]] = []
    test_seqs: List[Dict[str, Any]] = []
    leftover: List[Dict[str, Any]] = []

    for key in sorted(strata.keys()):
        group = list(strata[key])
        order = rng.permutation(len(group))
        shuffled = [group[i] for i in order]
        half = len(shuffled) // 2
        val_seqs.extend(shuffled[:half])
        test_seqs.extend(shuffled[half : 2 * half])
        if len(shuffled) % 2 == 1:
            leftover.append(shuffled[-1])

    for seq in leftover:
        if len(val_seqs) <= len(test_seqs):
            val_seqs.append(seq)
        else:
            test_seqs.append(seq)

    train_seqs.sort(key=lambda x: x["seq_name"])
    val_seqs.sort(key=lambda x: x["seq_name"])
    test_seqs.sort(key=lambda x: x["seq_name"])
    return train_seqs, val_seqs, test_seqs
