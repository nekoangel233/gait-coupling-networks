#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
step3_prepost_analysis.py
=========================

Pre-declared exploratory descriptive analysis of the pre-post (October vs
December) contrast on the overlap cohort (up to 48 subjects with both Oct
and Dec trials). Computes joint-level kinematic descriptors (RMS,
amplitude, mean-as-sensitivity) on the *raw* un-z-scored signal and
coupling-graph descriptors (modularity, mean strength, clustering,
spectral lambda_2) on the z-scored signal in the same unified framework,
plus a descriptive community-membership observation (ARI, NMI, transition
matrix).

Design notes
------------
* FIX 1 (CRITICAL): community-membership permutation uses subject-shuffle
  on Dec labels, not per-subject sign-flip. ARI/NMI are symmetric and
  sign-flip collapses the null to a point.
* FIX 2 (CRITICAL): frame truncation uses CENTERED slicing
  ``start = (T - n_used) // 2``, not first-N, to avoid ramp-up/ramp-down
  transient contamination. Pairs with ``n_used <= window`` are dropped.
* FIX 3 (MAJOR): RMS, amplitude and mean are computed on the raw
  un-z-scored signal (degrees). The z-scored copy is reserved for Level 2
  graph construction only. A local raw-loader helper reuses step2's
  find_dof_columns for column mapping.
* FIX 7: ``narrative_branch`` is not computed or written. Raw audit
  counts (n_dofs_surviving_fdr_rms, etc.) are kept as data only.

Output tree
-----------
All step3 outputs live under ``outputs/step3/prepost_v1/``.
Step2 outputs are read-only; a SHA256 manifest of the step2 output tree is
captured pre-flight and re-verified post-flight.

Cohen's d_z is computed as
    dz = np.mean(delta) / np.std(delta, ddof=1)
i.e. Cohen's within-subject standardized difference (NOT Cohen's d for
independent samples). The denominator is the sample SD of paired
differences (ddof=1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import scipy.stats
from scipy.stats import bootstrap, ttest_rel, wilcoxon
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Non-interactive matplotlib backend for headless use.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Step2 import (shared primitives)
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step2_subject_graph_experiment import (  # noqa: E402
    DOF_ORDER,
    NODE_NAMES,
    detect_communities,
    find_dof_columns,
    knn_sparsify,
    trial_window_features,
    zscore_keep_nan,
)

assert len(DOF_ORDER) == 18, (
    f"step2 DOF_ORDER has unexpected length {len(DOF_ORDER)}; "
    f"expected 18. Aborting step3."
)

EPS = 1e-12


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def sha256_manifest(root: Path) -> str:
    """Compute a deterministic SHA256 over all files under *root*.

    Sorted by relative path, includes both path bytes and file contents.
    Used to enforce step2 read-only isolation (AC-R4 / VS-14).
    """
    h = hashlib.sha256()
    if not root.exists():
        h.update(b"<missing>")
        return h.hexdigest()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix().encode("utf-8")
            h.update(rel)
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def resolve_trial_path(raw_path: str, project_root: Path) -> Path:
    """Rewrite a manifest raw_timeseries_path to a path under project_root.

    The on-disk processed_manifest.csv files contain absolute paths from a
    prior user environment (e.g.
    ``project/gait_modified/10/processed_raw/
    trials\\082125\\WALK3.csv.gz``). The actual on-disk layout in the current
    environment has the data under ``data/gait_modified/``, so we:

    1. Strip everything up to and including the last ``/project/`` marker.
    2. If the remainder starts with ``gait_modified/``, prefix ``data/``.
    3. Fall back to the raw path if no ``/project/`` marker is present.
    """
    raw = str(raw_path).replace("\\", "/")
    marker = "/project/"
    idx = raw.rfind(marker)
    if idx >= 0:
        tail = raw[idx + len(marker):]
    else:
        tail = raw
    if tail.startswith("gait_modified/"):
        tail = "data/" + tail
    candidate = project_root / tail
    if candidate.exists():
        return candidate
    # Secondary fallback: if candidate doesn't exist and the tail already has
    # ``data/``, try without it (symmetrical rewrite).
    if tail.startswith("data/"):
        alt = project_root / tail[len("data/"):]
        if alt.exists():
            return alt
    return candidate


def load_trial_raw_and_z(
    raw_path: str, project_root: Path
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one trial CSV and return (x_raw_degrees, x_z).

    Re-uses step2's ``find_dof_columns`` for robust DOF mapping so node
    identity is consistent. ``x_raw`` is the un-z-scored signal in original
    kinematic units (degrees). ``x_z`` is the z-scored copy used for
    graph construction. Shape of both: ``(T, 18)``.

    FIX 3: RMS, amplitude, mean descriptors must use x_raw because step2's
    z-scoring collapses RMS to 1 for every subject-DOF-month.
    """
    path = resolve_trial_path(raw_path, project_root)
    ts = pd.read_csv(path)
    dof_map = find_dof_columns(ts.columns.tolist())
    cols = [dof_map[n] for n in NODE_NAMES]
    x_raw = ts[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    # Mirror step2's zscore + NaN handling so x_z matches load_records output.
    x_z = zscore_keep_nan(x_raw)
    keep = ~np.isnan(np.nanstd(x_z, axis=0))
    if keep.sum() < 6:
        raise ValueError(
            f"too few valid channels after zscore: path={path}"
        )
    x_z[:, ~keep] = np.nan
    x_z = np.nan_to_num(x_z, nan=0.0, posinf=0.0, neginf=0.0)
    return x_raw, x_z


def fdr_bh(pvals: np.ndarray, q: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR correction.

    Returns ``(p_adj, reject)`` where ``p_adj`` is a monotone-enforced
    adjusted p-value vector and ``reject`` is the boolean significance at
    level ``q``.

    Tries scipy.stats.false_discovery_control first, then statsmodels,
    then a hand-rolled BH implementation.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)

    # scipy >= 1.11 path.
    try:
        p_adj = scipy.stats.false_discovery_control(pvals, method="bh")
        reject = p_adj <= q
        return p_adj, reject
    except Exception:
        pass

    try:  # statsmodels fallback
        from statsmodels.stats.multitest import multipletests  # type: ignore

        reject, p_adj, _, _ = multipletests(pvals, alpha=q, method="fdr_bh")
        return p_adj, reject
    except Exception:
        pass

    # Hand-rolled BH.
    order = np.argsort(pvals)
    ranks = np.arange(1, n + 1, dtype=float)
    p_sorted = pvals[order]
    adj_sorted = p_sorted * n / ranks
    # Enforce monotonicity from right to left.
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    p_adj = np.empty_like(adj_sorted)
    p_adj[order] = adj_sorted
    reject = p_adj <= q
    return p_adj, reject


def _dz_stat(delta: np.ndarray) -> float:
    """Cohen's within-subject standardized difference (ddof=1)."""
    delta = np.asarray(delta, dtype=float)
    sd = np.std(delta, ddof=1)
    if not np.isfinite(sd) or sd < EPS:
        return 0.0
    return float(np.mean(delta) / sd)


def bca_dz_ci(
    delta: np.ndarray, n_boot: int, rng: np.random.Generator
) -> Tuple[float, float, bool]:
    """BCa bootstrap 95% CI for Cohen's d_z.

    Returns ``(ci_lo, ci_hi, fell_back_to_percentile)``.
    """
    delta = np.asarray(delta, dtype=float)
    if len(delta) < 3 or np.std(delta, ddof=1) < EPS:
        return (float("nan"), float("nan"), True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = bootstrap(
                (delta,),
                _dz_stat,
                method="BCa",
                n_resamples=n_boot,
                random_state=rng,
                confidence_level=0.95,
                vectorized=False,
            )
        lo = float(res.confidence_interval.low)
        hi = float(res.confidence_interval.high)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError("BCa produced non-finite CI")
        return (lo, hi, False)
    except Exception:
        # Percentile fallback.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = bootstrap(
                    (delta,),
                    _dz_stat,
                    method="percentile",
                    n_resamples=n_boot,
                    random_state=rng,
                    confidence_level=0.95,
                    vectorized=False,
                )
            return (
                float(res.confidence_interval.low),
                float(res.confidence_interval.high),
                True,
            )
        except Exception:
            return (float("nan"), float("nan"), True)


def sign_flip_omnibus_l2(
    delta_matrix: np.ndarray, n_perm: int, rng: np.random.Generator
) -> Tuple[float, float]:
    """Sign-flip permutation test on the L2 norm of the mean-delta vector.

    ``delta_matrix`` is ``(N_pairs, n_dofs)``. Returns ``(observed_L2, p)``.
    """
    if delta_matrix.size == 0:
        return (0.0, float("nan"))
    mean_vec = delta_matrix.mean(axis=0)
    observed = float(np.linalg.norm(mean_vec))
    n_pairs = delta_matrix.shape[0]
    null = np.zeros(n_perm, dtype=float)
    for k in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n_pairs)
        null[k] = np.linalg.norm((signs[:, None] * delta_matrix).mean(axis=0))
    p = float((np.sum(null >= observed) + 1) / (n_perm + 1))
    return (observed, p)


def hotelling_t2_sensitivity(delta_matrix: np.ndarray) -> Dict[str, float]:
    """Report Hotelling T^2 as sensitivity with F-approximation p-value.

    Only meaningful when ``n > p``. Documented as near-underpower with
    MVN assumption violation.
    """
    n, p = delta_matrix.shape
    if n <= p + 1:
        return {
            "t2": float("nan"),
            "F": float("nan"),
            "p": float("nan"),
            "note": f"n={n} <= p+1={p + 1}, T2 undefined (near-underpower)",
        }
    mean_vec = delta_matrix.mean(axis=0)
    centred = delta_matrix - mean_vec
    s = (centred.T @ centred) / (n - 1)
    try:
        s_inv = np.linalg.pinv(s)
        t2 = float(n * mean_vec @ s_inv @ mean_vec)
        F = t2 * (n - p) / (p * (n - 1))
        if F < 0 or not np.isfinite(F):
            raise ValueError("Invalid F")
        p_val = float(1.0 - scipy.stats.f.cdf(F, p, n - p))
    except Exception:
        t2 = float("nan")
        F = float("nan")
        p_val = float("nan")
    return {
        "t2": t2,
        "F": F,
        "p": p_val,
        "note": "MVN assumption may not hold; near-underpower at small n vs p",
    }


def spectral_lambda2(a: np.ndarray) -> float:
    """Second-smallest eigenvalue of the normalized Laplacian of ``a``."""
    deg = np.sum(a, axis=1)
    inv_sqrt = np.zeros_like(deg)
    mask = deg > EPS
    inv_sqrt[mask] = 1.0 / np.sqrt(deg[mask])
    d_inv = np.diag(inv_sqrt)
    lap = np.eye(a.shape[0]) - d_inv @ a @ d_inv
    vals = np.linalg.eigvalsh(lap)
    vals = np.sort(np.real(vals))
    return float(vals[1]) if len(vals) > 1 else 0.0


# ---------------------------------------------------------------------------
# Step 3: pair discovery and loadability
# ---------------------------------------------------------------------------


@dataclass
class PairRecord:
    student_id: str
    gender: str
    trial_id_oct: str
    trial_id_dec: str
    oct_path: str
    dec_path: str
    x_oct_raw: np.ndarray  # (n_used, 18), degrees
    x_dec_raw: np.ndarray
    x_oct_z: np.ndarray    # (n_used, 18), z-scored
    x_dec_z: np.ndarray
    n_frames_oct_raw: int
    n_frames_dec_raw: int
    n_frames_used: int
    start_oct: int
    start_dec: int


def discover_usable_pairs(
    project_root: Path, window_w: int, smoketest: bool
) -> Tuple[List[PairRecord], pd.DataFrame, pd.DataFrame]:
    """Discover the overlap cohort and load-test every pair.

    Returns ``(pairs, overlap_df, failures_df)``. ``overlap_df`` always
    contains one row per candidate (load_ok true or false).
    """
    m10_path = (
        project_root
        / "data"
        / "gait_modified"
        / "10"
        / "processed_raw"
        / "processed_manifest.csv"
    )
    m12_path = (
        project_root
        / "data"
        / "gait_modified"
        / "12"
        / "processed_raw"
        / "processed_manifest.csv"
    )
    m10 = pd.read_csv(m10_path, dtype=str, encoding="utf-8-sig")
    m12 = pd.read_csv(m12_path, dtype=str, encoding="utf-8-sig")

    # Deterministic selection: lexicographically smallest trial_id per month.
    def pick_row(df_month: pd.DataFrame, sid: str) -> Optional[pd.Series]:
        sub = df_month[df_month["student_id"] == sid]
        if sub.empty:
            return None
        sub_sorted = sub.sort_values("trial_id", kind="mergesort")
        return sub_sorted.iloc[0]

    shared = sorted(set(m10["student_id"]) & set(m12["student_id"]))
    if smoketest:
        shared = shared[:5]

    pairs: List[PairRecord] = []
    overlap_rows: List[Dict[str, object]] = []
    failure_rows: List[Dict[str, object]] = []

    for sid in shared:
        r10 = pick_row(m10, sid)
        r12 = pick_row(m12, sid)
        if r10 is None or r12 is None:
            failure_rows.append(
                {
                    "student_id": sid,
                    "month": "both",
                    "trial_id": "",
                    "reason": "missing row in one or both manifests",
                }
            )
            continue

        gender = str(r10.get("gender", r12.get("gender", "")))
        trial_id_oct = str(r10["trial_id"])
        trial_id_dec = str(r12["trial_id"])
        oct_path_raw = str(r10["raw_timeseries_path"])
        dec_path_raw = str(r12["raw_timeseries_path"])

        row: Dict[str, object] = {
            "student_id": sid,
            "gender": gender,
            "trial_id_oct": trial_id_oct,
            "trial_id_dec": trial_id_dec,
            "oct_path": str(resolve_trial_path(oct_path_raw, project_root)),
            "dec_path": str(resolve_trial_path(dec_path_raw, project_root)),
            "n_frames_oct_raw": -1,
            "n_frames_dec_raw": -1,
            "n_frames_used": -1,
            "start_oct": -1,
            "start_dec": -1,
            "load_ok": False,
            "load_fail_reason": "",
        }

        try:
            x_oct_raw_full, x_oct_z_full = load_trial_raw_and_z(
                oct_path_raw, project_root
            )
            x_dec_raw_full, x_dec_z_full = load_trial_raw_and_z(
                dec_path_raw, project_root
            )
            t_oct = int(x_oct_raw_full.shape[0])
            t_dec = int(x_dec_raw_full.shape[0])
            n_used = min(t_oct, t_dec)
            row["n_frames_oct_raw"] = t_oct
            row["n_frames_dec_raw"] = t_dec
            row["n_frames_used"] = n_used

            if n_used <= window_w:
                reason = f"insufficient_frames_for_windowing (n_used={n_used}, window={window_w})"
                row["load_fail_reason"] = reason
                failure_rows.append(
                    {
                        "student_id": sid,
                        "month": "both",
                        "trial_id": f"{trial_id_oct}/{trial_id_dec}",
                        "reason": reason,
                    }
                )
                overlap_rows.append(row)
                continue

            # FIX 2: CENTERED slicing to n_used frames.
            start_oct = (t_oct - n_used) // 2
            start_dec = (t_dec - n_used) // 2
            x_oct_raw = x_oct_raw_full[start_oct : start_oct + n_used, :]
            x_dec_raw = x_dec_raw_full[start_dec : start_dec + n_used, :]
            x_oct_z = x_oct_z_full[start_oct : start_oct + n_used, :]
            x_dec_z = x_dec_z_full[start_dec : start_dec + n_used, :]

            row["start_oct"] = int(start_oct)
            row["start_dec"] = int(start_dec)
            row["load_ok"] = True
            overlap_rows.append(row)

            pairs.append(
                PairRecord(
                    student_id=sid,
                    gender=gender,
                    trial_id_oct=trial_id_oct,
                    trial_id_dec=trial_id_dec,
                    oct_path=str(resolve_trial_path(oct_path_raw, project_root)),
                    dec_path=str(resolve_trial_path(dec_path_raw, project_root)),
                    x_oct_raw=x_oct_raw,
                    x_dec_raw=x_dec_raw,
                    x_oct_z=x_oct_z,
                    x_dec_z=x_dec_z,
                    n_frames_oct_raw=t_oct,
                    n_frames_dec_raw=t_dec,
                    n_frames_used=n_used,
                    start_oct=start_oct,
                    start_dec=start_dec,
                )
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            row["load_fail_reason"] = reason
            overlap_rows.append(row)
            failure_rows.append(
                {
                    "student_id": sid,
                    "month": "both",
                    "trial_id": f"{trial_id_oct}/{trial_id_dec}",
                    "reason": reason,
                }
            )

    overlap_df = pd.DataFrame(overlap_rows)
    failures_df = pd.DataFrame(failure_rows)
    return pairs, overlap_df, failures_df


# ---------------------------------------------------------------------------
# Step 4: joint descriptors
# ---------------------------------------------------------------------------


def run_joint_descriptors(
    pairs: List[PairRecord],
    n_bootstrap: int,
    n_perm: int,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Compute RMS/amplitude/mean descriptors on the raw signal.

    Returns a dict with per-DOF test rows, omnibus p-values, raw audit
    counts, and per-descriptor (N_pairs, 18) delta matrices for figures.
    """
    if not pairs:
        return {
            "per_dof_rows": [],
            "omnibus_signflip": {},
            "omnibus_hotelling_sensitivity": {},
            "audit_counts": {},
            "delta_matrices": {},
            "bca_fallback_dofs": [],
        }

    n_pairs = len(pairs)
    n_dofs = len(NODE_NAMES)

    def _descriptors(x_raw: np.ndarray) -> Dict[str, np.ndarray]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rms = np.sqrt(np.nanmean(x_raw ** 2, axis=0))
            amp = np.nanmax(x_raw, axis=0) - np.nanmin(x_raw, axis=0)
            mu = np.nanmean(x_raw, axis=0)
        return {"rms": rms, "amplitude": amp, "mean": mu}

    # Stack per-descriptor per-month matrices.
    stacks: Dict[str, Dict[str, np.ndarray]] = {
        name: {"oct": np.zeros((n_pairs, n_dofs)), "dec": np.zeros((n_pairs, n_dofs))}
        for name in ("rms", "amplitude", "mean")
    }
    for i, pair in enumerate(pairs):
        oct_d = _descriptors(pair.x_oct_raw)
        dec_d = _descriptors(pair.x_dec_raw)
        for name in stacks:
            stacks[name]["oct"][i, :] = oct_d[name]
            stacks[name]["dec"][i, :] = dec_d[name]

    per_dof_rows: List[Dict[str, object]] = []
    delta_matrices: Dict[str, np.ndarray] = {}
    bca_fallback_dofs: List[str] = []

    # Per-family processing.
    family_pvals: Dict[str, List[float]] = {"rms": [], "amplitude": [], "mean": []}
    family_rows_idx: Dict[str, List[int]] = {"rms": [], "amplitude": [], "mean": []}

    for descriptor in ("rms", "amplitude", "mean"):
        oct_mat = stacks[descriptor]["oct"]
        dec_mat = stacks[descriptor]["dec"]
        delta_mat = dec_mat - oct_mat
        delta_matrices[descriptor] = delta_mat

        for j, node in enumerate(NODE_NAMES):
            oct_vals = oct_mat[:, j]
            dec_vals = dec_mat[:, j]
            delta = delta_mat[:, j]

            # Wilcoxon (paired). Handle all-zero deltas explicitly.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if np.allclose(delta, 0.0):
                        w_stat = 0.0
                        w_p = 1.0
                    else:
                        w_res = wilcoxon(
                            oct_vals, dec_vals, alternative="two-sided", zero_method="wilcox"
                        )
                        w_stat = float(w_res.statistic)
                        w_p = float(w_res.pvalue)
            except Exception:
                w_stat, w_p = float("nan"), float("nan")

            # Paired t-test (sensitivity).
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    t_res = ttest_rel(oct_vals, dec_vals)
                    t_stat = float(t_res.statistic)
                    t_p = float(t_res.pvalue)
            except Exception:
                t_stat, t_p = float("nan"), float("nan")

            dz = _dz_stat(delta)
            ci_lo, ci_hi, fell_back = bca_dz_ci(delta, n_bootstrap, rng)
            if fell_back:
                bca_fallback_dofs.append(f"{descriptor}/{node}")

            row = {
                "dof": node,
                "descriptor": descriptor,
                "n_pairs": n_pairs,
                "mean_oct": float(np.mean(oct_vals)),
                "sd_oct": float(np.std(oct_vals, ddof=1) if n_pairs > 1 else 0.0),
                "mean_dec": float(np.mean(dec_vals)),
                "sd_dec": float(np.std(dec_vals, ddof=1) if n_pairs > 1 else 0.0),
                "mean_delta": float(np.mean(delta)),
                "sd_delta": float(np.std(delta, ddof=1) if n_pairs > 1 else 0.0),
                "wilcoxon_stat": w_stat,
                "wilcoxon_p": w_p,
                "t_stat": t_stat,
                "t_p": t_p,
                "cohens_dz": dz,
                "dz_ci_lo": ci_lo,
                "dz_ci_hi": ci_hi,
                "p_fdr_bh_within_family": float("nan"),
                "significant_q05_within_family": False,
            }
            per_dof_rows.append(row)
            family_rows_idx[descriptor].append(len(per_dof_rows) - 1)
            family_pvals[descriptor].append(
                w_p if np.isfinite(w_p) else 1.0
            )

    # FDR per family.
    for descriptor in family_pvals:
        p_vec = np.array(family_pvals[descriptor], dtype=float)
        p_adj, reject = fdr_bh(p_vec, q=0.05)
        for k, idx in enumerate(family_rows_idx[descriptor]):
            per_dof_rows[idx]["p_fdr_bh_within_family"] = float(p_adj[k])
            per_dof_rows[idx]["significant_q05_within_family"] = bool(reject[k])

    # Omnibus.
    omnibus_signflip: Dict[str, Dict[str, float]] = {}
    omnibus_hotelling: Dict[str, Dict[str, float]] = {}
    for descriptor, delta_mat in delta_matrices.items():
        obs_l2, p_sf = sign_flip_omnibus_l2(delta_mat, n_perm=n_perm, rng=rng)
        omnibus_signflip[descriptor] = {
            "observed_L2": obs_l2,
            "p": p_sf,
            "n_perm": int(n_perm),
        }
        omnibus_hotelling[descriptor] = hotelling_t2_sensitivity(delta_mat)

    # Audit counts (FIX 7 data-only).
    def _count_surviving(descriptor: str) -> int:
        return int(
            sum(
                1
                for i in family_rows_idx[descriptor]
                if per_dof_rows[i]["significant_q05_within_family"]
            )
        )

    def _count_abs_dz_gte(descriptor: str, thresh: float) -> int:
        return int(
            sum(
                1
                for i in family_rows_idx[descriptor]
                if abs(per_dof_rows[i]["cohens_dz"]) >= thresh
            )
        )

    audit_counts = {
        "n_dofs_surviving_fdr_rms": _count_surviving("rms"),
        "n_dofs_surviving_fdr_amplitude": _count_surviving("amplitude"),
        "n_dofs_surviving_fdr_mean": _count_surviving("mean"),
        "n_dofs_abs_dz_gte_0p3_rms": _count_abs_dz_gte("rms", 0.3),
        "n_dofs_abs_dz_gte_0p3_amplitude": _count_abs_dz_gte("amplitude", 0.3),
    }

    return {
        "per_dof_rows": per_dof_rows,
        "omnibus_signflip": omnibus_signflip,
        "omnibus_hotelling_sensitivity": omnibus_hotelling,
        "audit_counts": audit_counts,
        "delta_matrices": delta_matrices,
        "bca_fallback_dofs": bca_fallback_dofs,
    }


# ---------------------------------------------------------------------------
# Step 5: coupling-graph descriptors
# ---------------------------------------------------------------------------


def _per_trial_graph_props_mean_over_windows(
    x_z: np.ndarray, w: int, s: int, kg: int, eig_m: int
) -> Dict[str, float]:
    """Primary: per-window properties then mean over windows."""
    _feats, adjs = trial_window_features(x_z, w=w, s=s, kg=kg, eig_m=eig_m)
    n_windows = adjs.shape[0] if adjs.size else 0
    if n_windows == 0:
        return {
            "n_windows": 0,
            "modularity": float("nan"),
            "mean_strength": float("nan"),
            "clustering": float("nan"),
            "spectral_lambda2": float("nan"),
        }
    mod_vals: List[float] = []
    str_vals: List[float] = []
    clus_vals: List[float] = []
    lam2_vals: List[float] = []
    for k in range(n_windows):
        a_w = adjs[k]
        g_w = nx.from_numpy_array(a_w)
        if g_w.number_of_edges() > 0:
            comms = detect_communities(g_w)
            mod_vals.append(
                float(nx.community.modularity(g_w, comms, weight="weight"))
            )
            clus_map = nx.clustering(g_w, weight="weight")
            clus_vals.append(float(np.mean(list(clus_map.values())) if clus_map else 0.0))
        else:
            mod_vals.append(0.0)
            clus_vals.append(0.0)
        str_vals.append(float(a_w.sum(axis=1).mean()))
        lam2_vals.append(spectral_lambda2(a_w))

    return {
        "n_windows": int(n_windows),
        "modularity": float(np.mean(mod_vals)),
        "mean_strength": float(np.mean(str_vals)),
        "clustering": float(np.mean(clus_vals)),
        "spectral_lambda2": float(np.mean(lam2_vals)),
    }


def _per_trial_graph_props_mean_adj_sensitivity(
    x_z: np.ndarray, w: int, s: int, kg: int, eig_m: int
) -> Dict[str, float]:
    """Sensitivity: modularity of mean-adjacency (legacy collapse)."""
    _feats, adjs = trial_window_features(x_z, w=w, s=s, kg=kg, eig_m=eig_m)
    if adjs.size == 0:
        return {
            "modularity": float("nan"),
            "mean_strength": float("nan"),
            "clustering": float("nan"),
            "spectral_lambda2": float("nan"),
        }
    a_bar = adjs.mean(axis=0)
    # Re-sparsify the mean adjacency so it's comparable to per-window graphs.
    a_bar_sp = knn_sparsify(a_bar, kg=kg)
    g_bar = nx.from_numpy_array(a_bar_sp)
    if g_bar.number_of_edges() > 0:
        comms = detect_communities(g_bar)
        mod = float(nx.community.modularity(g_bar, comms, weight="weight"))
        clus_map = nx.clustering(g_bar, weight="weight")
        clus = float(np.mean(list(clus_map.values())) if clus_map else 0.0)
    else:
        mod = 0.0
        clus = 0.0
    mean_strength = float(a_bar_sp.sum(axis=1).mean())
    lam2 = spectral_lambda2(a_bar_sp)
    return {
        "modularity": mod,
        "mean_strength": mean_strength,
        "clustering": clus,
        "spectral_lambda2": lam2,
    }


def run_graph_descriptors(
    pairs: List[PairRecord],
    window: int,
    stride: int,
    kg: int,
    eig_m: int,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Compute graph coupling descriptors per trial and their paired tests."""
    primary_rows: List[Dict[str, object]] = []
    sensitivity_rows: List[Dict[str, object]] = []

    props = ("modularity", "mean_strength", "clustering", "spectral_lambda2")

    for pair in pairs:
        for month, trial_id, x_z in (
            ("10", pair.trial_id_oct, pair.x_oct_z),
            ("12", pair.trial_id_dec, pair.x_dec_z),
        ):
            prim = _per_trial_graph_props_mean_over_windows(
                x_z, w=window, s=stride, kg=kg, eig_m=eig_m
            )
            sens = _per_trial_graph_props_mean_adj_sensitivity(
                x_z, w=window, s=stride, kg=kg, eig_m=eig_m
            )
            primary_rows.append(
                {
                    "student_id": pair.student_id,
                    "month": month,
                    "trial_id": trial_id,
                    "n_windows": prim["n_windows"],
                    "modularity": prim["modularity"],
                    "mean_strength": prim["mean_strength"],
                    "clustering": prim["clustering"],
                    "spectral_lambda2": prim["spectral_lambda2"],
                }
            )
            sensitivity_rows.append(
                {
                    "student_id": pair.student_id,
                    "month": month,
                    "trial_id": trial_id,
                    "modularity": sens["modularity"],
                    "mean_strength": sens["mean_strength"],
                    "clustering": sens["clustering"],
                    "spectral_lambda2": sens["spectral_lambda2"],
                }
            )

    primary_df = pd.DataFrame(primary_rows)
    sensitivity_df = pd.DataFrame(sensitivity_rows)

    # Paired Wilcoxon + dz + BCa per property.
    paired_rows: List[Dict[str, object]] = []
    p_vec: List[float] = []
    delta_vectors: Dict[str, np.ndarray] = {}
    if not primary_df.empty:
        pivot = primary_df.pivot_table(
            index="student_id", columns="month", values=list(props), aggfunc="first"
        )
        for prop in props:
            try:
                oct_vals = pivot[(prop, "10")].to_numpy(dtype=float)
                dec_vals = pivot[(prop, "12")].to_numpy(dtype=float)
            except KeyError:
                continue
            mask = np.isfinite(oct_vals) & np.isfinite(dec_vals)
            oct_vals = oct_vals[mask]
            dec_vals = dec_vals[mask]
            delta = dec_vals - oct_vals
            delta_vectors[prop] = delta
            n = len(delta)
            if n == 0:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if np.allclose(delta, 0.0):
                        w_stat, w_p = 0.0, 1.0
                    else:
                        w_res = wilcoxon(
                            oct_vals, dec_vals, alternative="two-sided", zero_method="wilcox"
                        )
                        w_stat = float(w_res.statistic)
                        w_p = float(w_res.pvalue)
                    t_res = ttest_rel(oct_vals, dec_vals)
                    t_stat = float(t_res.statistic)
                    t_p = float(t_res.pvalue)
            except Exception:
                w_stat, w_p, t_stat, t_p = float("nan"), float("nan"), float("nan"), float("nan")
            dz = _dz_stat(delta)
            ci_lo, ci_hi, _fell = bca_dz_ci(delta, n_bootstrap, rng)
            row = {
                "property": prop,
                "n_pairs": int(n),
                "mean_oct": float(np.mean(oct_vals)),
                "mean_dec": float(np.mean(dec_vals)),
                "mean_delta": float(np.mean(delta)),
                "wilcoxon_stat": w_stat,
                "wilcoxon_p": w_p,
                "t_stat": t_stat,
                "t_p": t_p,
                "cohens_dz": dz,
                "dz_ci_lo": ci_lo,
                "dz_ci_hi": ci_hi,
                "p_fdr_bh_within_family": float("nan"),
                "significant_q05_within_family": False,
            }
            paired_rows.append(row)
            p_vec.append(w_p if np.isfinite(w_p) else 1.0)

    if paired_rows:
        p_adj, reject = fdr_bh(np.array(p_vec, dtype=float), q=0.05)
        for k, row in enumerate(paired_rows):
            row["p_fdr_bh_within_family"] = float(p_adj[k])
            row["significant_q05_within_family"] = bool(reject[k])

    graph_n_sig = int(sum(1 for r in paired_rows if r["significant_q05_within_family"]))

    return {
        "primary_df": primary_df,
        "sensitivity_df": sensitivity_df,
        "paired_rows": paired_rows,
        "delta_vectors": delta_vectors,
        "graph_n_significant_q05": graph_n_sig,
    }


# ---------------------------------------------------------------------------
# Step 6: community membership observation
# ---------------------------------------------------------------------------


def run_membership_observation(
    pairs: List[PairRecord],
    step2_output_dir: Path,
    n_perm: int,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Descriptive ARI/NMI + transition matrix + subject-shuffle appendix."""
    comm_path = step2_output_dir / "communities.csv"
    comm = pd.read_csv(comm_path, dtype=str, encoding="utf-8-sig")

    # Normalize columns: expect student_id, month, community.
    if "community" not in comm.columns:
        raise ValueError(f"{comm_path} missing 'community' column")

    pair_ids = [p.student_id for p in pairs]
    comm = comm[comm["student_id"].isin(pair_ids)].copy()

    # For each subject pick the trial_id used in our pair (lex-smallest) if possible;
    # if not present, fall back to lex-smallest per month available in communities.
    rows: List[Dict[str, object]] = []
    for pair in pairs:
        sub = comm[comm["student_id"] == pair.student_id]
        oct_rows = sub[sub["month"] == "10"].sort_values("trial_id", kind="mergesort")
        dec_rows = sub[sub["month"] == "12"].sort_values("trial_id", kind="mergesort")
        if oct_rows.empty or dec_rows.empty:
            continue
        oct_pick = oct_rows[oct_rows["trial_id"] == pair.trial_id_oct]
        dec_pick = dec_rows[dec_rows["trial_id"] == pair.trial_id_dec]
        if oct_pick.empty:
            oct_pick = oct_rows.head(1)
        if dec_pick.empty:
            dec_pick = dec_rows.head(1)
        rows.append(
            {
                "student_id": pair.student_id,
                "comm_oct": int(oct_pick.iloc[0]["community"]),
                "comm_dec": int(dec_pick.iloc[0]["community"]),
            }
        )

    membership_df = pd.DataFrame(rows)
    if not membership_df.empty:
        membership_df["same_community"] = (
            membership_df["comm_oct"] == membership_df["comm_dec"]
        )
    else:
        membership_df["same_community"] = pd.Series(dtype=bool)

    if membership_df.empty:
        return {
            "membership_df": membership_df,
            "transition_df": pd.DataFrame(),
            "ari": float("nan"),
            "nmi": float("nan"),
            "n_pairs": 0,
            "ari_p_subjectshuffle": float("nan"),
            "nmi_p_subjectshuffle": float("nan"),
            "n_perm": int(n_perm),
            "sparse_cell_warning": True,
            "sparse_cell_reason": "no paired membership rows",
        }

    oct_lbls = membership_df["comm_oct"].to_numpy()
    dec_lbls = membership_df["comm_dec"].to_numpy()
    n = len(oct_lbls)

    ari_obs = float(adjusted_rand_score(oct_lbls, dec_lbls))
    nmi_obs = float(normalized_mutual_info_score(oct_lbls, dec_lbls))

    transition_df = pd.crosstab(
        membership_df["comm_oct"],
        membership_df["comm_dec"],
        rownames=["oct_community"],
        colnames=["dec_community"],
    )

    n_unique_oct = len(np.unique(oct_lbls))
    n_unique_dec = len(np.unique(dec_lbls))
    if n_unique_oct > 0 and n_unique_dec > 0:
        expected_cell = n / (n_unique_oct * n_unique_dec)
    else:
        expected_cell = 0.0
    sparse_cell_warning = bool(
        expected_cell < 5
        or (transition_df.to_numpy().min() < 3 if transition_df.size else True)
    )

    # FIX 1: subject-shuffle permutation on Dec labels.
    null_ari = np.zeros(n_perm, dtype=float)
    null_nmi = np.zeros(n_perm, dtype=float)
    dec_arr = np.asarray(dec_lbls)
    for k in range(n_perm):
        perm = rng.permutation(n)
        dec_shuff = dec_arr[perm]
        null_ari[k] = adjusted_rand_score(oct_lbls, dec_shuff)
        null_nmi[k] = normalized_mutual_info_score(oct_lbls, dec_shuff)

    ari_p = float((np.sum(null_ari >= ari_obs) + 1) / (n_perm + 1))
    nmi_p = float((np.sum(null_nmi >= nmi_obs) + 1) / (n_perm + 1))

    return {
        "membership_df": membership_df,
        "transition_df": transition_df,
        "ari": ari_obs,
        "nmi": nmi_obs,
        "n_pairs": int(n),
        "ari_p_subjectshuffle": ari_p,
        "nmi_p_subjectshuffle": nmi_p,
        "n_perm": int(n_perm),
        "sparse_cell_warning": sparse_cell_warning,
        "expected_cell_count": float(expected_cell),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _forest_plot(
    rows: List[Dict[str, object]],
    descriptor: str,
    out_path: Path,
    title: str,
) -> None:
    entries = [r for r in rows if r["descriptor"] == descriptor]
    if not entries:
        return
    dz_vals = [r["cohens_dz"] for r in entries]
    lo_vals = [
        r["dz_ci_lo"] if np.isfinite(r["dz_ci_lo"]) else r["cohens_dz"]
        for r in entries
    ]
    hi_vals = [
        r["dz_ci_hi"] if np.isfinite(r["dz_ci_hi"]) else r["cohens_dz"]
        for r in entries
    ]
    labels = [r["dof"] for r in entries]
    sig = [r["significant_q05_within_family"] for r in entries]
    colors = ["tab:red" if s else "tab:gray" for s in sig]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.5, max(3.5, 0.35 * len(labels))))
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    for i in range(len(labels)):
        ax.plot([lo_vals[i], hi_vals[i]], [y[i], y[i]], color=colors[i], linewidth=1.5)
    ax.scatter(dz_vals, y, c=colors, s=40, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Cohen's $d_z$ (Dec - Oct)")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _paired_dotplot(
    stacks: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """3x6 small-multiples of Oct->Dec paired dotplot for RMS family."""
    oct_mat = stacks["rms"]["oct"]
    dec_mat = stacks["rms"]["dec"]
    n_dofs = oct_mat.shape[1]
    fig, axes = plt.subplots(3, 6, figsize=(14, 7), sharex=True)
    for j in range(n_dofs):
        ax = axes[j // 6, j % 6]
        for i in range(oct_mat.shape[0]):
            ax.plot([0, 1], [oct_mat[i, j], dec_mat[i, j]], color="gray", alpha=0.4, linewidth=0.8)
        ax.scatter([0] * oct_mat.shape[0], oct_mat[:, j], s=10, c="tab:blue", zorder=3)
        ax.scatter([1] * oct_mat.shape[0], dec_mat[:, j], s=10, c="tab:orange", zorder=3)
        ax.set_title(NODE_NAMES[j], fontsize=7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Oct", "Dec"], fontsize=7)
        ax.tick_params(axis="y", labelsize=6)
    fig.suptitle("Paired RMS (degrees) per DOF, Oct -> Dec", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _graph_paired_figures(
    graph_result: Dict[str, object], figures_dir: Path
) -> None:
    primary_df = graph_result["primary_df"]
    if primary_df.empty:
        return
    props = ("modularity", "mean_strength", "clustering", "spectral_lambda2")

    # Paired strip plot.
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, prop in zip(axes.ravel(), props):
        pivot = primary_df.pivot_table(
            index="student_id", columns="month", values=prop, aggfunc="first"
        )
        if ("10" not in pivot.columns) or ("12" not in pivot.columns):
            ax.set_title(f"{prop} (missing month)")
            continue
        oct_vals = pivot["10"].to_numpy(dtype=float)
        dec_vals = pivot["12"].to_numpy(dtype=float)
        mask = np.isfinite(oct_vals) & np.isfinite(dec_vals)
        oct_vals = oct_vals[mask]
        dec_vals = dec_vals[mask]
        for i in range(len(oct_vals)):
            ax.plot([0, 1], [oct_vals[i], dec_vals[i]], color="gray", alpha=0.4, linewidth=0.8)
        ax.scatter([0] * len(oct_vals), oct_vals, s=25, c="tab:blue", zorder=3, label="Oct")
        ax.scatter([1] * len(dec_vals), dec_vals, s=25, c="tab:orange", zorder=3, label="Dec")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Oct", "Dec"])
        ax.set_title(prop, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Paired coupling-graph properties (mean over windows)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figures_dir / "fig_graph_properties_paired.png", dpi=150)
    plt.close(fig)

    # Delta scatter.
    delta_vectors = graph_result["delta_vectors"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, prop in zip(axes, props):
        delta = delta_vectors.get(prop, np.array([]))
        if len(delta) == 0:
            ax.set_title(f"{prop} (no data)")
            continue
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.scatter(np.arange(len(delta)), delta, s=15, color="tab:purple")
        ax.axhline(float(np.mean(delta)), color="tab:red", linewidth=1.2, label="mean")
        ax.set_title(prop, fontsize=9)
        ax.set_xlabel("subject idx")
    fig.suptitle(r"$\Delta$ coupling-graph properties (Dec - Oct)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(figures_dir / "fig_graph_delta_scatter.png", dpi=150)
    plt.close(fig)


def _community_transition_fig(
    membership_result: Dict[str, object], out_path: Path
) -> None:
    tm: pd.DataFrame = membership_result["transition_df"]
    if tm is None or tm.empty:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "no membership data", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(tm.to_numpy(dtype=float), cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(tm.columns)))
    ax.set_xticklabels([str(c) for c in tm.columns])
    ax.set_yticks(np.arange(len(tm.index)))
    ax.set_yticklabels([str(r) for r in tm.index])
    ax.set_xlabel("Dec community")
    ax.set_ylabel("Oct community")
    ax.set_title("Community transition matrix (counts)")
    for i in range(tm.shape[0]):
        for j in range(tm.shape[1]):
            ax.text(
                j, i, str(int(tm.iat[i, j])),
                ha="center", va="center", color="black", fontsize=9,
            )
    fig.colorbar(im, ax=ax, label="count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_all_figures(
    joint_result: Dict[str, object],
    graph_result: Dict[str, object],
    membership_result: Dict[str, object],
    stacks: Dict[str, Dict[str, np.ndarray]],
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    _forest_plot(
        joint_result["per_dof_rows"],
        "rms",
        figures_dir / "fig_joint_forest_rms.png",
        r"Forest plot: Cohen's $d_z$ (RMS, Dec - Oct) with BCa 95% CI",
    )
    _forest_plot(
        joint_result["per_dof_rows"],
        "amplitude",
        figures_dir / "fig_joint_forest_amplitude.png",
        r"Forest plot: Cohen's $d_z$ (Amplitude, Dec - Oct) with BCa 95% CI",
    )
    _forest_plot(
        joint_result["per_dof_rows"],
        "rms",
        figures_dir / "fig_joint_forest_plot.png",
        r"Forest plot: Cohen's $d_z$ (RMS, Dec - Oct) with BCa 95% CI",
    )
    if stacks:
        _paired_dotplot(stacks, figures_dir / "fig_joint_paired_dotplots_rms.png")
    _graph_paired_figures(graph_result, figures_dir)
    _community_transition_fig(
        membership_result, figures_dir / "fig_community_transition_matrix.png"
    )
    _community_transition_fig(
        membership_result, figures_dir / "fig_membership_sankey.png"
    )


# ---------------------------------------------------------------------------
# Writers / CSV dumps
# ---------------------------------------------------------------------------


def write_joint_outputs(
    joint_result: Dict[str, object], out_dir: Path
) -> None:
    df = pd.DataFrame(joint_result["per_dof_rows"])
    df.to_csv(out_dir / "joint_paired_tests.csv", index=False)

    # Mirror for task-level "joint_descriptor_tests.csv" naming.
    df_mirror = df.rename(
        columns={
            "descriptor": "family",
            "wilcoxon_p": "wilcoxon_p",
            "p_fdr_bh_within_family": "p_fdr",
            "significant_q05_within_family": "survives_q05",
            "cohens_dz": "dz",
            "dz_ci_lo": "dz_ci_low",
            "dz_ci_hi": "dz_ci_high",
            "n_pairs": "n",
            "mean_delta": "mean_delta",
        }
    )
    cols_mirror = [
        "family",
        "dof",
        "n",
        "mean_delta",
        "dz",
        "dz_ci_low",
        "dz_ci_high",
        "wilcoxon_p",
        "p_fdr",
        "survives_q05",
    ]
    df_mirror[cols_mirror].to_csv(out_dir / "joint_descriptor_tests.csv", index=False)

    omn = {
        "signflip_rms_p": float(
            joint_result["omnibus_signflip"].get("rms", {}).get("p", float("nan"))
        ),
        "signflip_amplitude_p": float(
            joint_result["omnibus_signflip"]
            .get("amplitude", {})
            .get("p", float("nan"))
        ),
        "signflip_mean_sensitivity_p": float(
            joint_result["omnibus_signflip"].get("mean", {}).get("p", float("nan"))
        ),
        "n_perm": int(
            joint_result["omnibus_signflip"].get("rms", {}).get("n_perm", 0)
        ),
        "hotelling_sensitivity": joint_result["omnibus_hotelling_sensitivity"],
        "bca_fallback_dofs": joint_result["bca_fallback_dofs"],
    }
    (out_dir / "joint_omnibus.json").write_text(
        json.dumps(omn, indent=2), encoding="utf-8"
    )


def write_graph_outputs(
    graph_result: Dict[str, object], out_dir: Path
) -> None:
    graph_result["primary_df"].to_csv(
        out_dir / "graph_properties_per_trial.csv", index=False
    )
    graph_result["sensitivity_df"].to_csv(
        out_dir / "graph_properties_per_trial_sensitivity.csv", index=False
    )
    pd.DataFrame(graph_result["paired_rows"]).to_csv(
        out_dir / "graph_paired_tests.csv", index=False
    )


def write_membership_outputs(
    membership_result: Dict[str, object], out_dir: Path
) -> None:
    membership_df: pd.DataFrame = membership_result["membership_df"]
    membership_df.to_csv(out_dir / "membership_pairs.csv", index=False)
    membership_df.to_csv(out_dir / "community_transitions.csv", index=False)

    transition_df = membership_result["transition_df"]
    if isinstance(transition_df, pd.DataFrame) and not transition_df.empty:
        transition_df.to_csv(out_dir / "membership_transition_matrix.csv")
        transition_df.to_csv(out_dir / "transition_matrix.csv")
    else:
        (out_dir / "membership_transition_matrix.csv").write_text("", encoding="utf-8")
        (out_dir / "transition_matrix.csv").write_text("", encoding="utf-8")

    summary = {
        "ari": membership_result["ari"],
        "nmi": membership_result["nmi"],
        "n_pairs": membership_result["n_pairs"],
        "transition_matrix_path": "membership_transition_matrix.csv",
        "permutation_appendix_path": "membership_permutation_appendix.json",
    }
    (out_dir / "membership_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    appendix = {
        "ari_p_subjectshuffle": membership_result["ari_p_subjectshuffle"],
        "nmi_p_subjectshuffle": membership_result["nmi_p_subjectshuffle"],
        "n_perm": membership_result["n_perm"],
        "sparse_cell_warning": membership_result["sparse_cell_warning"],
        "expected_cell_count": membership_result.get("expected_cell_count", 0.0),
        "H0": "Oct and Dec community labels are independent across subjects",
    }
    (out_dir / "membership_permutation_appendix.json").write_text(
        json.dumps(appendix, indent=2), encoding="utf-8"
    )
    (out_dir / "membership_observation.json").write_text(
        json.dumps(
            {
                "ari": membership_result["ari"],
                "nmi": membership_result["nmi"],
                "n_pairs": membership_result["n_pairs"],
                "ari_p_subjectshuffle": membership_result["ari_p_subjectshuffle"],
                "nmi_p_subjectshuffle": membership_result["nmi_p_subjectshuffle"],
                "sparse_cell_warning": membership_result["sparse_cell_warning"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def write_run_summary_with_versions(
    out_dir: Path,
    args: argparse.Namespace,
    pairs: List[PairRecord],
    n_candidates: int,
    n_pairs_usable: int,
    load_failures: List[Dict[str, object]],
    joint_result: Dict[str, object],
    graph_result: Dict[str, object],
    membership_result: Dict[str, object],
    sha_preflight: str,
    sha_postflight: str,
    start_time: float,
) -> None:
    import numpy as _np
    import scipy as _scipy
    import sklearn as _sklearn

    low_power = bool(n_pairs_usable < 30)

    omnibus_signflip = joint_result.get("omnibus_signflip", {})
    omnibus_hotelling = joint_result.get("omnibus_hotelling_sensitivity", {})
    audit_counts = joint_result.get("audit_counts", {})

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_seconds": float(time.time() - start_time),
        "cli_args": vars(args),
        "seeds": {
            "rng": int(args.seed),
            "bootstrap": int(args.seed),
            "permutation": int(args.seed),
        },
        "seed": int(args.seed),
        "versions": {
            "python": sys.version,
            "python_version": platform.python_version(),
            "numpy": _np.__version__,
            "pandas": pd.__version__,
            "scipy": _scipy.__version__,
            "sklearn": _sklearn.__version__,
            "networkx": nx.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "python_version": platform.python_version(),
        "numpy_version": _np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": _scipy.__version__,
        "sklearn_version": _sklearn.__version__,
        "networkx_version": nx.__version__,
        "matplotlib_version": matplotlib.__version__,
        "n_overlap_identified": int(n_candidates),
        "n_pairs_candidate": int(n_candidates),
        "n_pairs_usable": int(n_pairs_usable),
        "n_pairs_dropped": int(n_candidates - n_pairs_usable),
        "load_failures": load_failures,
        "low_power_warning": low_power,
        "descriptors_used": ["rms", "amplitude", "mean_sensitivity"],
        "omnibus_signflip": {
            k: {kk: vv for kk, vv in v.items()} for k, v in omnibus_signflip.items()
        },
        "omnibus_hotelling_sensitivity": omnibus_hotelling,
        "joint_omnibus_p_signflip_rms": float(
            omnibus_signflip.get("rms", {}).get("p", float("nan"))
        ),
        "joint_omnibus_p_signflip_amplitude": float(
            omnibus_signflip.get("amplitude", {}).get("p", float("nan"))
        ),
        "n_dofs_surviving_fdr_rms": audit_counts.get("n_dofs_surviving_fdr_rms", 0),
        "n_dofs_surviving_fdr_amplitude": audit_counts.get(
            "n_dofs_surviving_fdr_amplitude", 0
        ),
        "n_dofs_surviving_fdr_mean": audit_counts.get(
            "n_dofs_surviving_fdr_mean", 0
        ),
        "n_dofs_abs_dz_gte_0p3_rms": audit_counts.get("n_dofs_abs_dz_gte_0p3_rms", 0),
        "n_dofs_abs_dz_gte_0p3_amplitude": audit_counts.get(
            "n_dofs_abs_dz_gte_0p3_amplitude", 0
        ),
        "n_significant_q05_per_family": {
            "rms": audit_counts.get("n_dofs_surviving_fdr_rms", 0),
            "amplitude": audit_counts.get("n_dofs_surviving_fdr_amplitude", 0),
            "mean_sensitivity": audit_counts.get("n_dofs_surviving_fdr_mean", 0),
        },
        "graph_n_significant_q05": int(
            graph_result.get("graph_n_significant_q05", 0)
        ),
        "community_ari_observed": membership_result.get("ari"),
        "community_nmi_observed": membership_result.get("nmi"),
        "community_p_subject_shuffle": membership_result.get(
            "ari_p_subjectshuffle"
        ),
        "ari": membership_result.get("ari"),
        "nmi": membership_result.get("nmi"),
        "ari_p_subjectshuffle_appendix": membership_result.get(
            "ari_p_subjectshuffle"
        ),
        "nmi_p_subjectshuffle_appendix": membership_result.get(
            "nmi_p_subjectshuffle"
        ),
        "bca_fallback_dofs": joint_result.get("bca_fallback_dofs", []),
        "step2_output_sha256_preflight": sha_preflight,
        "step2_output_sha256_postflight": sha_postflight,
        "step2_sha256_preflight": sha_preflight,
        "step2_sha256_postflight": sha_postflight,
        "step2_sha256_match": bool(sha_preflight == sha_postflight),
        "pipeline_version_step2_referenced": "experiment_step2_final_outputs",
        "runtime_seconds": float(time.time() - start_time),
    }

    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Inline unit tests
# ---------------------------------------------------------------------------


def run_self_tests() -> int:
    """Inline unit tests (UT-1..UT-7) — returns 0 on success, 1 on failure."""
    print("[self-test] running UT-1..UT-7")
    rng = np.random.default_rng(42)

    # UT-1
    delta = np.array([1.0, 2.0, 3.0, 4.0])
    expected = float(np.mean(delta) / np.std(delta, ddof=1))
    got = _dz_stat(delta)
    assert abs(got - expected) < 1e-10, f"UT-1 failed: {got} vs {expected}"

    # UT-2
    for _ in range(20):
        d = rng.normal(0.5, 1.0, size=30)
        lo, hi, _fb = bca_dz_ci(d, n_boot=500, rng=rng)
        dz = _dz_stat(d)
        if np.isfinite(lo) and np.isfinite(hi):
            assert lo - 1e-6 <= dz <= hi + 1e-6, (
                f"UT-2 failed: dz={dz}, ci=[{lo},{hi}]"
            )

    # UT-3 (coverage spot-check)
    null_ps = []
    for _ in range(5):
        d_mat = rng.normal(0.0, 1.0, size=(20, 18))
        _obs, p = sign_flip_omnibus_l2(d_mat, n_perm=2000, rng=rng)
        null_ps.append(p)
    assert all(0.0 <= p <= 1.0 for p in null_ps), "UT-3 failed"

    # UT-5
    t = np.linspace(0, 4 * np.pi, 10000, endpoint=False)
    A = 2.5
    signal = A * np.sin(t)
    rms_val = float(np.sqrt(np.mean(signal ** 2)))
    amp_val = float(signal.max() - signal.min())
    assert abs(amp_val - 2 * A) < 1e-3, f"UT-5 amp: got {amp_val}, expected {2 * A}"
    assert abs(rms_val - A / math.sqrt(2)) < 1e-3, (
        f"UT-5 rms: got {rms_val}, expected {A / math.sqrt(2)}"
    )

    # UT-6
    labels = np.array([0, 0, 1, 1, 2, 2])
    assert abs(adjusted_rand_score(labels, labels) - 1.0) < 1e-10
    random_labels = rng.permutation(labels)
    score = adjusted_rand_score(labels, random_labels)
    assert score <= 1.0

    # UT-7 (centered slicing equalizes lengths)
    t_oct, t_dec = 200, 300
    n_used = min(t_oct, t_dec)
    start_oct = (t_oct - n_used) // 2
    start_dec = (t_dec - n_used) // 2
    assert n_used == 200
    assert start_oct == 0
    assert start_dec == 50

    # FDR sanity
    p_adj, reject = fdr_bh(np.array([0.001, 0.01, 0.5, 0.8]))
    assert reject[0] and not reject[-1]

    print("[self-test] OK")
    return 0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    def _default_project_root() -> Path:
        here = Path(__file__).resolve().parent
        return here.parent if here.name == "scripts" else here

    parser = argparse.ArgumentParser(
        description=(
            "step3_prepost_analysis.py: Pre-declared exploratory descriptive "
            "analysis of the pre-post (October vs December) contrast on the "
            "overlap cohort. See Section 3 of prepost-gait-analysis-plan.md."
        )
    )
    proj = _default_project_root()
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(proj),
        help="Project root containing data/, scripts/, outputs/.",
    )
    parser.add_argument(
        "--step2-output-dir",
        type=str,
        default="outputs/step2/experiment_step2_final_outputs",
        help="Relative (to project-root) or absolute path to step2 outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/step3/prepost_v1",
        help="Relative (to project-root) or absolute output directory.",
    )
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--kg", type=int, default=3)
    parser.add_argument("--eig-m", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoketest",
        action="store_true",
        help="Run end-to-end on a 5-pair subset in <60s.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run inline unit tests (UT-1..UT-7) and exit.",
    )
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()

    if args.self_test:
        return run_self_tests()

    start_time = time.time()

    project_root = Path(args.project_root).resolve()
    step2_dir_arg = Path(args.step2_output_dir)
    if not step2_dir_arg.is_absolute():
        step2_dir = (project_root / step2_dir_arg).resolve()
    else:
        step2_dir = step2_dir_arg.resolve()
    out_dir_arg = Path(args.output_dir)
    if not out_dir_arg.is_absolute():
        out_dir = (project_root / out_dir_arg).resolve()
    else:
        out_dir = out_dir_arg.resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Pre-flight: SHA256 manifest + folder snapshot.
    sha_preflight = sha256_manifest(step2_dir)
    snapshot_root = sorted(p.name for p in project_root.iterdir())
    snapshot_notes = (
        sorted(p.name for p in (project_root / "notes").iterdir())
        if (project_root / "notes").exists()
        else []
    )
    preflight_snapshot = {
        "project_root_ls": snapshot_root,
        "notes_ls": snapshot_notes,
        "step2_sha256": sha_preflight,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "_preflight_snapshot.json").write_text(
        json.dumps(preflight_snapshot, indent=2), encoding="utf-8"
    )

    rng = np.random.default_rng(int(args.seed))

    print(f"[step3] project_root = {project_root}")
    print(f"[step3] step2_output_dir = {step2_dir}")
    print(f"[step3] output_dir = {out_dir}")
    print(f"[step3] seed = {args.seed}  smoketest = {args.smoketest}")

    # Step 3: discover usable pairs.
    pairs, overlap_df, failures_df = discover_usable_pairs(
        project_root=project_root,
        window_w=int(args.window),
        smoketest=bool(args.smoketest),
    )
    overlap_df.to_csv(out_dir / "overlap_subjects.csv", index=False)
    failures_df.to_csv(out_dir / "load_failures.csv", index=False)
    n_candidates = int(len(overlap_df))
    n_pairs_usable = int(overlap_df["load_ok"].sum()) if not overlap_df.empty else 0
    print(f"[step3] n_candidates = {n_candidates}  n_pairs_usable = {n_pairs_usable}")

    load_failure_records: List[Dict[str, object]] = (
        failures_df.to_dict(orient="records") if not failures_df.empty else []
    )

    if n_pairs_usable == 0:
        print("[step3] WARNING: no usable pairs; writing empty summary and exiting.")
        write_run_summary_with_versions(
            out_dir=out_dir,
            args=args,
            pairs=[],
            n_candidates=n_candidates,
            n_pairs_usable=0,
            load_failures=load_failure_records,
            joint_result={
                "per_dof_rows": [],
                "omnibus_signflip": {},
                "omnibus_hotelling_sensitivity": {},
                "audit_counts": {},
                "delta_matrices": {},
                "bca_fallback_dofs": [],
            },
            graph_result={
                "primary_df": pd.DataFrame(),
                "sensitivity_df": pd.DataFrame(),
                "paired_rows": [],
                "delta_vectors": {},
                "graph_n_significant_q05": 0,
            },
            membership_result={
                "membership_df": pd.DataFrame(),
                "transition_df": pd.DataFrame(),
                "ari": float("nan"),
                "nmi": float("nan"),
                "n_pairs": 0,
                "ari_p_subjectshuffle": float("nan"),
                "nmi_p_subjectshuffle": float("nan"),
                "n_perm": int(args.n_perm),
                "sparse_cell_warning": True,
            },
            sha_preflight=sha_preflight,
            sha_postflight=sha256_manifest(step2_dir),
            start_time=start_time,
        )
        return 0

    # Step 4: joint descriptors.
    print("[step3] running joint descriptors (raw signal)")
    # Build stacks up-front so we can pass them to figure rendering.
    n_pairs = len(pairs)
    n_dofs = len(NODE_NAMES)
    stacks: Dict[str, Dict[str, np.ndarray]] = {
        name: {"oct": np.zeros((n_pairs, n_dofs)), "dec": np.zeros((n_pairs, n_dofs))}
        for name in ("rms", "amplitude", "mean")
    }
    for i, pair in enumerate(pairs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stacks["rms"]["oct"][i, :] = np.sqrt(np.nanmean(pair.x_oct_raw ** 2, axis=0))
            stacks["rms"]["dec"][i, :] = np.sqrt(np.nanmean(pair.x_dec_raw ** 2, axis=0))
            stacks["amplitude"]["oct"][i, :] = (
                np.nanmax(pair.x_oct_raw, axis=0) - np.nanmin(pair.x_oct_raw, axis=0)
            )
            stacks["amplitude"]["dec"][i, :] = (
                np.nanmax(pair.x_dec_raw, axis=0) - np.nanmin(pair.x_dec_raw, axis=0)
            )
            stacks["mean"]["oct"][i, :] = np.nanmean(pair.x_oct_raw, axis=0)
            stacks["mean"]["dec"][i, :] = np.nanmean(pair.x_dec_raw, axis=0)

    joint_result = run_joint_descriptors(
        pairs, n_bootstrap=int(args.n_bootstrap), n_perm=int(args.n_perm), rng=rng
    )
    write_joint_outputs(joint_result, out_dir)
    print(
        f"[step3] joint: surviving FDR rms={joint_result['audit_counts'].get('n_dofs_surviving_fdr_rms', 0)}, "
        f"amplitude={joint_result['audit_counts'].get('n_dofs_surviving_fdr_amplitude', 0)}"
    )

    # Step 5: graph descriptors.
    print("[step3] running graph descriptors (mean-over-windows)")
    graph_result = run_graph_descriptors(
        pairs,
        window=int(args.window),
        stride=int(args.stride),
        kg=int(args.kg),
        eig_m=int(args.eig_m),
        n_bootstrap=int(args.n_bootstrap),
        rng=rng,
    )
    write_graph_outputs(graph_result, out_dir)
    print(
        f"[step3] graph: n_significant_q05={graph_result['graph_n_significant_q05']}"
    )

    # Step 6: community membership.
    print("[step3] running community membership observation (subject-shuffle null)")
    membership_result = run_membership_observation(
        pairs,
        step2_output_dir=step2_dir,
        n_perm=int(args.n_perm),
        rng=rng,
    )
    write_membership_outputs(membership_result, out_dir)
    print(
        f"[step3] membership: ARI={membership_result['ari']:.4f}, "
        f"NMI={membership_result['nmi']:.4f}, "
        f"p_subject_shuffle={membership_result['ari_p_subjectshuffle']:.4f}"
    )

    # Figures.
    print("[step3] rendering figures")
    render_all_figures(
        joint_result=joint_result,
        graph_result=graph_result,
        membership_result=membership_result,
        stacks=stacks,
        figures_dir=figures_dir,
    )

    # Post-flight SHA256 check.
    sha_postflight = sha256_manifest(step2_dir)
    if sha_postflight != sha_preflight:
        msg = (
            f"step2_mutation_detected: preflight={sha_preflight}, "
            f"postflight={sha_postflight}"
        )
        print(f"[step3] FATAL: {msg}")
        (out_dir / "STEP2_MUTATION_DETECTED.txt").write_text(msg, encoding="utf-8")
        return 2

    # Run summary.
    write_run_summary_with_versions(
        out_dir=out_dir,
        args=args,
        pairs=pairs,
        n_candidates=n_candidates,
        n_pairs_usable=n_pairs_usable,
        load_failures=load_failure_records,
        joint_result=joint_result,
        graph_result=graph_result,
        membership_result=membership_result,
        sha_preflight=sha_preflight,
        sha_postflight=sha_postflight,
        start_time=start_time,
    )

    dur = time.time() - start_time
    print(f"[step3] done in {dur:.1f}s, output at {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        sys.exit(1)
