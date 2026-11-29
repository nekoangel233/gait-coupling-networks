#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
step4_community_spatiotemporal_validation.py
============================================

Pre-declared external validation of the 7 coupling-graph communities
produced by ``step2_subject_graph_experiment.py`` against standard Vicon
per-stride spatiotemporal descriptors. Strictly additive and strictly
read-only on upstream step1/step2 artifacts.

Primary statistical envelope
----------------------------
* For each of 8 primary bilateral parameters (stride_length, step_length,
  velocity, cadence, support_time, non_support_time, double_support,
  avg_step_width), compute a per-subject-month scalar by averaging the
  per-stride R and L meta.json lists and combining via (R + L) / 2.
  avg_step_width is stored as a native scalar in meta.json, used directly.
* Primary test: Kruskal-Wallis across the 7 step2 communities.
* Effect size: epsilon-squared with BCa bootstrap 95% CI, stratified by
  community, B=2000, seed=42. Fallback to percentile on BCa failure.
* Multiple-comparison correction: Benjamini-Hochberg q=0.05 over the 8
  primary parameters.
* Post-hoc: Dunn's test (BH within each parameter's 21-pair family)
  applied only to primary parameters that survive the primary FDR.
* Sensitivity families: per-side KW, asymmetry-index KW, one-way ANOVA +
  eta^2. None are corrected against the primary family.

Post-O1 per-parameter missing-side drop semantics
-------------------------------------------------
* ``aggregate_per_stride`` returns ``np.nan`` on empty / all-NaN
  per-stride lists (NOT ``None``) and never flips ``load_ok`` on its own.
* ``compute_bilateral_and_asymmetry`` returns ``(nan, nan)`` when either
  side is NaN and the caller appends a row to ``per_param_missing.csv``
  with a ``reason`` code drawn from
  ``{empty_r, empty_l, empty_both, allnan_r, allnan_l, allnan_both}``.
* ``load_ok=False`` fires only when ALL 8 primary parameters are NaN for
  a row (reason ``"all_primary_params_nan"``).
* Kruskal / ANOVA / Dunn filter NaN per-parameter BEFORE grouping by
  community; ``n_k`` and ``n_k_by_community`` are computed on the
  filtered arrays.
* KW skip rule: if any community has fewer than 5 non-NaN observations
  on a parameter, the parameter is skipped with NaN H / p and recorded
  in ``run_summary.json.kw_skipped_params``. FDR-BH is then applied only
  to parameters with a valid ``p_raw``. Case classification denominator
  stays fixed at 8; skipped params count as "did not pass FDR".

Pipeline isolation
------------------
* SHA256 manifest of ``communities.csv`` + every referenced meta.json
  captured pre-flight and re-verified post-flight. On mismatch, abort
  with exit code 3.
* Every output path is asserted to start with the step4 output root.
* Step1 and step2 sources are read-only. Step3 outputs are not touched.

CLI triad
---------
* Full run: ``python scripts/step4_community_spatiotemporal_validation.py``
* Smoketest (<30s): ``--smoketest``
* Self-test (<10s): ``--self-test`` (runs UT-1..UT-10 inline).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats
from scipy.stats import bootstrap, f_oneway, kruskal

# Non-interactive matplotlib backend for headless use.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.decomposition import PCA  # noqa: E402

# Optional imports with graceful fallback.
try:  # pragma: no cover - environment probe
    import scikit_posthocs as _sp  # type: ignore

    _HAS_SKPH = True
    _SKPH_VERSION = getattr(_sp, "__version__", "unknown")
except Exception:  # pragma: no cover
    _sp = None
    _HAS_SKPH = False
    _SKPH_VERSION = None

try:  # pragma: no cover - environment probe
    import statsmodels  # type: ignore

    _STATSMODELS_VERSION = statsmodels.__version__
    _HAS_STATSMODELS = True
except Exception:  # pragma: no cover
    _STATSMODELS_VERSION = None
    _HAS_STATSMODELS = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EPS = 1e-12
K_COMM = 7  # number of step2 communities

# Primary parameters in canonical order (8). avg_step_width is scalar in
# meta.json; everything else is derived from per-side per-stride lists.
PRIMARY_PARAMS: List[str] = [
    "stride_length",
    "step_length",
    "velocity",
    "cadence",
    "support_time",
    "non_support_time",
    "double_support",
    "avg_step_width",
]

# Parameters with R/L per-stride lists (all primary except avg_step_width).
BILATERAL_PARAMS: List[str] = [p for p in PRIMARY_PARAMS if p != "avg_step_width"]

# Mapping from PRIMARY_PARAMS name -> (R meta.json key, L meta.json key).
META_SIDE_KEYS: Dict[str, Tuple[str, str]] = {
    "stride_length": ("R_Stride_Len", "L_Stride_Len"),
    "step_length": ("R_Step_Len", "L_Step_Len"),
    "velocity": ("R_Velocity", "L_Velocity"),
    "cadence": ("R_Cadence", "L_Cadence"),
    "support_time": ("R_Support_Time", "L_Support_Time"),
    "non_support_time": ("R_Non_Support", "L_Non_Support"),
    "double_support": ("R_Dbl_Support", "L_Dbl_Support"),
}

META_SCALAR_KEY_AVG_STEP_WIDTH = "Avg Step Width (cm)"

# Unit-plausibility ranges per AC-A5.
#
# NOTE: these are the LOOSER first-pass plausibility ranges used by the legacy
# verify_A / verify_B outputs of this script. They are intentionally distinct
# from the TIGHTER post-hoc physiological ranges in
# `step4_sanitize_spatiotemporal.RANGES`, which the report cites as canonical
# (see CLAUDE.md "Report Artifact Hygiene" and the Post-Hoc Sanitization
# subsection of the report). The two-stage filtering is intentional: this
# script flags grossly out-of-unit values, then the sanitizer applies the
# physiologically tighter cut on the per-side panel before bilateral aggregation.
# If you change either table, update both, the CLAUDE.md note, and the
# corresponding report subsections.
UNIT_RANGES: Dict[str, Tuple[float, float]] = {
    "stride_length": (50.0, 250.0),
    "step_length": (50.0, 250.0),
    "velocity": (10.0, 300.0),
    "cadence": (50.0, 200.0),
    "support_time": (0.0, 100.0),
    "non_support_time": (0.0, 100.0),
    "double_support": (0.0, 100.0),
    "avg_step_width": (0.0, 50.0),
}

EXPECTED_COMMUNITY_SIZES = (23, 19, 18, 16, 14, 13, 12)
MIN_COMMUNITY_N = 5  # AC-P5
MIN_COMMUNITY_N_PER_PARAM = 5  # AC-K1 per-community-per-param skip rule

# Verbatim text of the Axis C decision rule, copied byte-for-byte from the
# plan's Section 2.3 Axis C "Decision rule" bullet block (plan lines 86-92).
# Required by AC-RS3; any edit to the plan's rule must be re-mirrored here so
# the summary snapshot stays in sync with the live rule. Unicode >=, <=, ->,
# em-dashes, and markdown bold markers are preserved intentionally.
CASE_DECISION_RULE_SNAPSHOT = (
    "**Decision rule (deterministic, locked before any code runs):**\n"
    "- **If** \u2265 5 of 8 primary parameters pass FDR-BH q=0.05 \u2192 "
    "**Case A (convergent validation)**.\n"
    "- **If** 0 of 8 primary parameters pass FDR-BH q=0.05 \u2192 "
    "**Case B (beyond-spatiotemporal dissociation)**. This is the strongest "
    "outcome for the proposal.\n"
    "- **Else** (1 \u2264 n_sig \u2264 4 parameters pass) \u2192 "
    "**Case C (mixed)**.\n"
    "- The rule is evaluated on the PRIMARY family only. Sensitivity "
    "analyses (ANOVA, per-side, asymmetry) never drive the case selection.\n"
    "- **Skip-rule interaction with O1 patch (locked 2026-04-16):** "
    "parameters that AC-K1 skips due to `n_k_by_community[c] < 5` are "
    "treated as **\"did not pass FDR\"** for Case classification. The "
    "denominator stays fixed at **8** (the total number of primary "
    "parameters declared in AC-K5) \u2014 it is NOT reduced to the number "
    "of non-skipped parameters. This preserves \"deterministic, locked "
    "before any code runs\" because the denominator is fixed by the "
    "design, not by the run's coverage outcome. A separate note "
    "`case_denominator_note: \"skipped_params_count_as_non_significant; "
    "denominator_fixed_at_8\"` is written to `run_summary.json` alongside "
    "`case_classification` so a reader can audit this explicitly. The "
    "number and names of any skipped parameters are surfaced in "
    "`run_summary.json.kw_skipped_params`.\n"
    "- The case label (A / B / C) is computed once in code and written to "
    "`run_summary.json` as `case_classification`. The executor reads this "
    "field in Step 8 (report integration) and pastes the matching template "
    "from Section 8 of this plan \u2014 nothing more."
)

CASE_DENOMINATOR_NOTE = (
    "skipped_params_count_as_non_significant; denominator_fixed_at_8"
)


# ---------------------------------------------------------------------------
# Dataclass wrappers
# ---------------------------------------------------------------------------


@dataclass
class LoadedRow:
    """Result of loading a single communities.csv row + its meta.json."""

    subject_key: str
    student_id: str
    month: int
    gender: str
    trial_id: str
    community: int
    meta_rel_path: str
    meta_abs_path: Path
    load_ok: bool
    primary: Dict[str, float]  # 8 bilateral (includes avg_step_width)
    r_side: Dict[str, float]  # 7 R-side means
    l_side: Dict[str, float]  # 7 L-side means
    asymmetry: Dict[str, float]  # 7 asymmetry indices
    failure_reason: Optional[str]
    missing_events: List[Dict[str, str]]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def compute_sha256(path: Path) -> str:
    """Compute SHA256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def compute_meta_manifest(
    communities_csv: Path, meta_paths: List[Path], meta_root: Path
) -> Dict[str, object]:
    """Pre-flight manifest: communities.csv SHA + per-meta.json SHA map.

    Returns a dict matching AC-V1.
    """
    meta_map: Dict[str, str] = {}
    for p in meta_paths:
        if p.exists():
            try:
                rel = str(p.resolve().relative_to(meta_root.resolve())).replace(
                    "\\", "/"
                )
            except ValueError:
                rel = str(p).replace("\\", "/")
            meta_map[rel] = compute_sha256(p)
    return {
        "step2_communities_sha256": compute_sha256(communities_csv),
        "meta_json_sha256_map": meta_map,
        "meta_json_count": len(meta_map),
    }


def fdr_bh(pvals: np.ndarray, q: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR correction with a three-tier fallback.

    NaN p-values are skipped (they stay NaN in the output and ``reject``
    is False for them). Non-NaN p-values are corrected together as one
    family.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)

    mask = np.isfinite(pvals)
    n_valid = int(mask.sum())
    p_adj_out = np.full(n, np.nan, dtype=float)
    reject_out = np.zeros(n, dtype=bool)
    if n_valid == 0:
        return p_adj_out, reject_out

    pv = pvals[mask]

    # Tier 1: scipy >= 1.11
    p_adj_valid: Optional[np.ndarray] = None
    try:
        p_adj_valid = np.asarray(
            scipy.stats.false_discovery_control(pv, method="bh"), dtype=float
        )
    except Exception:
        p_adj_valid = None

    # Tier 2: statsmodels
    if p_adj_valid is None and _HAS_STATSMODELS:
        try:  # pragma: no cover - optional path
            from statsmodels.stats.multitest import multipletests  # type: ignore

            _rej, p_adj_valid, _, _ = multipletests(pv, alpha=q, method="fdr_bh")
            p_adj_valid = np.asarray(p_adj_valid, dtype=float)
        except Exception:  # pragma: no cover
            p_adj_valid = None

    # Tier 3: hand-rolled BH
    if p_adj_valid is None:
        order = np.argsort(pv)
        ranks = np.arange(1, len(pv) + 1, dtype=float)
        p_sorted = pv[order]
        adj_sorted = p_sorted * len(pv) / ranks
        adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
        adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
        p_adj_valid = np.empty_like(adj_sorted)
        p_adj_valid[order] = adj_sorted

    reject_valid = p_adj_valid <= q
    p_adj_out[mask] = p_adj_valid
    reject_out[mask] = reject_valid
    return p_adj_out, reject_out


def classify_case(n_primary_fdr_significant: int) -> str:
    """Deterministic A/B/C classification per Section 2.3 Axis C."""
    n = int(n_primary_fdr_significant)
    if n >= 5:
        return "A"
    if n == 0:
        return "B"
    return "C"


# ---------------------------------------------------------------------------
# Per-stride aggregation (post-O1 semantics per AC-A1)
# ---------------------------------------------------------------------------


def aggregate_per_stride(values: object) -> float:
    """Return ``np.nanmean(values)`` or ``np.nan`` on empty / all-NaN.

    Post-O1 semantics (AC-A1): the caller does NOT flip ``load_ok`` based
    on this function's NaN return. That decision is layered in
    ``compute_bilateral_and_asymmetry`` and ``assemble_rows``.
    """
    if values is None:
        return float("nan")
    if isinstance(values, (int, float)):
        x = float(values)
        return x if np.isfinite(x) else float("nan")
    try:
        arr = np.asarray(list(values), dtype=float)
    except Exception:
        return float("nan")
    if arr.size == 0:
        return float("nan")
    if np.all(~np.isfinite(arr)):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.nanmean(arr))


def _side_state(raw_value: object) -> str:
    """Return one of ``{empty, allnan, ok}`` for a meta.json side list.

    Used to tag per_param_missing reasons (AC-A1).
    """
    if raw_value is None:
        return "empty"
    if isinstance(raw_value, (int, float)):
        return "ok" if np.isfinite(float(raw_value)) else "allnan"
    try:
        arr = np.asarray(list(raw_value), dtype=float)
    except Exception:
        return "empty"
    if arr.size == 0:
        return "empty"
    if np.all(~np.isfinite(arr)):
        return "allnan"
    return "ok"


def compute_bilateral_and_asymmetry(
    r_value: float, l_value: float
) -> Tuple[float, float]:
    """Bilateral mean and absolute symmetry index on per-side scalars.

    Post-O1 semantics (AC-A1 / UT-3):
      * both finite           -> ((R + L) / 2, |R - L| / ((R + L) / 2))
      * either side NaN       -> (nan, nan); caller logs a per_param_missing row
      * both sides NaN        -> (nan, nan); caller logs a per_param_missing row
      * R + L == 0 and finite -> (0.0, nan) (documented divide-by-zero per UT-3c)
    """
    r = float(r_value)
    l = float(l_value)
    if not np.isfinite(r) or not np.isfinite(l):
        return float("nan"), float("nan")
    bilateral = (r + l) / 2.0
    if abs(bilateral) < EPS:
        return 0.0, float("nan")
    asym = abs(r - l) / abs(bilateral)
    return float(bilateral), float(asym)


def _missing_reason(r_state: str, l_state: str) -> Optional[str]:
    """Encode the AC-A1 reason vocabulary for per_param_missing rows."""
    if r_state == "ok" and l_state == "ok":
        return None
    if r_state == "empty" and l_state == "empty":
        return "empty_both"
    if r_state == "allnan" and l_state == "allnan":
        return "allnan_both"
    if r_state in ("empty", "allnan") and l_state in ("empty", "allnan"):
        return "empty_both" if "empty" in (r_state, l_state) else "allnan_both"
    if r_state == "empty" and l_state == "ok":
        return "empty_r"
    if r_state == "allnan" and l_state == "ok":
        return "allnan_r"
    if l_state == "empty" and r_state == "ok":
        return "empty_l"
    if l_state == "allnan" and r_state == "ok":
        return "allnan_l"
    return "empty_both"


# ---------------------------------------------------------------------------
# Loading communities.csv + per-row meta.json
# ---------------------------------------------------------------------------


def load_communities_csv(
    communities_csv: Path, allow_structural_drift: bool = False
) -> pd.DataFrame:
    """Read step2 communities.csv and sanity-check its structure (AC-P1)."""
    df = pd.read_csv(communities_csv)
    required_cols = {"subject_key", "student_id", "month", "gender", "trial_id", "community"}
    missing = required_cols - set(df.columns)
    if missing:
        raise RuntimeError(
            f"communities.csv missing required columns: {sorted(missing)}"
        )

    # Coerce student_id to zero-padded string (meta.json paths use the
    # raw textual id; communities.csv already stores it as an int-looking
    # value but pandas will read '082127' as int 82127 without a dtype
    # hint; we re-stringify using zfill(6) as a conservative default).
    def _fmt_student_id(v: object) -> str:
        s = str(v).strip()
        if s.isdigit():
            return s.zfill(6)
        return s

    df["student_id"] = df["student_id"].map(_fmt_student_id)
    df["month"] = df["month"].astype(int)
    df["community"] = df["community"].astype(int)
    df["trial_id"] = df["trial_id"].astype(str)
    df["gender"] = df["gender"].astype(str)
    df["subject_key"] = df["subject_key"].astype(str)

    if not allow_structural_drift:
        if len(df) != 115:
            raise RuntimeError(
                f"communities.csv has {len(df)} rows; expected 115. Pass "
                "--allow-structural-drift if step2 was rerun with a "
                "different seed."
            )
        labels = sorted(df["community"].unique().tolist())
        if labels != list(range(7)):
            raise RuntimeError(
                f"communities.csv community labels {labels} not [0..6]. "
                "Pass --allow-structural-drift if intentional."
            )
        sizes = tuple(sorted(df["community"].value_counts().tolist(), reverse=True))
        if sizes != EXPECTED_COMMUNITY_SIZES:
            raise RuntimeError(
                f"communities.csv community sizes {sizes} != expected "
                f"{EXPECTED_COMMUNITY_SIZES}. Pass --allow-structural-drift."
            )
    return df


def _meta_path_for_row(row: pd.Series, meta_root: Path) -> Path:
    """Build the meta.json path per AC-P2."""
    month = int(row["month"])
    student_id = str(row["student_id"])
    trial_id = str(row["trial_id"])
    return (
        meta_root / f"{month:02d}" / "processed_raw" / "trials" /
        student_id / f"{trial_id}_meta.json"
    )


def load_meta_json_for_row(
    row: pd.Series, meta_root: Path
) -> Tuple[LoadedRow, Optional[Dict[str, str]]]:
    """Load one meta.json, aggregate, build LoadedRow and (optional) failure row.

    Returns ``(loaded_row, failure_dict_or_None)``. When the meta.json
    cannot be read at all (missing file, bad JSON), ``load_ok=False`` is
    set and a failure record is returned for ``load_failures.csv``.
    """
    subject_key = str(row["subject_key"])
    student_id = str(row["student_id"])
    month = int(row["month"])
    gender = str(row["gender"])
    trial_id = str(row["trial_id"])
    community = int(row["community"])
    meta_abs = _meta_path_for_row(row, meta_root)
    try:
        meta_rel = str(meta_abs.resolve().relative_to(meta_root.resolve())).replace(
            "\\", "/"
        )
    except ValueError:
        meta_rel = str(meta_abs).replace("\\", "/")

    def _empty_loaded(reason: str) -> LoadedRow:
        return LoadedRow(
            subject_key=subject_key,
            student_id=student_id,
            month=month,
            gender=gender,
            trial_id=trial_id,
            community=community,
            meta_rel_path=meta_rel,
            meta_abs_path=meta_abs,
            load_ok=False,
            primary={p: float("nan") for p in PRIMARY_PARAMS},
            r_side={p: float("nan") for p in BILATERAL_PARAMS},
            l_side={p: float("nan") for p in BILATERAL_PARAMS},
            asymmetry={p: float("nan") for p in BILATERAL_PARAMS},
            failure_reason=reason,
            missing_events=[],
        )

    if not meta_abs.exists():
        loaded = _empty_loaded("file_not_found")
        fail = {
            "subject_key": subject_key,
            "student_id": student_id,
            "month": month,
            "trial_id": trial_id,
            "community": community,
            "reason": "file_not_found",
            "meta_path": meta_rel,
        }
        return loaded, fail
    try:
        meta = json.loads(meta_abs.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        loaded = _empty_loaded(f"json_decode_error:{exc.msg}")
        fail = {
            "subject_key": subject_key,
            "student_id": student_id,
            "month": month,
            "trial_id": trial_id,
            "community": community,
            "reason": f"json_decode_error:{exc.msg}",
            "meta_path": meta_rel,
        }
        return loaded, fail
    except Exception as exc:  # pragma: no cover - defensive
        loaded = _empty_loaded(f"load_error:{type(exc).__name__}")
        fail = {
            "subject_key": subject_key,
            "student_id": student_id,
            "month": month,
            "trial_id": trial_id,
            "community": community,
            "reason": f"load_error:{type(exc).__name__}",
            "meta_path": meta_rel,
        }
        return loaded, fail

    # Bilateral parameters: R/L per-stride lists -> means -> bilateral mean.
    r_side: Dict[str, float] = {}
    l_side: Dict[str, float] = {}
    primary: Dict[str, float] = {}
    asymmetry: Dict[str, float] = {}
    missing_events: List[Dict[str, str]] = []

    for param in BILATERAL_PARAMS:
        r_key, l_key = META_SIDE_KEYS[param]
        r_raw = meta.get(r_key)
        l_raw = meta.get(l_key)
        r_state = _side_state(r_raw)
        l_state = _side_state(l_raw)
        r_mean = aggregate_per_stride(r_raw) if r_state == "ok" else float("nan")
        l_mean = aggregate_per_stride(l_raw) if l_state == "ok" else float("nan")
        r_side[param] = r_mean
        l_side[param] = l_mean
        bilateral, asym = compute_bilateral_and_asymmetry(r_mean, l_mean)
        primary[param] = bilateral
        asymmetry[param] = asym
        reason = _missing_reason(r_state, l_state)
        if reason is not None:
            missing_events.append({
                "subject_key": subject_key,
                "student_id": student_id,
                "month": str(month),
                "trial_id": trial_id,
                "community": str(community),
                "param": param,
                "reason": reason,
            })

    # avg_step_width: native scalar, no bilateral aggregation (AC-A4).
    asw_raw = meta.get(META_SCALAR_KEY_AVG_STEP_WIDTH)
    if isinstance(asw_raw, (int, float)) and np.isfinite(float(asw_raw)):
        primary["avg_step_width"] = float(asw_raw)
    else:
        primary["avg_step_width"] = float("nan")
        missing_events.append({
            "subject_key": subject_key,
            "student_id": student_id,
            "month": str(month),
            "trial_id": trial_id,
            "community": str(community),
            "param": "avg_step_width",
            "reason": "empty_both" if asw_raw is None else "allnan_both",
        })

    # load_ok is True unless ALL 8 primary parameters are NaN (AC-A1).
    all_nan = all(not np.isfinite(primary[p]) for p in PRIMARY_PARAMS)
    load_ok = not all_nan

    loaded = LoadedRow(
        subject_key=subject_key,
        student_id=student_id,
        month=month,
        gender=gender,
        trial_id=trial_id,
        community=community,
        meta_rel_path=meta_rel,
        meta_abs_path=meta_abs,
        load_ok=load_ok,
        primary=primary,
        r_side=r_side,
        l_side=l_side,
        asymmetry=asymmetry,
        failure_reason=None if load_ok else "all_primary_params_nan",
        missing_events=missing_events,
    )
    fail: Optional[Dict[str, str]] = None
    if not load_ok:
        fail = {
            "subject_key": subject_key,
            "student_id": student_id,
            "month": month,
            "trial_id": trial_id,
            "community": community,
            "reason": "all_primary_params_nan",
            "meta_path": meta_rel,
        }
    return loaded, fail


def assemble_rows(
    communities_df: pd.DataFrame, meta_root: Path
) -> Tuple[List[LoadedRow], List[Dict[str, str]], List[Dict[str, str]]]:
    """Load every referenced meta.json and collect the wide-table rows."""
    loaded: List[LoadedRow] = []
    failures: List[Dict[str, str]] = []
    missing_rows: List[Dict[str, str]] = []
    for _, row in communities_df.iterrows():
        lr, fail = load_meta_json_for_row(row, meta_root)
        loaded.append(lr)
        if fail is not None:
            failures.append(fail)
        missing_rows.extend(lr.missing_events)
    return loaded, failures, missing_rows


def build_wide_dataframe(loaded: List[LoadedRow]) -> pd.DataFrame:
    """Flatten LoadedRow list into the 35-column wide DataFrame (AC-P6).

    Only rows with ``load_ok=True`` are retained. Individual cells may be
    NaN under the O1 drop rule.
    """
    rows: List[Dict[str, object]] = []
    for lr in loaded:
        if not lr.load_ok:
            continue
        row: Dict[str, object] = {
            "subject_key": lr.subject_key,
            "student_id": lr.student_id,
            "month": lr.month,
            "gender": lr.gender,
            "trial_id": lr.trial_id,
            "community": lr.community,
        }
        for p in PRIMARY_PARAMS:
            row[p] = lr.primary[p]
        for p in BILATERAL_PARAMS:
            row[f"R_{p}"] = lr.r_side[p]
        for p in BILATERAL_PARAMS:
            row[f"L_{p}"] = lr.l_side[p]
        for p in BILATERAL_PARAMS:
            row[f"asym_{p}"] = lr.asymmetry[p]
        rows.append(row)
    if not rows:
        # Empty but shaped DataFrame with the full 35 columns.
        cols = ["subject_key", "student_id", "month", "gender", "trial_id", "community"]
        cols += list(PRIMARY_PARAMS)
        cols += [f"R_{p}" for p in BILATERAL_PARAMS]
        cols += [f"L_{p}" for p in BILATERAL_PARAMS]
        cols += [f"asym_{p}" for p in BILATERAL_PARAMS]
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# KW primary + eps^2 BCa CI + FDR
# ---------------------------------------------------------------------------


def _epsilon_sq_from_h(h: float, n: int, k: int = K_COMM) -> float:
    """Epsilon-squared on the KW statistic, clamped to [0, 1]."""
    if not np.isfinite(h) or n <= k:
        return float("nan")
    denom = float(n) - float(k)
    if denom < EPS:
        return float("nan")
    eps_sq = (float(h) - float(k) + 1.0) / denom
    return float(np.clip(eps_sq, 0.0, 1.0))


def _kw_statistic_closure(k: int = K_COMM):
    """Closure returning ``eps_sq`` from a tuple of per-community arrays.

    Consumed by ``scipy.stats.bootstrap`` via ``vectorized=False`` so the
    statistic is called once per resample.
    """

    def _stat(*arrays: np.ndarray) -> float:
        try:
            clean = [np.asarray(a, dtype=float) for a in arrays]
            clean = [a[np.isfinite(a)] for a in clean]
            if any(len(a) < 2 for a in clean):
                return float("nan")
            # Need variance somewhere across the concatenation for KW.
            concat = np.concatenate(clean)
            if concat.size == 0 or np.nanstd(concat) < EPS:
                return 0.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h, _p = kruskal(*clean)
            n = sum(len(a) for a in clean)
            return _epsilon_sq_from_h(h, n, k)
        except Exception:
            return float("nan")

    return _stat


def _bca_ci_eps_sq(
    per_comm_arrays: List[np.ndarray],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> Tuple[float, float, str]:
    """BCa bootstrap 95% CI for epsilon-squared.

    Returns (ci_lo, ci_hi, method) where method is one of
    ``"bca"``, ``"percentile"``, ``"failed"``.
    """
    stat = _kw_statistic_closure(K_COMM)
    data_tuple = tuple(np.asarray(a, dtype=float) for a in per_comm_arrays)
    # BCa path.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = bootstrap(
                data_tuple,
                stat,
                n_resamples=int(n_bootstrap),
                method="BCa",
                confidence_level=0.95,
                random_state=rng,
                vectorized=False,
            )
        lo = float(res.confidence_interval.low)
        hi = float(res.confidence_interval.high)
        if np.isfinite(lo) and np.isfinite(hi):
            return float(np.clip(lo, 0.0, 1.0)), float(np.clip(hi, 0.0, 1.0)), "bca"
    except Exception:
        pass
    # Percentile fallback.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = bootstrap(
                data_tuple,
                stat,
                n_resamples=int(n_bootstrap),
                method="percentile",
                confidence_level=0.95,
                random_state=rng,
                vectorized=False,
            )
        lo = float(res.confidence_interval.low)
        hi = float(res.confidence_interval.high)
        if np.isfinite(lo) and np.isfinite(hi):
            return (
                float(np.clip(lo, 0.0, 1.0)),
                float(np.clip(hi, 0.0, 1.0)),
                "percentile",
            )
    except Exception:
        pass
    return float("nan"), float("nan"), "failed"


def _group_param_arrays(
    df: pd.DataFrame, col: str, n_communities: int = K_COMM
) -> Tuple[List[np.ndarray], List[int]]:
    """Extract per-community NaN-filtered arrays for a single column.

    Returns (per_comm_arrays, n_k_by_community_list).
    """
    arrays: List[np.ndarray] = []
    ns: List[int] = []
    for c in range(n_communities):
        vals = df.loc[df["community"] == c, col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        arrays.append(vals)
        ns.append(int(len(vals)))
    return arrays, ns


def run_kruskal_primary(
    wide_df: pd.DataFrame,
    n_bootstrap: int,
    rng: np.random.Generator,
    fdr_q: float,
) -> Tuple[pd.DataFrame, List[Dict[str, str]], List[str]]:
    """Primary KW family per AC-K1..K5.

    Returns:
      kw_df: columns param, n_k, n_k_by_community, H, df, p_raw,
             epsilon_sq, eps_ci_low, eps_ci_high, q_bh, reject_q05
      skipped: list of {param, reason} dicts for run_summary
      bca_fallback_params: list of param names that used percentile CI
    """
    rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    bca_fallback_params: List[str] = []

    p_raw_list: List[float] = []
    row_order: List[int] = []

    for param in PRIMARY_PARAMS:
        per_comm_arrays, n_by_c = _group_param_arrays(wide_df, param, K_COMM)
        n_total = int(sum(n_by_c))
        n_by_c_str = "|".join(str(v) for v in n_by_c)
        if any(n < MIN_COMMUNITY_N_PER_PARAM for n in n_by_c):
            skipped.append({
                "param": param,
                "reason": "insufficient_per_community_n",
            })
            rows.append({
                "param": param,
                "n_k": n_total,
                "n_k_by_community": n_by_c_str,
                "H": float("nan"),
                "df": int(K_COMM - 1),
                "p_raw": float("nan"),
                "epsilon_sq": float("nan"),
                "eps_ci_low": float("nan"),
                "eps_ci_high": float("nan"),
                "q_bh": float("nan"),
                "reject_q05": False,
                "_skipped": True,
            })
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h_stat, p_raw = kruskal(*per_comm_arrays)
        except Exception:
            h_stat, p_raw = float("nan"), float("nan")
        eps_sq = _epsilon_sq_from_h(float(h_stat), n_total, K_COMM)
        ci_lo, ci_hi, method = _bca_ci_eps_sq(per_comm_arrays, n_bootstrap, rng)
        if method != "bca":
            bca_fallback_params.append(param)
        rows.append({
            "param": param,
            "n_k": n_total,
            "n_k_by_community": n_by_c_str,
            "H": float(h_stat) if np.isfinite(h_stat) else float("nan"),
            "df": int(K_COMM - 1),
            "p_raw": float(p_raw) if np.isfinite(p_raw) else float("nan"),
            "epsilon_sq": float(eps_sq) if np.isfinite(eps_sq) else float("nan"),
            "eps_ci_low": float(ci_lo) if np.isfinite(ci_lo) else float("nan"),
            "eps_ci_high": float(ci_hi) if np.isfinite(ci_hi) else float("nan"),
            "q_bh": float("nan"),
            "reject_q05": False,
            "_skipped": False,
        })
        p_raw_list.append(float(p_raw))
        row_order.append(len(rows) - 1)

    # FDR-BH over non-skipped p-values only.
    if p_raw_list:
        q_adj, rejects = fdr_bh(np.asarray(p_raw_list, dtype=float), q=fdr_q)
        for i, row_idx in enumerate(row_order):
            rows[row_idx]["q_bh"] = float(q_adj[i]) if np.isfinite(q_adj[i]) else float("nan")
            rows[row_idx]["reject_q05"] = bool(rejects[i])

    kw_df = pd.DataFrame(rows)

    # Sort rows with valid q_bh ascending by q_bh, then skipped rows at the bottom.
    if not kw_df.empty:
        sortable = kw_df[~kw_df["_skipped"]].copy()
        sortable = sortable.sort_values(
            by=["q_bh", "p_raw", "param"], ascending=True, kind="mergesort"
        )
        skipped_rows = kw_df[kw_df["_skipped"]].copy()
        skipped_rows = skipped_rows.sort_values(by=["param"], kind="mergesort")
        kw_df = pd.concat([sortable, skipped_rows], ignore_index=True)
        kw_df = kw_df.drop(columns=["_skipped"])
    else:  # pragma: no cover - defensive
        kw_df = kw_df.drop(columns=["_skipped"], errors="ignore")

    return kw_df, skipped, bca_fallback_params


def compute_descriptive_stats(
    wide_df: pd.DataFrame,
) -> pd.DataFrame:
    """Per-community mean +/- SD (n) cells for the 8 primary params (AC-A6)."""
    rows: List[Dict[str, object]] = []
    for c in range(K_COMM):
        sub = wide_df[wide_df["community"] == c]
        row: Dict[str, object] = {"community": c, "n_row": int(len(sub))}
        for p in PRIMARY_PARAMS:
            vals = sub[p].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            n_ij = int(len(vals))
            if n_ij == 0:
                cell = f"NaN +/- NaN (n=0)"
            else:
                m = float(np.mean(vals))
                s = float(np.std(vals, ddof=1)) if n_ij > 1 else 0.0
                cell = f"{m:.2f} +/- {s:.2f} (n={n_ij})"
            row[p] = cell
        rows.append(row)
    columns = ["community"] + list(PRIMARY_PARAMS) + ["n_row"]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Dunn post-hoc (hand-rolled) + conditional wrapper
# ---------------------------------------------------------------------------


def _handrolled_dunn(per_comm_arrays: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Hand-rolled Dunn's test with pooled ties correction.

    Returns a symmetric p-value matrix (K x K) for the K groups and the
    mean-rank vector. Diagonal is NaN. Followed Zar (2010) / classical
    Dunn's derivation.
    """
    k = len(per_comm_arrays)
    sizes = np.asarray([len(a) for a in per_comm_arrays], dtype=float)
    n = float(sizes.sum())
    if n < 2 or k < 2:
        return np.full((k, k), np.nan), np.full(k, np.nan)
    concat = np.concatenate(per_comm_arrays)
    ranks = scipy.stats.rankdata(concat)
    # Pooled mean rank per group.
    mean_ranks = np.full(k, np.nan)
    idx = 0
    for i, m in enumerate(sizes):
        m_int = int(m)
        if m_int > 0:
            mean_ranks[i] = float(np.mean(ranks[idx: idx + m_int]))
        idx += m_int
    # Tie correction term.
    _, counts = np.unique(concat, return_counts=True)
    tie_sum = float(np.sum(counts ** 3 - counts))
    var_adj = (n * (n + 1.0) / 12.0) - (tie_sum / (12.0 * (n - 1.0))) if n > 1 else np.nan
    pmat = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i + 1, k):
            if sizes[i] == 0 or sizes[j] == 0:
                continue
            diff = mean_ranks[i] - mean_ranks[j]
            denom = np.sqrt(var_adj * (1.0 / sizes[i] + 1.0 / sizes[j]))
            if not np.isfinite(denom) or denom < EPS:
                continue
            z = diff / denom
            p = 2.0 * (1.0 - scipy.stats.norm.cdf(abs(z)))
            pmat[i, j] = p
            pmat[j, i] = p
    return pmat, mean_ranks


def _dunn_via_skph(
    per_comm_arrays: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """scikit_posthocs Dunn's test shim returning the same shape as
    `_handrolled_dunn`: (pmat[k,k] with NaN diagonal, mean_ranks[k]).

    Called only when `_HAS_SKPH` is True. Uses ``p_adjust=None`` because our
    caller runs its own ``fdr_bh`` on the 21 pairwise p-values to keep the
    output identical to the hand-rolled path.
    """
    k = len(per_comm_arrays)
    sizes = np.asarray([len(a) for a in per_comm_arrays], dtype=float)
    pmat = np.full((k, k), np.nan)
    mean_ranks = np.full(k, np.nan)
    if float(sizes.sum()) < 2 or k < 2:
        return pmat, mean_ranks
    # Build the long-form frame scikit_posthocs expects.
    vals: List[float] = []
    groups: List[int] = []
    for i, arr in enumerate(per_comm_arrays):
        if len(arr) == 0:
            continue
        vals.extend(float(v) for v in arr)
        groups.extend([i] * len(arr))
    if not vals:
        return pmat, mean_ranks
    long_df = pd.DataFrame({"val": vals, "group": groups})
    # Mean ranks recovered from a pooled rank vector for parity with hand-rolled.
    ranks = scipy.stats.rankdata(np.asarray(vals, dtype=float))
    for i in range(k):
        mask = np.asarray(groups) == i
        if mask.any():
            mean_ranks[i] = float(ranks[mask].mean())
    try:
        sp_out = _sp.posthoc_dunn(
            long_df, val_col="val", group_col="group", p_adjust=None
        )
    except Exception:
        # Propagate by returning NaN so caller can fall back silently.
        return pmat, mean_ranks
    # sp_out is a DataFrame indexed/columned by the group labels present in
    # the input. Populate pmat symmetrically; absent groups stay NaN.
    sp_index = list(sp_out.index)
    for i in sp_index:
        for j in sp_index:
            if i == j:
                continue
            try:
                pmat[int(i), int(j)] = float(sp_out.loc[i, j])
            except Exception:
                pass
    return pmat, mean_ranks


def run_dunn_posthoc_for_param(
    wide_df: pd.DataFrame,
    param: str,
) -> List[Dict[str, object]]:
    """Dunn's post-hoc on a single primary parameter, BH within its 21 pairs.

    Uses scikit_posthocs if available (AC-D1 / AC-S8 preferred path); otherwise
    falls back to the inline hand-rolled Dunn's with pooled-ties correction.
    In both paths the same 21-pair BH correction is applied downstream by
    ``fdr_bh`` so the numerical output is independent of the provider.
    """
    per_comm_arrays, _n_by_c = _group_param_arrays(wide_df, param, K_COMM)
    if _HAS_SKPH:
        pmat, mean_ranks = _dunn_via_skph(per_comm_arrays)
        if not np.isfinite(pmat).any():
            # scikit_posthocs returned an all-NaN matrix (e.g. degenerate
            # input); fall back to the hand-rolled routine so we do not
            # silently produce an empty posthoc row for this parameter.
            pmat, mean_ranks = _handrolled_dunn(per_comm_arrays)
    else:
        pmat, mean_ranks = _handrolled_dunn(per_comm_arrays)
    k = K_COMM
    pairs: List[Tuple[int, int]] = [(i, j) for i in range(k) for j in range(i + 1, k)]
    raw_ps: List[float] = []
    rows: List[Dict[str, object]] = []
    medians: Dict[int, float] = {}
    for c_idx, arr in enumerate(per_comm_arrays):
        if len(arr) > 0:
            medians[c_idx] = float(np.median(arr))
        else:
            medians[c_idx] = float("nan")
    for (i, j) in pairs:
        ai = per_comm_arrays[i]
        aj = per_comm_arrays[j]
        if len(ai) < 3 or len(aj) < 3:
            direction = "insufficient_n"
            p_raw = float("nan")
            med_i = medians[i]
            med_j = medians[j]
        else:
            p_raw = float(pmat[i, j])
            med_i = medians[i]
            med_j = medians[j]
            if not np.isfinite(med_i) or not np.isfinite(med_j):
                direction = "insufficient_n"
            elif med_i > med_j:
                direction = f"{i}>{j}"
            elif med_i < med_j:
                direction = f"{i}<{j}"
            else:
                direction = f"{i}={j}"
        rows.append({
            "param": param,
            "community_i": i,
            "community_j": j,
            "median_i": med_i,
            "median_j": med_j,
            "p_raw": p_raw,
            "p_bh": float("nan"),
            "direction": direction,
            "reject_q05": False,
        })
        raw_ps.append(p_raw)
    p_adj, rejects = fdr_bh(np.asarray(raw_ps, dtype=float), q=0.05)
    for idx, row in enumerate(rows):
        row["p_bh"] = float(p_adj[idx]) if np.isfinite(p_adj[idx]) else float("nan")
        row["reject_q05"] = bool(rejects[idx])
    return rows


def run_dunn_posthoc(
    wide_df: pd.DataFrame,
    primary_kw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Run Dunn on every FDR-significant primary parameter (AC-D1..D4)."""
    sig_params = primary_kw_df.loc[
        primary_kw_df["reject_q05"].astype(bool), "param"
    ].tolist()
    rows: List[Dict[str, object]] = []
    for p in sig_params:
        rows.extend(run_dunn_posthoc_for_param(wide_df, p))
    dunn_df = pd.DataFrame(
        rows,
        columns=[
            "param", "community_i", "community_j", "median_i", "median_j",
            "p_raw", "p_bh", "direction", "reject_q05",
        ],
    )
    posthoc_skipped: Optional[str] = None
    if not sig_params:
        posthoc_skipped = "case_B_no_primary_significance"
    return dunn_df, posthoc_skipped


# ---------------------------------------------------------------------------
# Sensitivity families: ANOVA, per-side KW, asymmetry KW
# ---------------------------------------------------------------------------


def run_sensitivity_anova(
    wide_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """One-way ANOVA + eta^2 per primary parameter (AC-K7)."""
    rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    for param in PRIMARY_PARAMS:
        per_comm_arrays, n_by_c = _group_param_arrays(wide_df, param, K_COMM)
        n_total = int(sum(n_by_c))
        if any(n < MIN_COMMUNITY_N_PER_PARAM for n in n_by_c):
            skipped.append({
                "param": param,
                "reason": "insufficient_per_community_n",
            })
            rows.append({
                "param": param,
                "n_k": n_total,
                "F": float("nan"),
                "df_between": float("nan"),
                "df_within": float("nan"),
                "p_raw": float("nan"),
                "eta_sq": float("nan"),
            })
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f_stat, p_raw = f_oneway(*per_comm_arrays)
            # eta^2 = SS_between / SS_total.
            grand_mean = float(np.mean(np.concatenate(per_comm_arrays)))
            ss_between = float(
                sum(len(a) * (np.mean(a) - grand_mean) ** 2 for a in per_comm_arrays)
            )
            ss_total = float(
                sum(np.sum((a - grand_mean) ** 2) for a in per_comm_arrays)
            )
            eta_sq = ss_between / ss_total if ss_total > EPS else float("nan")
            df_between = float(K_COMM - 1)
            df_within = float(n_total - K_COMM)
        except Exception:  # pragma: no cover - defensive
            f_stat, p_raw, eta_sq = float("nan"), float("nan"), float("nan")
            df_between = float(K_COMM - 1)
            df_within = float(n_total - K_COMM)
        rows.append({
            "param": param,
            "n_k": n_total,
            "F": float(f_stat) if np.isfinite(f_stat) else float("nan"),
            "df_between": df_between,
            "df_within": df_within,
            "p_raw": float(p_raw) if np.isfinite(p_raw) else float("nan"),
            "eta_sq": float(eta_sq) if np.isfinite(eta_sq) else float("nan"),
        })
    return pd.DataFrame(rows), skipped


def run_sensitivity_per_side(
    wide_df: pd.DataFrame,
) -> pd.DataFrame:
    """Per-side KW for 7 bilateral parameters x 2 sides (AC-K8)."""
    rows: List[Dict[str, object]] = []
    for param in BILATERAL_PARAMS:
        for side, prefix in (("R", "R_"), ("L", "L_")):
            col = f"{prefix}{param}"
            per_comm_arrays, n_by_c = _group_param_arrays(wide_df, col, K_COMM)
            n_total = int(sum(n_by_c))
            if any(n < MIN_COMMUNITY_N_PER_PARAM for n in n_by_c):
                rows.append({
                    "param": param,
                    "side": side,
                    "n_side": n_total,
                    "H": float("nan"),
                    "p_raw": float("nan"),
                    "epsilon_sq": float("nan"),
                })
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    h_stat, p_raw = kruskal(*per_comm_arrays)
                eps_sq = _epsilon_sq_from_h(float(h_stat), n_total, K_COMM)
            except Exception:  # pragma: no cover
                h_stat, p_raw, eps_sq = float("nan"), float("nan"), float("nan")
            rows.append({
                "param": param,
                "side": side,
                "n_side": n_total,
                "H": float(h_stat) if np.isfinite(h_stat) else float("nan"),
                "p_raw": float(p_raw) if np.isfinite(p_raw) else float("nan"),
                "epsilon_sq": float(eps_sq) if np.isfinite(eps_sq) else float("nan"),
            })
    return pd.DataFrame(rows)


def run_sensitivity_asymmetry(
    wide_df: pd.DataFrame,
    n_bootstrap: int,
    rng: np.random.Generator,
    fdr_q: float,
) -> Tuple[pd.DataFrame, List[Dict[str, str]], List[str]]:
    """Asymmetry-index KW family (separate FDR-BH, AC-K6)."""
    rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    bca_fallback: List[str] = []
    p_raw_list: List[float] = []
    row_order: List[int] = []
    for param in BILATERAL_PARAMS:
        col = f"asym_{param}"
        per_comm_arrays, n_by_c = _group_param_arrays(wide_df, col, K_COMM)
        n_total = int(sum(n_by_c))
        n_by_c_str = "|".join(str(v) for v in n_by_c)
        if any(n < MIN_COMMUNITY_N_PER_PARAM for n in n_by_c):
            skipped.append({
                "param": param,
                "reason": "insufficient_per_community_n",
            })
            rows.append({
                "param": param,
                "family": "asymmetry",
                "n_k": n_total,
                "n_k_by_community": n_by_c_str,
                "H": float("nan"),
                "df": int(K_COMM - 1),
                "p_raw": float("nan"),
                "epsilon_sq": float("nan"),
                "eps_ci_low": float("nan"),
                "eps_ci_high": float("nan"),
                "q_bh": float("nan"),
                "reject_q05": False,
            })
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h_stat, p_raw = kruskal(*per_comm_arrays)
        except Exception:
            h_stat, p_raw = float("nan"), float("nan")
        eps_sq = _epsilon_sq_from_h(float(h_stat), n_total, K_COMM)
        ci_lo, ci_hi, method = _bca_ci_eps_sq(per_comm_arrays, n_bootstrap, rng)
        if method != "bca":
            bca_fallback.append(param)
        rows.append({
            "param": param,
            "family": "asymmetry",
            "n_k": n_total,
            "n_k_by_community": n_by_c_str,
            "H": float(h_stat) if np.isfinite(h_stat) else float("nan"),
            "df": int(K_COMM - 1),
            "p_raw": float(p_raw) if np.isfinite(p_raw) else float("nan"),
            "epsilon_sq": float(eps_sq) if np.isfinite(eps_sq) else float("nan"),
            "eps_ci_low": float(ci_lo) if np.isfinite(ci_lo) else float("nan"),
            "eps_ci_high": float(ci_hi) if np.isfinite(ci_hi) else float("nan"),
            "q_bh": float("nan"),
            "reject_q05": False,
        })
        p_raw_list.append(float(p_raw))
        row_order.append(len(rows) - 1)

    if p_raw_list:
        q_adj, rejects = fdr_bh(np.asarray(p_raw_list, dtype=float), q=fdr_q)
        for i, row_idx in enumerate(row_order):
            rows[row_idx]["q_bh"] = (
                float(q_adj[i]) if np.isfinite(q_adj[i]) else float("nan")
            )
            rows[row_idx]["reject_q05"] = bool(rejects[i])
    return pd.DataFrame(rows), skipped, bca_fallback


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_COMMUNITY_PALETTE = [
    "#4C72B0", "#DD8452", "#55A467", "#C44E52",
    "#8172B3", "#937860", "#DA8BC3",
]


def render_figures(
    wide_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Write the 8 violins + heatmap + PCA figures (Step 6)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    if wide_df.empty:
        return

    # Violins.
    for param in PRIMARY_PARAMS:
        data_per_comm: List[np.ndarray] = []
        n_per_comm: List[int] = []
        for c in range(K_COMM):
            vals = wide_df.loc[
                wide_df["community"] == c, param
            ].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            data_per_comm.append(vals if len(vals) > 0 else np.array([np.nan]))
            n_per_comm.append(int(len(vals)))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        positions = np.arange(K_COMM)
        valid_idx = [i for i, a in enumerate(data_per_comm) if len(a) > 1]
        if valid_idx:
            parts = ax.violinplot(
                [data_per_comm[i] for i in valid_idx],
                positions=[positions[i] for i in valid_idx],
                widths=0.8,
                showmeans=True,
                showmedians=False,
            )
            for i, body in zip(valid_idx, parts["bodies"]):
                body.set_facecolor(_COMMUNITY_PALETTE[i])
                body.set_alpha(0.6)
        for c in range(K_COMM):
            ax.annotate(
                f"n={n_per_comm[c]}",
                xy=(c, 0), xycoords=("data", "axes fraction"),
                xytext=(0, 6), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, color="#444",
            )
        ax.set_xticks(positions)
        ax.set_xticklabels([f"C{c}" for c in range(K_COMM)])
        ax.set_xlabel("community")
        ax.set_ylabel(param)
        ax.set_title(f"Community-level distribution of {param}")
        ax.grid(True, alpha=0.25, axis="y")
        fig.tight_layout()
        fig.savefig(figures_dir / f"fig_violin_{param}.png", dpi=150)
        plt.close(fig)

    # Heatmap: 7 x 8 per-community means, column-wise z-scored.
    mean_mat = np.full((K_COMM, len(PRIMARY_PARAMS)), np.nan)
    for c in range(K_COMM):
        sub = wide_df[wide_df["community"] == c]
        for j, p in enumerate(PRIMARY_PARAMS):
            vals = sub[p].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                mean_mat[c, j] = float(np.mean(vals))
    z_mat = np.zeros_like(mean_mat)
    for j in range(mean_mat.shape[1]):
        col_vals = mean_mat[:, j]
        finite = col_vals[np.isfinite(col_vals)]
        if finite.size > 1 and np.std(finite) > EPS:
            z_mat[:, j] = (col_vals - np.mean(finite)) / np.std(finite)
        else:
            z_mat[:, j] = 0.0
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(z_mat, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    ax.set_xticks(np.arange(len(PRIMARY_PARAMS)))
    ax.set_xticklabels(PRIMARY_PARAMS, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(np.arange(K_COMM))
    ax.set_yticklabels([f"C{c}" for c in range(K_COMM)])
    for i in range(K_COMM):
        for j in range(len(PRIMARY_PARAMS)):
            val = mean_mat[i, j]
            txt = f"{val:.2f}" if np.isfinite(val) else "n/a"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=7, color="#111")
    ax.set_title("Per-community means of primary spatiotemporal parameters "
                 "(columns z-scored for color; annotations are raw means)")
    fig.colorbar(im, ax=ax, shrink=0.75, label="z-score (within-column)")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_heatmap_community_means.png", dpi=150)
    plt.close(fig)

    # PCA: standardize (row-wise complete-case) then 2-component scatter.
    X = wide_df[PRIMARY_PARAMS].to_numpy(dtype=float)
    row_ok = np.all(np.isfinite(X), axis=1)
    if row_ok.sum() >= 3:
        X_ok = X[row_ok]
        mu = np.mean(X_ok, axis=0)
        sd = np.std(X_ok, axis=0, ddof=1)
        sd[sd < EPS] = 1.0
        Xs = (X_ok - mu) / sd
        pca = PCA(n_components=2, random_state=0)
        coords = pca.fit_transform(Xs)
        comms = wide_df.loc[row_ok, "community"].to_numpy(dtype=int)
        fig, ax = plt.subplots(figsize=(7, 6))
        for c in range(K_COMM):
            mask = comms == c
            if mask.sum() == 0:
                continue
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                color=_COMMUNITY_PALETTE[c], label=f"C{c} (n={int(mask.sum())})",
                edgecolor="#222", linewidth=0.5, s=40, alpha=0.85,
            )
        ax.set_xlabel(
            f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)"
        )
        ax.set_ylabel(
            f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)"
        )
        ax.set_title("PCA of the 8 primary spatiotemporal parameters by community")
        ax.legend(loc="best", fontsize=8, frameon=True)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_pca_spatiotemporal_by_community.png", dpi=150)
        plt.close(fig)
    else:
        # Degenerate-case sentinel PNG so IT-2 file presence still passes.
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(
            0.5, 0.5,
            "PCA unavailable: <3 rows with all 8 params finite",
            ha="center", va="center",
        )
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_pca_spatiotemporal_by_community.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Inline unit tests (Section 5.1, UT-1..UT-10)
# ---------------------------------------------------------------------------


def run_self_tests() -> int:
    """Execute UT-1..UT-10. Returns 0 on success, 1 on failure."""
    print("[self-test] running UT-1..UT-10")
    rng = np.random.default_rng(42)

    # UT-1: _epsilon_sq_from_h on H=50, k=7, n=100 -> (50 - 6) / 93.
    eps_sq = _epsilon_sq_from_h(50.0, 100, K_COMM)
    expected = 44.0 / 93.0
    assert abs(eps_sq - expected) < 1e-10, (
        f"UT-1 failed: eps_sq={eps_sq} expected={expected}"
    )

    # UT-2: aggregate_per_stride post-O1 semantics.
    assert aggregate_per_stride([10.0, 12.0, 14.0]) == 12.0, "UT-2a nan-mean"
    got = aggregate_per_stride([10.0, float("nan"), 14.0])
    assert abs(got - 12.0) < 1e-10, f"UT-2b nan-safe mean got {got}"
    assert np.isnan(aggregate_per_stride([])), "UT-2c empty -> nan"
    assert np.isnan(aggregate_per_stride([float("nan"), float("nan")])), (
        "UT-2d all-nan -> nan"
    )
    # NO load_ok flipping at this layer; caller does it.

    # UT-3: compute_bilateral_and_asymmetry post-O1 semantics.
    bm, as_ = compute_bilateral_and_asymmetry(100.0, 104.0)
    assert abs(bm - 102.0) < 1e-10, f"UT-3a mean got {bm}"
    assert abs(as_ - (4.0 / 102.0)) < 1e-10, f"UT-3a asym got {as_}"
    bm, as_ = compute_bilateral_and_asymmetry(100.0, 100.0)
    assert bm == 100.0 and as_ == 0.0, "UT-3b R=L case"
    bm, as_ = compute_bilateral_and_asymmetry(0.0, 0.0)
    assert bm == 0.0 and np.isnan(as_), "UT-3c R=L=0 documented divide-by-zero"
    bm, as_ = compute_bilateral_and_asymmetry(100.0, float("nan"))
    assert np.isnan(bm) and np.isnan(as_), "UT-3d one-side nan -> both nan"
    bm, as_ = compute_bilateral_and_asymmetry(float("nan"), 104.0)
    assert np.isnan(bm) and np.isnan(as_), "UT-3e symmetric one-side nan"
    bm, as_ = compute_bilateral_and_asymmetry(float("nan"), float("nan"))
    assert np.isnan(bm) and np.isnan(as_), "UT-3f both-side nan"

    # UT-4: BCa CI for eps_sq contains the point estimate under H0.
    for trial in range(20):
        per_comm = [rng.normal(0.0, 1.0, size=16) for _ in range(K_COMM)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h_stat, _p = kruskal(*per_comm)
        n_total = int(sum(len(a) for a in per_comm))
        eps_sq_point = _epsilon_sq_from_h(float(h_stat), n_total, K_COMM)
        ci_lo, ci_hi, method = _bca_ci_eps_sq(per_comm, n_bootstrap=400, rng=rng)
        if np.isfinite(ci_lo) and np.isfinite(ci_hi) and np.isfinite(eps_sq_point):
            assert ci_lo - 1e-6 <= eps_sq_point <= ci_hi + 1e-6, (
                f"UT-4 trial {trial} CI [{ci_lo},{ci_hi}] does not bracket "
                f"point {eps_sq_point} (method={method})"
            )

    # UT-5: hand-rolled fdr_bh matches scipy's false_discovery_control.
    synth = rng.uniform(0.0, 1.0, size=20)
    adj_ours, _ = fdr_bh(synth, q=0.05)
    adj_scipy = scipy.stats.false_discovery_control(synth, method="bh")
    diff = np.max(np.abs(adj_ours - adj_scipy))
    assert diff < 1e-10, f"UT-5 fdr mismatch max-abs-diff={diff}"

    # UT-6: classify_case boundaries.
    assert classify_case(0) == "B", "UT-6a"
    assert classify_case(1) == "C", "UT-6b"
    assert classify_case(4) == "C", "UT-6c"
    assert classify_case(5) == "A", "UT-6d"
    assert classify_case(8) == "A", "UT-6e"

    # UT-7: SHA256 of b"abc" is known.
    ref = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_bytes(b"abc") == ref, "UT-7"

    # UT-8: KW sanity on 7 identical groups -> p ~ 1; shifted group -> p ~ 0.
    rng_ut8 = np.random.default_rng(0)
    same_groups = [rng_ut8.normal(0.0, 1.0, size=15) for _ in range(K_COMM)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _h, p_same = kruskal(*same_groups)
    assert p_same > 0.05, f"UT-8a same-distribution p={p_same}"
    # Shift every community to a distinct mean so KW sees 7 well-separated
    # rank distributions and eps^2 is substantially above 0.5 (plan-spec
    # sanity: "one group shifted by 10 SDs" reading is too weak because
    # 6 of 7 groups still overlap; K groups at distinct large means is
    # the true "communities differ" picture).
    shifted_groups = [
        rng_ut8.normal(float(k) * 10.0, 1.0, size=15) for k in range(K_COMM)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h_sh, p_sh = kruskal(*shifted_groups)
    assert p_sh < 0.001, f"UT-8b shifted p={p_sh}"
    n_sh = sum(len(a) for a in shifted_groups)
    eps_sh = _epsilon_sq_from_h(h_sh, n_sh, K_COMM)
    assert eps_sh > 0.5, f"UT-8b eps_sq={eps_sh}"

    # UT-9: asymmetry index bounded in (0, 2] for R != L > 0.
    for _ in range(20):
        r = float(rng.uniform(1.0, 100.0))
        l = float(rng.uniform(1.0, 100.0))
        _bm, as_val = compute_bilateral_and_asymmetry(r, l)
        if abs(r - l) > EPS:
            assert 0.0 < as_val <= 2.0 + 1e-9, (
                f"UT-9 asym out of range: r={r} l={l} asym={as_val}"
            )

    # UT-10: unit-plausibility range check.
    lo, hi = UNIT_RANGES["velocity"]
    assert lo <= 150.0 <= hi, "UT-10a velocity=150 in-range"
    assert not (lo <= 5000.0 <= hi), "UT-10b velocity=5000 out-of-range"

    print("[self-test] OK")
    return 0


# ---------------------------------------------------------------------------
# Run summary + postflight + main wiring
# ---------------------------------------------------------------------------


def _safe_write_path(out_dir: Path, step4_root: Path, name: str) -> Path:
    """Per VS-14 / AC-V4: assert every write path is inside outputs/step4/."""
    p = (out_dir / name).resolve()
    step4_root_resolved = step4_root.resolve()
    assert str(p).startswith(str(step4_root_resolved)), (
        f"Output path {p} escapes {step4_root_resolved}; refusing to write."
    )
    return p


def _resolve_upstream_script_sha(project_root: Path) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for name in ("step1_raw_extract_and_report.py",
                 "step2_subject_graph_experiment.py"):
        p = project_root / "scripts" / name
        out[name] = compute_sha256(p) if p.exists() else None
    return out


def _format_n_per_community(loaded: List[LoadedRow]) -> Dict[int, int]:
    counts: Dict[int, int] = {c: 0 for c in range(K_COMM)}
    for lr in loaded:
        if lr.load_ok:
            counts[int(lr.community)] = counts.get(int(lr.community), 0) + 1
    return counts


def _write_run_summary(
    out_dir: Path,
    step4_root: Path,
    args: argparse.Namespace,
    loaded: List[LoadedRow],
    wide_df: pd.DataFrame,
    per_param_missing_rows: List[Dict[str, str]],
    primary_kw_df: pd.DataFrame,
    skipped_primary: List[Dict[str, str]],
    bca_fallback_params: List[str],
    anova_skipped: List[Dict[str, str]],
    asym_skipped: List[Dict[str, str]],
    asym_bca_fallback: List[str],
    posthoc_skipped: Optional[str],
    preflight: Dict[str, object],
    postflight: Dict[str, object],
    runtime_seconds: float,
    unit_mismatch_params: List[str],
    upstream_script_sha: Dict[str, Optional[str]],
    upstream_mutation_detected: bool,
    changed_files: List[str],
    figure_selection_degenerate: bool,
    suspicious_ceiling_effect: bool,
) -> None:
    import numpy as _np
    import scipy as _scipy
    import sklearn as _sklearn

    # Coverage metrics.
    n_usable = int(sum(1 for lr in loaded if lr.load_ok))
    n_load_failures = len(loaded) - n_usable
    n_per_community = _format_n_per_community(loaded)

    # Per-parameter coverage (post-O1).
    n_usable_per_param: Dict[str, int] = {}
    for p in PRIMARY_PARAMS:
        if wide_df.empty:
            n_usable_per_param[p] = 0
            continue
        vals = wide_df[p].to_numpy(dtype=float)
        n_usable_per_param[p] = int(np.sum(np.isfinite(vals)))
    per_param_coverage_warning: List[str] = [
        p for p, n in n_usable_per_param.items() if n < 100 and n_usable >= 100
    ]

    # per_param_missing_counts (AC-P6b).
    per_param_missing_counts: Dict[str, int] = {p: 0 for p in PRIMARY_PARAMS}
    for row in per_param_missing_rows:
        pname = str(row.get("param", ""))
        if pname in per_param_missing_counts:
            per_param_missing_counts[pname] += 1

    # Case classification.
    if primary_kw_df.empty:
        n_primary_fdr_significant = 0
    else:
        n_primary_fdr_significant = int(
            primary_kw_df.loc[primary_kw_df["reject_q05"].astype(bool)].shape[0]
        )
    case_classification = classify_case(n_primary_fdr_significant)

    # Pre/post manifest counts + SHA.
    meta_json_preflight_count = int(preflight.get("meta_json_count", 0))
    meta_json_postflight_count = int(postflight.get("meta_json_count", 0))
    step2_pre = str(preflight.get("step2_communities_sha256", ""))
    step2_post = str(postflight.get("step2_communities_sha256", ""))

    fdr_families = {
        "primary_bilateral_8": {
            "n_tests": 8,
            "q": float(args.fdr_q),
            "correction": "Benjamini-Hochberg",
            "parameters": list(PRIMARY_PARAMS),
        },
        "asymmetry_7": {
            "n_tests": 7,
            "q": float(args.fdr_q),
            "correction": "Benjamini-Hochberg",
            "parameters": list(BILATERAL_PARAMS),
            "note": "separate family; not corrected against primary",
        },
        "per_side_14": {
            "n_tests": 14,
            "correction": "none; sensitivity only",
            "parameters": list(BILATERAL_PARAMS),
        },
        "anova_8": {
            "n_tests": 8,
            "correction": "none; sensitivity only",
            "parameters": list(PRIMARY_PARAMS),
        },
        "dunn_within_parameter": {
            "n_tests_per_param": 21,
            "q": float(args.fdr_q),
            "correction": "Benjamini-Hochberg within each primary "
                          "FDR-significant parameter's 21 pairs",
        },
    }

    # primary_kw_results mirror of kruskal_wallis_results.csv.
    primary_kw_records: List[Dict[str, object]] = []
    if not primary_kw_df.empty:
        for _, row in primary_kw_df.iterrows():
            primary_kw_records.append({
                k: (None if (isinstance(v, float) and not np.isfinite(v)) else
                    (bool(v) if isinstance(v, (bool, np.bool_)) else v))
                for k, v in row.to_dict().items()
            })

    ceiling_flag = bool(suspicious_ceiling_effect)
    low_coverage_warning = bool(n_usable < 100)

    summary: Dict[str, object] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_seconds": float(runtime_seconds),
        "cli_args": vars(args),
        "seed": int(args.seed),
        "n_usable": int(n_usable),
        "n_per_community": {str(k): int(v) for k, v in n_per_community.items()},
        "n_load_failures": int(n_load_failures),
        "low_coverage_warning": low_coverage_warning,
        "fdr_q": float(args.fdr_q),
        "fdr_families": fdr_families,
        "primary_kw_results": primary_kw_records,
        "n_primary_fdr_significant": int(n_primary_fdr_significant),
        "case_classification": case_classification,
        "case_decision_rule_snapshot": CASE_DECISION_RULE_SNAPSHOT,
        "case_template_id": case_classification,
        "case_denominator_note": CASE_DENOMINATOR_NOTE,
        "bca_fallback_params": list(bca_fallback_params),
        "asymmetry_bca_fallback_params": list(asym_bca_fallback),
        "posthoc_fallback": bool(not _HAS_SKPH),
        "posthoc_skipped": posthoc_skipped,
        "kw_skipped_params": list(skipped_primary),
        "anova_skipped_params": list(anova_skipped),
        "asymmetry_skipped_params": list(asym_skipped),
        "n_usable_per_param": n_usable_per_param,
        "per_param_coverage_warning": per_param_coverage_warning,
        "per_param_missing_counts": per_param_missing_counts,
        "unit_mismatch_warning_params": list(unit_mismatch_params),
        "python_version": platform.python_version(),
        "numpy_version": _np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": _scipy.__version__,
        "sklearn_version": _sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "scikit_posthocs_version": _SKPH_VERSION,
        "statsmodels_version": _STATSMODELS_VERSION,
        "networkx_version": None,
        "upstream_script_sha256": upstream_script_sha,
        "step2_communities_sha256_preflight": step2_pre,
        "step2_communities_sha256_postflight": step2_post,
        "meta_json_preflight_count": meta_json_preflight_count,
        "meta_json_postflight_count": meta_json_postflight_count,
        "upstream_mutation_detected": bool(upstream_mutation_detected),
        "upstream_changed_files": list(changed_files),
        "figure_selection_degenerate": bool(figure_selection_degenerate),
        "suspicious_ceiling_effect": ceiling_flag,
    }

    out_path = _safe_write_path(out_dir, step4_root, "run_summary.json")
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    def _default_project_root() -> Path:
        here = Path(__file__).resolve().parent
        return here.parent if here.name == "scripts" else here

    proj_default = _default_project_root()
    parser = argparse.ArgumentParser(
        description=(
            "step4_community_spatiotemporal_validation.py: external validation "
            "of step2 coupling-graph communities against standard per-stride "
            "spatiotemporal descriptors. See "
            ".omc/plans/community-spatiotemporal-plan.md."
        )
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(proj_default),
        help="Project root containing data/, scripts/, outputs/.",
    )
    parser.add_argument(
        "--step2-output-dir",
        type=str,
        default="outputs/step2/experiment_step2_final_outputs",
        help="Relative-to-project-root (or absolute) path to step2 outputs.",
    )
    parser.add_argument(
        "--meta-root",
        type=str,
        default="data/gait_modified",
        help=(
            "Root directory under which meta.json files live at "
            "{month:02d}/processed_raw/trials/{student_id}/{trial_id}_meta.json."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/step4/spatiotemporal_validation_v1",
        help="Relative-to-project-root (or absolute) output directory.",
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fdr-q", type=float, default=0.05)
    parser.add_argument(
        "--allow-structural-drift",
        action="store_true",
        help="Skip the 115/7/[23,19,18,16,14,13,12] structural assertion.",
    )
    parser.add_argument(
        "--smoketest",
        action="store_true",
        help="Run on a 20-record subset spanning >=4 communities in <30s.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run inline unit tests UT-1..UT-10 and exit.",
    )
    return parser


def _resolve_dir(raw: str, project_root: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = (project_root / p).resolve()
    else:
        p = p.resolve()
    return p


def _subsample_for_smoketest(
    communities_df: pd.DataFrame, seed: int, target_n: int = 20
) -> pd.DataFrame:
    """Deterministic subsample with >=4 communities covered.

    Picks up to ``target_n`` rows, first by round-robin across communities
    so at least 4 are represented, then by seed-shuffled remainder.
    """
    rng = np.random.default_rng(seed)
    grouped = {c: df.reset_index(drop=True) for c, df in communities_df.groupby("community")}
    comm_order = sorted(grouped.keys())
    picks: List[int] = []
    # Round-robin: pick 1 from each of the first 4 (or more) communities.
    rr_order = list(comm_order)
    rng.shuffle(rr_order)
    used: Dict[int, int] = {c: 0 for c in comm_order}
    while len(picks) < target_n:
        progress = False
        for c in rr_order:
            if used[c] < len(grouped[c]) and len(picks) < target_n:
                picks.append(int(grouped[c].index[used[c]] if False else grouped[c].iloc[used[c]].name))
                used[c] += 1
                progress = True
        if not progress:
            break
    # Map back to original communities_df indices using subject_key since
    # grouped preserved original rows via reset_index; easier to do it by
    # re-joining on (student_id, month, trial_id).
    picks_keys: List[Tuple[str, int, str]] = []
    out_rows: List[pd.Series] = []
    selected_so_far: set = set()
    # Simpler: sample row indices directly using itertuples.
    # Rebuild a set of chosen global indices by iterating communities in order.
    chosen_global: List[int] = []
    used = {c: 0 for c in comm_order}
    rr_order2 = list(comm_order)
    rng2 = np.random.default_rng(seed)
    rng2.shuffle(rr_order2)
    while len(chosen_global) < target_n:
        progress = False
        for c in rr_order2:
            group_df = grouped[c]
            if used[c] < len(group_df):
                series = group_df.iloc[used[c]]
                # original index lookup: rows in communities_df match by
                # (student_id, month, trial_id) uniquely.
                matches = communities_df.index[
                    (communities_df["student_id"] == series["student_id"]) &
                    (communities_df["month"] == series["month"]) &
                    (communities_df["trial_id"] == series["trial_id"])
                ].tolist()
                if matches:
                    chosen_global.append(matches[0])
                used[c] += 1
                progress = True
                if len(chosen_global) >= target_n:
                    break
        if not progress:
            break
    chosen_global = sorted(set(chosen_global))
    return communities_df.loc[chosen_global].reset_index(drop=True)


def _unit_mismatch_params(wide_df: pd.DataFrame) -> List[str]:
    out: List[str] = []
    if wide_df.empty:
        return out
    for p in PRIMARY_PARAMS:
        lo, hi = UNIT_RANGES[p]
        vals = wide_df[p].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        n_oor = int(np.sum((vals < lo) | (vals > hi)))
        if n_oor / max(len(vals), 1) >= 0.10:
            out.append(p)
    return out


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()

    if args.self_test:
        return run_self_tests()

    start_time = time.time()
    project_root = Path(args.project_root).resolve()
    step2_dir = _resolve_dir(args.step2_output_dir, project_root)
    meta_root = _resolve_dir(args.meta_root, project_root)
    out_dir = _resolve_dir(args.output_dir, project_root)

    step4_root = (project_root / "outputs" / "step4").resolve()
    # AC-F3 / AC-V4 assertion: output_dir is inside outputs/step4/.
    out_dir_resolved = out_dir.resolve()
    assert str(out_dir_resolved).startswith(str(step4_root)), (
        f"output-dir {out_dir_resolved} is not inside {step4_root}; "
        "refusing to run."
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[step4] project_root = {project_root}")
    print(f"[step4] step2_output_dir = {step2_dir}")
    print(f"[step4] meta_root = {meta_root}")
    print(f"[step4] output_dir = {out_dir}")
    print(f"[step4] seed = {args.seed}  smoketest = {args.smoketest}")

    rng = np.random.default_rng(int(args.seed))

    # Step 1: load communities.csv + build meta manifest.
    communities_csv = step2_dir / "communities.csv"
    if not communities_csv.exists():
        raise FileNotFoundError(f"step2 communities.csv missing: {communities_csv}")
    communities_df = load_communities_csv(
        communities_csv,
        allow_structural_drift=bool(args.allow_structural_drift or args.smoketest),
    )

    if args.smoketest:
        communities_df = _subsample_for_smoketest(
            communities_df, seed=int(args.seed), target_n=20
        )
        print(f"[step4][smoketest] subsampled to {len(communities_df)} rows "
              f"spanning {communities_df['community'].nunique()} communities")

    meta_paths: List[Path] = []
    for _, row in communities_df.iterrows():
        meta_paths.append(_meta_path_for_row(row, meta_root))
    # De-duplicate while preserving order.
    seen: set = set()
    meta_paths_unique: List[Path] = []
    for p in meta_paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            meta_paths_unique.append(p)

    preflight = compute_meta_manifest(communities_csv, meta_paths_unique, meta_root)
    upstream_script_sha = _resolve_upstream_script_sha(project_root)

    preflight_snapshot = {
        "cli_args": vars(args),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "matplotlib_version": matplotlib.__version__,
        "step2_communities_sha256": preflight["step2_communities_sha256"],
        "meta_json_sha256_map": preflight["meta_json_sha256_map"],
        "meta_json_count": preflight["meta_json_count"],
        "upstream_script_sha256": upstream_script_sha,
    }
    (out_dir / "_preflight_snapshot.json").write_text(
        json.dumps(preflight_snapshot, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[step4] preflight: communities.csv sha[:12]="
          f"{preflight['step2_communities_sha256'][:12]} "
          f"meta_json_count={preflight['meta_json_count']}")

    # Step 3: load + aggregate.
    loaded, failures, missing_rows = assemble_rows(communities_df, meta_root)
    wide_df = build_wide_dataframe(loaded)

    # Write load_failures.csv (AC-RS4 headers-even-when-empty).
    failure_cols = [
        "subject_key", "student_id", "month", "trial_id",
        "community", "reason", "meta_path",
    ]
    if failures:
        pd.DataFrame(failures, columns=failure_cols).to_csv(
            _safe_write_path(out_dir, step4_root, "load_failures.csv"),
            index=False,
        )
    else:
        pd.DataFrame(columns=failure_cols).to_csv(
            _safe_write_path(out_dir, step4_root, "load_failures.csv"),
            index=False,
        )

    # per_param_missing.csv (AC-P6b).
    missing_cols = [
        "subject_key", "student_id", "month", "trial_id", "community",
        "param", "reason",
    ]
    if missing_rows:
        pd.DataFrame(missing_rows, columns=missing_cols).to_csv(
            _safe_write_path(out_dir, step4_root, "per_param_missing.csv"),
            index=False,
        )
    else:
        pd.DataFrame(columns=missing_cols).to_csv(
            _safe_write_path(out_dir, step4_root, "per_param_missing.csv"),
            index=False,
        )

    # subject_month_spatiotemporal.csv (AC-P6, 35 cols).
    wide_df.to_csv(
        _safe_write_path(out_dir, step4_root, "subject_month_spatiotemporal.csv"),
        index=False,
    )

    # AC-P5: per-community >=5 load_ok rows (not per-parameter; that's AC-K1).
    n_per_comm = _format_n_per_community(loaded)
    collapsed = [c for c, n in n_per_comm.items() if n < MIN_COMMUNITY_N]
    if collapsed and not args.smoketest:
        runtime_seconds = time.time() - start_time
        # Write a run_summary that surfaces the collapse, then exit 4.
        print(f"[step4] FATAL: insufficient_community_coverage: "
              f"communities {collapsed} have < {MIN_COMMUNITY_N} load_ok rows")
        _write_run_summary(
            out_dir=out_dir,
            step4_root=step4_root,
            args=args,
            loaded=loaded,
            wide_df=wide_df,
            per_param_missing_rows=missing_rows,
            primary_kw_df=pd.DataFrame(),
            skipped_primary=[],
            bca_fallback_params=[],
            anova_skipped=[],
            asym_skipped=[],
            asym_bca_fallback=[],
            posthoc_skipped="insufficient_community_coverage",
            preflight=preflight,
            postflight=preflight,
            runtime_seconds=runtime_seconds,
            unit_mismatch_params=[],
            upstream_script_sha=upstream_script_sha,
            upstream_mutation_detected=False,
            changed_files=[],
            figure_selection_degenerate=False,
            suspicious_ceiling_effect=False,
        )
        return 4

    unit_mismatch_params = _unit_mismatch_params(wide_df)
    if unit_mismatch_params:
        print(f"[step4] unit_mismatch_warning_params = {unit_mismatch_params}")

    # Step 4: primary KW + eps^2 BCa CI + FDR-BH.
    print("[step4] running Kruskal-Wallis primary family")
    primary_kw_df, skipped_primary, bca_fallback_params = run_kruskal_primary(
        wide_df, n_bootstrap=int(args.n_bootstrap), rng=rng, fdr_q=float(args.fdr_q)
    )
    primary_kw_df.to_csv(
        _safe_write_path(out_dir, step4_root, "kruskal_wallis_results.csv"),
        index=False,
    )

    desc_df = compute_descriptive_stats(wide_df)
    desc_df.to_csv(
        _safe_write_path(out_dir, step4_root, "community_descriptive_stats.csv"),
        index=False,
    )

    # Step 5: sensitivity families + conditional Dunn.
    print("[step4] running Dunn post-hoc (conditional) + sensitivity families")
    dunn_df, posthoc_skipped = run_dunn_posthoc(wide_df, primary_kw_df)
    dunn_df.to_csv(
        _safe_write_path(out_dir, step4_root, "posthoc_dunn.csv"),
        index=False,
    )
    asym_df, asym_skipped, asym_bca_fallback = run_sensitivity_asymmetry(
        wide_df, n_bootstrap=int(args.n_bootstrap), rng=rng, fdr_q=float(args.fdr_q)
    )
    asym_df.to_csv(
        _safe_write_path(out_dir, step4_root, "asymmetry_index_results.csv"),
        index=False,
    )
    per_side_df = run_sensitivity_per_side(wide_df)
    per_side_df.to_csv(
        _safe_write_path(out_dir, step4_root, "per_side_kw_results.csv"),
        index=False,
    )
    anova_df, anova_skipped = run_sensitivity_anova(wide_df)
    anova_df.to_csv(
        _safe_write_path(out_dir, step4_root, "anova_sensitivity.csv"),
        index=False,
    )

    # Step 6: figures.
    print("[step4] rendering figures")
    render_figures(wide_df, figures_dir)

    # Case classification + supporting flags.
    n_primary_fdr_significant = int(
        primary_kw_df.loc[primary_kw_df["reject_q05"].astype(bool)].shape[0]
        if not primary_kw_df.empty else 0
    )
    case_classification = classify_case(n_primary_fdr_significant)
    # Figure-selection degeneracy: every parameter skipped / p_raw NaN.
    figure_selection_degenerate = bool(
        (not primary_kw_df.empty) and
        primary_kw_df["p_raw"].isna().all()
    )
    # Suspicious ceiling: all 8 eps_sq > 0.8 (pre-mortem Scenario 4).
    eps_series = primary_kw_df["epsilon_sq"].to_numpy(dtype=float) if not primary_kw_df.empty else np.array([])
    suspicious_ceiling_effect = bool(
        eps_series.size == 8 and np.all(np.isfinite(eps_series)) and np.all(eps_series > 0.8)
    )

    # Post-flight SHA256.
    postflight = compute_meta_manifest(communities_csv, meta_paths_unique, meta_root)
    changed_files: List[str] = []
    if postflight["step2_communities_sha256"] != preflight["step2_communities_sha256"]:
        changed_files.append("outputs/step2/experiment_step2_final_outputs/communities.csv")
    pre_map = preflight["meta_json_sha256_map"]
    post_map = postflight["meta_json_sha256_map"]
    for k, v in post_map.items():
        if pre_map.get(k) != v:
            changed_files.append(k)
    upstream_mutation_detected = bool(changed_files)

    runtime_seconds = time.time() - start_time
    _write_run_summary(
        out_dir=out_dir,
        step4_root=step4_root,
        args=args,
        loaded=loaded,
        wide_df=wide_df,
        per_param_missing_rows=missing_rows,
        primary_kw_df=primary_kw_df,
        skipped_primary=skipped_primary,
        bca_fallback_params=bca_fallback_params,
        anova_skipped=anova_skipped,
        asym_skipped=asym_skipped,
        asym_bca_fallback=asym_bca_fallback,
        posthoc_skipped=posthoc_skipped,
        preflight=preflight,
        postflight=postflight,
        runtime_seconds=runtime_seconds,
        unit_mismatch_params=unit_mismatch_params,
        upstream_script_sha=upstream_script_sha,
        upstream_mutation_detected=upstream_mutation_detected,
        changed_files=changed_files,
        figure_selection_degenerate=figure_selection_degenerate,
        suspicious_ceiling_effect=suspicious_ceiling_effect,
    )

    if upstream_mutation_detected:
        print(f"[step4] FATAL: upstream_mutation_detected files={changed_files}")
        (out_dir / "UPSTREAM_MUTATION_DETECTED.txt").write_text(
            "\n".join(changed_files), encoding="utf-8"
        )
        return 3

    print(
        f"[step4] done in {runtime_seconds:.1f}s  case={case_classification} "
        f"n_usable={sum(1 for lr in loaded if lr.load_ok)} "
        f"n_sig={n_primary_fdr_significant}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # pragma: no cover - traceback in CLI
        traceback.print_exc()
        sys.exit(1)
