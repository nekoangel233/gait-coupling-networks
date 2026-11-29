#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Post-hoc sanitization of step4 spatiotemporal descriptive statistics.

Motivation
----------
Raw per-stride meta.json entries for a subset of subject-months contain
non-physiological per-side values (e.g. negative step_length, inf cadence,
double_support > 100%). These propagate into (R+L)/2 bilateral means and
distort community descriptive statistics (community 3/4 double_support
going negative, community 4 support_time 3.31 +/- 279.77, etc.).

This script re-derives the per-subject bilateral scalar by applying a
physiologically plausible range filter to the per-side values BEFORE
averaging, then recomputes per-community mean +/- SD and the
Kruskal-Wallis primary test. Outputs are written to a separate
'spatiotemporal_validation_clean' directory so the original step4 run
is not mutated.

Physiological ranges were chosen to be permissive (pass typical healthy
and pathological gait) while rejecting obvious metadata corruption. The
filter treats out-of-range per-side values as NaN; if both sides are NaN
for a given parameter the subject-month is dropped for that parameter.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "outputs" / "step4" / "spatiotemporal_validation_verify_A"
DST = PROJECT_ROOT / "outputs" / "step4" / "spatiotemporal_validation_clean"
DST.mkdir(parents=True, exist_ok=True)

# Physiologically plausible ranges (inclusive). Values outside the range
# are treated as corrupted metadata and replaced with NaN before the
# (R + L) / 2 bilateral aggregation.
RANGES = {
    "stride_length":     (20.0, 250.0),   # cm
    "step_length":       (0.0, 150.0),    # cm; negative step_length is impossible
    "velocity":          (10.0, 250.0),   # cm/s
    "cadence":           (30.0, 200.0),   # steps/min
    "support_time":      (40.0, 80.0),    # % of gait cycle
    "non_support_time":  (20.0, 60.0),    # % of gait cycle
    "double_support":    (0.0, 40.0),     # % of gait cycle
    "avg_step_width":    (0.0, 30.0),     # cm (scalar, no R/L)
}

PARAMS_PER_SIDE = [
    "stride_length", "step_length", "velocity", "cadence",
    "support_time", "non_support_time", "double_support",
]


def _clip_nan(x, lo, hi):
    if x is None:
        return np.nan
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(v):
        return np.nan
    if v < lo or v > hi:
        return np.nan
    return v


def main() -> None:
    df = pd.read_csv(SRC / "subject_month_spatiotemporal.csv")
    n_rows = len(df)

    clean = df[["subject_key", "student_id", "month", "gender", "trial_id", "community"]].copy()

    corruption_log = []
    for p in PARAMS_PER_SIDE:
        lo, hi = RANGES[p]
        rc = df[f"R_{p}"].apply(lambda x: _clip_nan(x, lo, hi))
        lc = df[f"L_{p}"].apply(lambda x: _clip_nan(x, lo, hi))
        clean[f"R_{p}"] = rc
        clean[f"L_{p}"] = lc
        both = np.vstack([rc.values, lc.values])
        with np.errstate(invalid="ignore"):
            bil = np.nanmean(both, axis=0)
        bil[np.all(np.isnan(both), axis=0)] = np.nan
        clean[p] = bil

        n_drop_r = int(df[f"R_{p}"].apply(lambda x: not np.isfinite(x) if isinstance(x, float) else False).sum()
                       + (rc.isna().sum() - df[f"R_{p}"].isna().sum()))
        n_drop_l = int(lc.isna().sum() - df[f"L_{p}"].isna().sum())
        corruption_log.append({
            "parameter": p,
            "range_low": lo,
            "range_high": hi,
            "n_R_clipped": int(rc.isna().sum() - df[f"R_{p}"].isna().sum()),
            "n_L_clipped": int(lc.isna().sum() - df[f"L_{p}"].isna().sum()),
            "n_bilateral_dropped": int(np.isnan(bil).sum()),
        })

    lo, hi = RANGES["avg_step_width"]
    clean["avg_step_width"] = df["avg_step_width"].apply(lambda x: _clip_nan(x, lo, hi))

    clean.to_csv(DST / "subject_month_spatiotemporal_clean.csv", index=False, encoding="utf-8-sig")

    # Per-community descriptive statistics
    params_out = PARAMS_PER_SIDE + ["avg_step_width"]
    rows = []
    for c in sorted(clean["community"].unique()):
        sub = clean[clean["community"] == c]
        row = {"community": int(c), "n_row": int(len(sub))}
        for p in params_out:
            vals = sub[p].dropna().values
            if vals.size == 0:
                row[f"{p}_mean"] = np.nan
                row[f"{p}_sd"] = np.nan
                row[f"{p}_n"] = 0
            else:
                row[f"{p}_mean"] = float(np.mean(vals))
                row[f"{p}_sd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
                row[f"{p}_n"] = int(vals.size)
        rows.append(row)
    desc = pd.DataFrame(rows)
    desc.to_csv(DST / "community_descriptive_stats_clean.csv", index=False, encoding="utf-8-sig")

    # Pretty-printed version for LaTeX copy-paste
    lines = ["community"] + [f"{p}" for p in params_out] + ["n_row"]
    pretty_rows = []
    for _, r in desc.iterrows():
        parts = [f"{int(r['community'])}"]
        for p in params_out:
            mean = r[f"{p}_mean"]
            sd = r[f"{p}_sd"]
            n = int(r[f"{p}_n"])
            if np.isnan(mean):
                parts.append("-- (n=0)")
            else:
                parts.append(f"{mean:.2f} +/- {sd:.2f} (n={n})")
        parts.append(str(int(r["n_row"])))
        pretty_rows.append(",".join(parts))
    with open(DST / "community_descriptive_stats_pretty.csv", "w", encoding="utf-8") as f:
        f.write(",".join(lines) + "\n")
        f.write("\n".join(pretty_rows) + "\n")

    # Kruskal-Wallis on the cleaned bilateral values
    kw_rows = []
    for p in params_out:
        groups = []
        for c in sorted(clean["community"].unique()):
            vals = clean.loc[clean["community"] == c, p].dropna().values
            if vals.size >= 5:
                groups.append(vals)
        if len(groups) >= 2:
            H, pval = kruskal(*groups)
            n_total = int(sum(len(g) for g in groups))
            kw_rows.append({
                "parameter": p,
                "n_k": n_total,
                "H": float(H),
                "p_raw": float(pval),
                "n_groups_used": len(groups),
            })
        else:
            kw_rows.append({"parameter": p, "n_k": 0, "H": np.nan, "p_raw": np.nan,
                            "n_groups_used": len(groups)})
    kw_df = pd.DataFrame(kw_rows).sort_values("p_raw")

    # Benjamini-Hochberg across the 8 primary parameters
    valid = kw_df.dropna(subset=["p_raw"]).copy()
    m = len(valid)
    if m > 0:
        valid = valid.sort_values("p_raw").reset_index(drop=True)
        valid["rank"] = valid.index + 1
        valid["q_bh"] = valid.apply(lambda r: min(1.0, r["p_raw"] * m / r["rank"]), axis=1)
        # enforce monotonicity from bottom up
        q = valid["q_bh"].values.copy()
        for i in range(len(q) - 2, -1, -1):
            q[i] = min(q[i], q[i + 1])
        valid["q_bh"] = q
        kw_df = kw_df.merge(valid[["parameter", "q_bh"]], on="parameter", how="left")
    else:
        kw_df["q_bh"] = np.nan

    kw_df = kw_df.sort_values("p_raw", na_position="last").reset_index(drop=True)
    kw_df.to_csv(DST / "kruskal_wallis_results_clean.csv", index=False, encoding="utf-8-sig")

    summary = {
        "source_csv": str(SRC / "subject_month_spatiotemporal.csv"),
        "n_rows_in": n_rows,
        "n_rows_out": int(len(clean)),
        "ranges": RANGES,
        "corruption_log": corruption_log,
    }
    with open(DST / "sanitize_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[OK] Sanitization complete.")
    print(f"Output: {DST}")
    print("Corruption summary (per-side values clipped to NaN):")
    for rec in corruption_log:
        print(f"  {rec['parameter']:<18} R_clipped={rec['n_R_clipped']:>3} "
              f"L_clipped={rec['n_L_clipped']:>3} bilateral_dropped={rec['n_bilateral_dropped']:>3}")


if __name__ == "__main__":
    main()
