# step1_raw_extract_and_report.py
# -*- coding: utf-8 -*-

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# 0) ä½ åªéœ€è¦æ”¹è¿™é‡Œ
# =========================
COMPRESS_OUTPUT_DEFAULT = True


def resolve_month_root(project_root: Path, month: str, data_root_arg: str = "") -> Path:
    if data_root_arg:
        return Path(data_root_arg)
    candidates = [
        project_root / "data" / "gait_modified" / str(month),
        project_root / "gait_modified" / str(month),
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def default_project_root() -> Path:
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "scripts" else here
# =========================
# 1) TSV/Excel è§£æžç›¸å…³å·¥å…·
# =========================
HEADER_PATTERN = re.compile(
    r"(HIP|KNEE|ANK|ANG|FRC|GRF|MOM|PWR|PELVIS|TRUNK|HEAD|FOOT|ELBOW|SHL|LAT|FWD|VRT|ROT|ABD|FLEX)",
    re.IGNORECASE
)
EVENT_KEYS = {"RHS", "LHS", "RTO", "LTO"}


def read_text_lines(path: str, max_lines: int = 2000):
    """è¯»å‰ max_lines è¡Œç”¨äºŽæ‰¾ headerï¼ˆä¸€èˆ¬è¶³å¤Ÿï¼‰ã€‚"""
    lines = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, ln in enumerate(f):
            lines.append(ln.rstrip("\n"))
            if i + 1 >= max_lines:
                break
    return lines


def find_header_row_from_lines(lines, max_scan=2000, min_cols=50):
    """
    åœ¨æ–‡æœ¬è¡Œé‡Œæ‰¾ header è¡Œï¼šåˆ—æ•°å¤š + å…³é”®è¯å‘½ä¸­å¤šï¼ˆæ‰“åˆ†é€‰æœ€å¤§ï¼‰ã€‚
    """
    best_i, best_score = None, -1
    scan_n = min(max_scan, len(lines))
    for i in range(scan_n):
        ln = lines[i]
        cells = [c.strip() for c in ln.split("\t") if c.strip() != ""]
        if len(cells) < min_cols:
            continue

        hits = sum(1 for c in cells if HEADER_PATTERN.search(c))
        alpha_like = sum(1 for c in cells if re.search(r"[A-Za-z_]", c))
        score = hits * 10 + alpha_like + len(cells)

        if score > best_score:
            best_score = score
            best_i = i

    if best_i is None:
        raise ValueError("Header row not found in TSV-like file.")
    return best_i


def parse_tsv_trial(path: str):
    """
    è§£æž TSV æ–‡æœ¬ä¼ªè£…çš„ .XLS/.xlsxï¼š
    è¿”å›ž meta, events, df, header_idx
    """
    # å…ˆå°è¯•è¯»æˆæ–‡æœ¬å¹¶æ‰¾ header
    lines = read_text_lines(path, max_lines=2000)
    header_idx = find_header_row_from_lines(lines, max_scan=2000, min_cols=50)

    # è¯»å– header ä¹‹å‰çš„ metadata/eventsï¼ˆåªè¯»åˆ° header_idxï¼‰
    meta = {}
    events = {}

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, ln in enumerate(f):
            if i >= header_idx:
                break
            ln = ln.rstrip("\n")
            parts = [p.strip() for p in ln.split("\t") if p.strip() != ""]
            if not parts:
                continue

            key = parts[0]
            vals = []
            for v in parts[1:]:
                try:
                    vals.append(float(v))
                except Exception:
                    vals.append(v)

            if key in EVENT_KEYS:
                events[key] = [
                    int(round(x))
                    for x in vals
                    if isinstance(x, (int, float)) and not (isinstance(x, float) and np.isnan(x))
                ]
            else:
                if len(vals) == 0:
                    meta[key] = None
                elif len(vals) == 1:
                    meta[key] = vals[0]
                else:
                    meta[key] = vals

    # è¯» time-series è¡¨ï¼ˆä»Ž header è¡Œå¼€å§‹ï¼‰
    df = pd.read_csv(path, sep="\t", skiprows=header_idx, header=0, engine="python")

    # åˆ é™¤ Unnamed ç©ºåˆ—ï¼ˆé€šå¸¸æ˜¯æœ«å°¾å¤š tab å¯¼è‡´ï¼‰
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df = df.dropna(axis=1, how="all")

    # è½¬æ•°å€¼ï¼ˆä¿ç•™ NaNï¼Œä¸æ’å€¼ï¼‰
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(axis=0, how="all").reset_index(drop=True)

    # frame åˆ—ï¼ˆå¯¹é½ events ç”¨ï¼‰
    start_frame = meta.get("Starting Frame", 0)
    try:
        start_frame = int(float(start_frame)) if start_frame is not None else 0
    except Exception:
        start_frame = 0
    df.insert(0, "frame", start_frame + df.index)

    return meta, events, df, header_idx


def find_header_row_excel(excel_path: str, max_scan_rows=120, min_hits=5):
    """
    Excel é‡Œè¡Œ/åˆ—å¯èƒ½å‡ºçŽ° NaN(float)ï¼Œä¸èƒ½å†™ "HIP" in cellï¼ˆä¼šæŠ¥ float not iterableï¼‰
    æ‰€ä»¥è¿™é‡Œç»Ÿä¸€è½¬å­—ç¬¦ä¸²å¤„ç†ã€‚
    """
    raw = pd.read_excel(excel_path, header=None, engine=None)
    scan_rows = min(max_scan_rows, raw.shape[0])

    keywords = ("HIP","KNEE","ANK","ANG","FRC","GRF","MOM","PWR","PELVIS","TRUNK","HEAD","FOOT","ELBOW","SHL")

    best_i, best_hits = None, -1
    for i in range(scan_rows):
        row = raw.iloc[i].tolist()
        hits = 0
        for cell in row:
            cell_str = "" if pd.isna(cell) else str(cell).upper()
            if any(k in cell_str for k in keywords):
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_i = i

    if best_hits < min_hits:
        raise ValueError(f"Excel header not found (best_hits={best_hits}).")
    return best_i


def parse_excel_trial(path: str):
    """
    è§£æžçœŸ Excelï¼ˆè¾ƒå°‘è§ï¼‰ï¼šåªæŠ½å–è¡¨æ ¼æ•°æ®ï¼Œmeta/events ç½®ç©ºã€‚
    """
    header_row = find_header_row_excel(path)
    df = pd.read_excel(path, header=header_row, engine=None)

    df = df.dropna(axis=1, how="all")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(axis=0, how="all").reset_index(drop=True)

    meta, events = {}, {}
    df.insert(0, "frame", df.index)
    return meta, events, df, header_row


# =========================
# 2) æŠ¥å‘Šï¼šç¼ºå¤±çŽ‡ã€æœ€å¤§è¿žç»­ç¼ºå¤±æ®µã€åŸºæœ¬ç»Ÿè®¡
# =========================
def max_consecutive_true(mask: np.ndarray) -> int:
    max_run = 0
    run = 0
    for v in mask:
        if v:
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 0
    return max_run


def make_column_report(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c != "frame"]
    T = df.shape[0]

    rows = []
    for c in cols:
        s = df[c]
        miss = s.isna().to_numpy()
        miss_rate = float(miss.mean()) if T > 0 else 1.0
        max_gap = int(max_consecutive_true(miss))
        valid = s.dropna()

        rows.append({
            "column": str(c),
            "frames": int(T),
            "missing_rate": miss_rate,
            "max_missing_run": max_gap,
            "max_missing_run_pct": (max_gap / T) if T > 0 else np.nan,
            "min": float(valid.min()) if len(valid) else np.nan,
            "max": float(valid.max()) if len(valid) else np.nan,
            "mean": float(valid.mean()) if len(valid) else np.nan,
            "std": float(valid.std(ddof=0)) if len(valid) else np.nan,
            "n_valid": int(valid.shape[0]),
        })

    rep = pd.DataFrame(rows)
    rep = rep.sort_values(["missing_rate", "max_missing_run"], ascending=[False, False]).reset_index(drop=True)
    return rep


def make_trial_summary(df: pd.DataFrame, events: dict, meta: dict) -> dict:
    cols = [c for c in df.columns if c != "frame"]
    T = int(df.shape[0])
    C = int(len(cols))

    overall_missing = float(df[cols].isna().mean().mean()) if C > 0 and T > 0 else np.nan
    rows_any_missing = float(df[cols].isna().any(axis=1).mean()) if C > 0 and T > 0 else np.nan

    ev_counts = {k: len(events.get(k, [])) for k in ["RHS", "LHS", "RTO", "LTO"]}

    return {
        "frames": T,
        "signal_cols": C,
        "overall_missing_rate": overall_missing,
        "rows_with_any_missing_rate": rows_any_missing,
        "event_counts": ev_counts,
        "has_RHS": ev_counts.get("RHS", 0) > 0,
        "has_LHS": ev_counts.get("LHS", 0) > 0,
        "Starting Frame": meta.get("Starting Frame", None),
        "Ending Frame": meta.get("Ending Frame", None),
        "Activity Frame": meta.get("Activity Frame", None),
    }


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# 3) ä¸»æµç¨‹ï¼šä¸æ’å€¼ï¼ŒåªæŠ½å– + æŠ¥å‘Š
# =========================
def main():
    ap = argparse.ArgumentParser(description="Extract raw gait trial tables and generate per-trial quality reports.")
    ap.add_argument("--project-root", type=str, default=str(default_project_root()))
    ap.add_argument("--month", type=str, default="12")
    ap.add_argument("--data-root", type=str, default="")
    ap.add_argument("--manifest", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--no-compress", action="store_true")
    args = ap.parse_args()

    project_root = Path(args.project_root)
    root = resolve_month_root(project_root, args.month, args.data_root)
    manifest_path = Path(args.manifest) if args.manifest else root / "manifest.csv"
    out_dir = Path(args.out_dir) if args.out_dir else root / "processed_raw"
    trial_dir = out_dir / "trials"
    report_dir = out_dir / "reports"
    compress_output = not args.no_compress if args.no_compress else COMPRESS_OUTPUT_DEFAULT

    out_dir.mkdir(parents=True, exist_ok=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path, dtype=str, encoding="utf-8-sig")
    manifest.columns = manifest.columns.astype(str).str.strip()

    print("DEBUG manifest rows =", len(manifest))
    required_cols = {"student_id", "gender", "trial_id", "filepath"}
    missing = required_cols - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest.csv missing columns: {missing}. Existing: {list(manifest.columns)}")

    processed_rows = []
    failures = []

    for _, r in manifest.iterrows():
        fp = r["filepath"]
        student_id = str(r["student_id"])
        trial_id = str(r["trial_id"])
        gender = str(r["gender"])
        filename = str(r.get("filename", Path(fp).name))

        try:
            try:
                meta, events, df, header_idx = parse_tsv_trial(fp)
                file_kind = "TSV_XLS"
            except Exception:
                meta, events, df, header_idx = parse_excel_trial(fp)
                file_kind = "EXCEL"

            df = df.dropna(axis=1, how="all").reset_index(drop=True)

            col_report = make_column_report(df)
            summary = make_trial_summary(df, events, meta)

            out_folder = trial_dir / student_id
            out_folder.mkdir(parents=True, exist_ok=True)

            rep_folder = report_dir / student_id
            rep_folder.mkdir(parents=True, exist_ok=True)

            if compress_output:
                out_csv = out_folder / f"{trial_id}.csv.gz"
                df.to_csv(out_csv, index=False, compression="gzip")
            else:
                out_csv = out_folder / f"{trial_id}.csv"
                df.to_csv(out_csv, index=False)

            out_meta = out_folder / f"{trial_id}_meta.json"
            out_events = out_folder / f"{trial_id}_events.json"
            save_json(meta, out_meta)
            save_json(events, out_events)

            out_colrep = rep_folder / f"{trial_id}_column_report.csv"
            col_report.to_csv(out_colrep, index=False, encoding="utf-8-sig")

            out_summary = rep_folder / f"{trial_id}_summary.json"
            save_json(summary, out_summary)

            processed_rows.append(
                {
                    "student_id": student_id,
                    "gender": gender,
                    "trial_id": trial_id,
                    "source_filename": filename,
                    "source_filepath": fp,
                    "file_kind": file_kind,
                    "header_index": header_idx,
                    "frames": summary["frames"],
                    "signal_cols": summary["signal_cols"],
                    "overall_missing_rate": summary["overall_missing_rate"],
                    "rows_with_any_missing_rate": summary["rows_with_any_missing_rate"],
                    "has_RHS": summary["has_RHS"],
                    "has_LHS": summary["has_LHS"],
                    "event_RHS": summary["event_counts"]["RHS"],
                    "event_LHS": summary["event_counts"]["LHS"],
                    "event_RTO": summary["event_counts"]["RTO"],
                    "event_LTO": summary["event_counts"]["LTO"],
                    "raw_timeseries_path": str(out_csv),
                    "meta_json": str(out_meta),
                    "events_json": str(out_events),
                    "column_report_csv": str(out_colrep),
                    "summary_json": str(out_summary),
                }
            )

        except Exception as e:
            failures.append(
                {
                    "student_id": student_id,
                    "gender": gender,
                    "trial_id": trial_id,
                    "source_filename": filename,
                    "source_filepath": fp,
                    "error": str(e),
                }
            )

    print("DEBUG success =", len(processed_rows), "fail =", len(failures))

    processed_df = pd.DataFrame(processed_rows)
    processed_path = out_dir / "processed_manifest.csv"

    if failures:
        fail_df = pd.DataFrame(failures)
        fail_path = out_dir / "read_failures.csv"
        fail_df.to_csv(fail_path, index=False, encoding="utf-8-sig")
        print("[WARN] failures saved:", fail_path, "n=", len(fail_df))

    if processed_df.empty:
        processed_df.to_csv(processed_path, index=False, encoding="utf-8-sig")
        print("[ERROR] 0 successful trials. See read_failures.csv")
        return

    processed_df.columns = processed_df.columns.astype(str).str.strip()
    if "student_id" in processed_df.columns and "trial_id" in processed_df.columns:
        processed_df = processed_df.sort_values(["student_id", "trial_id"])

    processed_df.to_csv(processed_path, index=False, encoding="utf-8-sig")

    print("[OK] processed_manifest saved:", processed_path, "n=", len(processed_df))
    print("[OK] raw trials saved under:", trial_dir)
    print("[OK] per-trial reports saved under:", report_dir)
if __name__ == "__main__":
    main()


