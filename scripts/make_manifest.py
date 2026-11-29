#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import re
from pathlib import Path

import pandas as pd


ID_RE = re.compile(r"(?<![A-Za-z0-9])([FM])\s*[_-]?\s*(\d{6})(?!\d)", re.IGNORECASE)
TRIAL_RE = re.compile(r"(?<![A-Za-z0-9])((?:WALK|WSLK))\s*[_-]?\s*(\d+)(?!\d)", re.IGNORECASE)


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


def parse_from_stem(stem: str):
    m_id = ID_RE.search(stem)
    m_tr = TRIAL_RE.search(stem)
    if not m_id or not m_tr:
        raise ValueError(f"Cannot parse gender/student_id/trial_id from: {stem}")

    gender = m_id.group(1).upper()
    student_id = m_id.group(2)
    trial_prefix = m_tr.group(1).upper()
    trial_num = m_tr.group(2)

    if trial_prefix == "WSLK":
        trial_prefix = "WALK"

    trial_id = f"{trial_prefix}{trial_num}"
    return gender, student_id, trial_id


def build_manifest(root: Path):
    files = sorted(
        [fp for fp in root.rglob("*") if fp.is_file() and fp.suffix.lower() in {".xls", ".xlsx"}]
    )

    rows = []
    bad = []

    for fp in files:
        stem = fp.stem
        try:
            gender, student_id, trial_id = parse_from_stem(stem)
            rows.append(
                {
                    "student_id": student_id,
                    "gender": gender,
                    "trial_id": trial_id,
                    "filename": fp.name,
                    "filepath": str(fp.resolve()),
                }
            )
        except Exception as e:
            bad.append(
                {
                    "filename": fp.name,
                    "filepath": str(fp.resolve()),
                    "error": str(e),
                }
            )

    if rows:
        df = pd.DataFrame(rows).sort_values(["student_id", "trial_id", "filename"]).reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=["student_id", "gender", "trial_id", "filename", "filepath"])
    bad_df = pd.DataFrame(bad)
    return df, bad_df


def main():
    ap = argparse.ArgumentParser(description="Generate manifest.csv from raw gait files.")
    ap.add_argument("--project-root", type=str, default=str(default_project_root()))
    ap.add_argument("--month", type=str, default="12")
    ap.add_argument("--data-root", type=str, default="")
    args = ap.parse_args()

    project_root = Path(args.project_root)
    month_root = resolve_month_root(project_root, args.month, args.data_root)
    month_root.mkdir(parents=True, exist_ok=True)

    manifest, bad = build_manifest(month_root)

    dup = int(manifest["student_id"].duplicated().sum()) if not manifest.empty else 0
    if dup == 0:
        print("[OK] student_id appears unique across files (no duplicates).")
    else:
        print(f"[INFO] student_id duplicates found across files: {dup} (expected if multiple trials per student).")

    out_manifest = month_root / "manifest.csv"
    manifest.to_csv(out_manifest, index=False, encoding="utf-8-sig")
    print(f"[OK] manifest saved to: {out_manifest}")
    print(f"[OK] parsed files: {len(manifest)}")

    if len(bad) > 0:
        out_bad = month_root / "unparsed_files.csv"
        bad.to_csv(out_bad, index=False, encoding="utf-8-sig")
        print(f"[WARN] unparsed files: {len(bad)} -> saved to: {out_bad}")
        print("Example unparsed filename:", bad.iloc[0]["filename"])
    else:
        print("[OK] all files parsed successfully!")


if __name__ == "__main__":
    main()
