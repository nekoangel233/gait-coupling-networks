#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import math
import re
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


EPS = 1e-9


DOF_ORDER = [
    ("L", "HIP", "ROT"),
    ("L", "HIP", "ABD"),
    ("L", "HIP", "FLEX"),
    ("L", "KNEE", "ROT"),
    ("L", "KNEE", "ABD"),
    ("L", "KNEE", "FLEX"),
    ("L", "ANK", "ROT"),
    ("L", "ANK", "ABD"),
    ("L", "ANK", "FLEX"),
    ("R", "HIP", "ROT"),
    ("R", "HIP", "ABD"),
    ("R", "HIP", "FLEX"),
    ("R", "KNEE", "ROT"),
    ("R", "KNEE", "ABD"),
    ("R", "KNEE", "FLEX"),
    ("R", "ANK", "ROT"),
    ("R", "ANK", "ABD"),
    ("R", "ANK", "FLEX"),
]
NODE_NAMES = [f"{s}_{j}_{a}" for s, j, a in DOF_ORDER]


def default_project_root() -> Path:
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "scripts" else here


_PATH_ARG_KEYS = ("project_root", "data_root", "output_dir")


def sanitize_args_for_serialization(args_dict: Dict) -> Dict:
    out: Dict = {}
    root = default_project_root().resolve()
    for k, v in args_dict.items():
        if k in _PATH_ARG_KEYS and isinstance(v, str) and v:
            try:
                rel = Path(v).resolve().relative_to(root)
                out[k] = str(rel).replace("\\", "/")
                continue
            except Exception:
                out[k] = Path(v).name
        else:
            out[k] = v
    return out


def resolve_data_root(project_root: Path, data_root_arg: str = "") -> Path:
    if data_root_arg:
        return Path(data_root_arg)
    candidates = [
        project_root / "data" / "gait_modified",
        project_root / "gait_modified",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


@dataclass
class TrialRecord:
    subject_key: str
    student_id: str
    month: str
    gender: str
    trial_id: str
    raw_path: str
    x_z: np.ndarray


def normalize_col_name(col: str) -> str:
    return re.sub(r"\s+", " ", str(col).strip().upper())


def canon_col_name(col: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", normalize_col_name(col))


def find_dof_columns(columns: List[str]) -> Dict[str, str]:
    norm = {c: normalize_col_name(c) for c in columns}
    canon = {c: canon_col_name(c) for c in columns}
    mapping = {}
    for side, joint, axis in DOF_ORDER:
        node = f"{side}_{joint}_{axis}"
        hits = []
        key_prefix = f"{side}{joint}"
        for c in columns:
            u = norm[c]
            cu = canon[c]
            if "FRC" in cu or "MOM" in cu or "GRF" in cu or "PWR" in cu:
                continue
            if key_prefix not in cu:
                continue
            if axis not in cu:
                continue
            # 优先角度列；部分文件可能缺少 ANG 字样，因此只做优先而不绝对要求。
            if "ANG" in cu:
                hits.append(c)
                continue
            # 回退匹配：没有 ANG 但仍是该关节该方向且不属于力学量。
            if side in cu and joint in cu:
                hits.append(c)
        if len(hits) != 1:
            raise ValueError(f"DOF column match failed for {node}: candidates={hits}")
        mapping[node] = hits[0]
    return mapping


def zscore_keep_nan(x: np.ndarray) -> np.ndarray:
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0, ddof=0)
    sd = np.where(sd < EPS, np.nan, sd)
    z = (x - mu) / sd
    return z


def load_records(manifest_paths: Dict[str, Path]) -> Tuple[List[TrialRecord], pd.DataFrame]:
    records: List[TrialRecord] = []
    failures: List[dict] = []
    for month, mp in manifest_paths.items():
        df = pd.read_csv(mp, dtype=str, encoding="utf-8-sig")
        req = {"student_id", "gender", "trial_id", "raw_timeseries_path"}
        miss = req - set(df.columns)
        if miss:
            raise ValueError(f"{mp} missing columns: {miss}")

        for _, r in df.iterrows():
            student_id = str(r["student_id"])
            raw_path = str(r["raw_timeseries_path"])
            trial_id = str(r["trial_id"])
            gender = str(r["gender"])
            subject_key = f"{student_id}_M{month}"
            try:
                ts = pd.read_csv(raw_path)
                dof_map = find_dof_columns(ts.columns.tolist())
                cols = [dof_map[n] for n in NODE_NAMES]
                x = ts[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                x_z = zscore_keep_nan(x)
                keep = ~np.isnan(np.nanstd(x_z, axis=0))
                if keep.sum() < 6:
                    raise ValueError(f"too few valid channels after zscore: {subject_key}")
                x_z[:, ~keep] = np.nan
                x_z = np.nan_to_num(x_z, nan=0.0, posinf=0.0, neginf=0.0)

                records.append(
                    TrialRecord(
                        subject_key=subject_key,
                        student_id=student_id,
                        month=month,
                        gender=gender,
                        trial_id=trial_id,
                        raw_path=raw_path,
                        x_z=x_z,
                    )
                )
            except Exception as e:
                failures.append(
                    {
                        "subject_key": subject_key,
                        "student_id": student_id,
                        "month": month,
                        "trial_id": trial_id,
                        "raw_timeseries_path": raw_path,
                        "error": str(e),
                    }
                )
    return records, pd.DataFrame(failures)


def knn_sparsify(a: np.ndarray, kg: int) -> np.ndarray:
    n = a.shape[0]
    out = np.zeros_like(a)
    for i in range(n):
        row = a[i].copy()
        row[i] = -np.inf
        idx = np.argsort(row)[::-1][:kg]
        for j in idx:
            if np.isfinite(row[j]) and row[j] > 0:
                out[i, j] = row[j]
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 0.0)
    return out


def weighted_global_efficiency(a: np.ndarray) -> float:
    g = nx.Graph()
    n = a.shape[0]
    g.add_nodes_from(range(n))
    for i, j in combinations(range(n), 2):
        w = float(a[i, j])
        if w > 0:
            g.add_edge(i, j, weight=w, distance=1.0 / (w + EPS))

    if g.number_of_edges() == 0:
        return 0.0

    lengths = dict(nx.all_pairs_dijkstra_path_length(g, weight="distance"))
    vals = []
    for i, j in combinations(range(n), 2):
        d = lengths.get(i, {}).get(j, math.inf)
        if np.isfinite(d) and d > 0:
            vals.append(1.0 / d)
    return float(np.mean(vals)) if vals else 0.0


def spectral_features(a: np.ndarray, eig_m: int) -> Tuple[float, List[float]]:
    deg = np.sum(a, axis=1)
    inv_sqrt = np.zeros_like(deg)
    mask = deg > EPS
    inv_sqrt[mask] = 1.0 / np.sqrt(deg[mask])
    d_inv = np.diag(inv_sqrt)
    l = np.eye(a.shape[0]) - d_inv @ a @ d_inv
    vals = np.linalg.eigvalsh(l)
    vals = np.sort(np.real(vals))
    lam2 = float(vals[1]) if len(vals) > 1 else 0.0
    first_m = [float(x) for x in vals[:eig_m]]
    if len(first_m) < eig_m:
        first_m += [0.0] * (eig_m - len(first_m))
    return lam2, first_m


def detect_communities(g: nx.Graph) -> List[set]:
    if g.number_of_nodes() == 0:
        return []
    if g.number_of_edges() == 0:
        return [{n} for n in g.nodes()]
    if hasattr(nx.community, "louvain_communities"):
        comms = nx.community.louvain_communities(g, weight="weight", seed=42)
    else:
        comms = list(nx.community.greedy_modularity_communities(g, weight="weight"))
    return sorted(comms, key=lambda c: (-len(c), sorted(c)[0]))


def graph_descriptor(a: np.ndarray, eig_m: int, add_modularity: bool = True) -> np.ndarray:
    g = nx.from_numpy_array(a)
    strength = a.sum(axis=1)
    mean_strength = float(np.mean(strength))
    var_strength = float(np.var(strength))
    clust = nx.clustering(g, weight="weight")
    mean_clust = float(np.mean(list(clust.values()))) if clust else 0.0
    geff = weighted_global_efficiency(a)
    lam2, eigvals = spectral_features(a, eig_m=eig_m)
    vals = [mean_strength, var_strength, mean_clust, geff, lam2] + eigvals
    if add_modularity:
        comms = detect_communities(g)
        mod = nx.community.modularity(g, comms, weight="weight") if g.number_of_edges() else 0.0
        vals.append(float(mod))
    return np.array(vals, dtype=float)


def window_starts(t: int, w: int, s: int) -> List[int]:
    if t <= 0:
        return []
    if t < w:
        return [0]
    return list(range(0, t - w + 1, s))


def trial_window_features(x_z: np.ndarray, w: int, s: int, kg: int, eig_m: int) -> Tuple[np.ndarray, np.ndarray]:
    t, _ = x_z.shape
    starts = window_starts(t, w, s)
    feats = []
    adjs = []
    for st in starts:
        seg = x_z[st : st + w, :]
        corr = np.corrcoef(seg, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        a = np.abs(corr)
        np.fill_diagonal(a, 0.0)
        a = knn_sparsify(a, kg=kg)
        adjs.append(a)
        feats.append(graph_descriptor(a, eig_m=eig_m, add_modularity=True))

    if not feats:
        return np.empty((0, 0)), np.empty((0, 0, 0))
    return np.vstack(feats), np.stack(adjs, axis=0)


def signature_from_features(feats: np.ndarray) -> np.ndarray:
    mu = np.mean(feats, axis=0)
    sd = np.std(feats, axis=0, ddof=0)
    return np.concatenate([mu, sd], axis=0)


def cosine_sim_matrix(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    nrm = np.where(nrm < EPS, 1.0, nrm)
    z = x / nrm
    sim = z @ z.T
    np.fill_diagonal(sim, 1.0)
    return sim


def build_subject_graph(keys: List[str], sig: np.ndarray, ks: int, meta: Dict[str, dict]) -> nx.Graph:
    sim = cosine_sim_matrix(sig)
    n = sim.shape[0]
    a = np.zeros_like(sim)
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        idx = np.argsort(row)[::-1][:ks]
        for j in idx:
            if np.isfinite(row[j]) and row[j] > 0:
                a[i, j] = row[j]
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0.0)

    g = nx.Graph()
    for k in keys:
        g.add_node(k, **meta[k])
    for i, j in combinations(range(n), 2):
        w = float(a[i, j])
        if w > 0:
            g.add_edge(keys[i], keys[j], weight=w, distance=1.0 / (w + EPS))
    return g


def labels_from_communities(comms: List[set]) -> Dict[str, int]:
    out = {}
    for cid, members in enumerate(comms):
        for n in members:
            out[n] = cid
    return out


def zscores(d: Dict[str, float]) -> Dict[str, float]:
    ks = list(d.keys())
    v = np.array([d[k] for k in ks], dtype=float)
    mu = float(np.mean(v))
    sd = float(np.std(v, ddof=0))
    if sd < EPS:
        return {k: 0.0 for k in ks}
    return {k: float((d[k] - mu) / sd) for k in ks}


def chi_square_stat(table: np.ndarray) -> float:
    total = table.sum()
    if total <= 0:
        return 0.0
    row_sum = table.sum(axis=1, keepdims=True)
    col_sum = table.sum(axis=0, keepdims=True)
    expected = (row_sum @ col_sum) / total
    mask = expected > EPS
    val = np.zeros_like(table, dtype=float)
    val[mask] = ((table[mask] - expected[mask]) ** 2) / expected[mask]
    return float(np.sum(val))


def permutation_association(labels: Dict[str, int], covariate: Dict[str, str], n_perm: int = 1000, seed: int = 42) -> dict:
    keys = [k for k in labels.keys() if k in covariate]
    if len(keys) < 5:
        return {"n": len(keys), "chi2": np.nan, "p_empirical": np.nan, "cramers_v": np.nan}

    lvals = [labels[k] for k in keys]
    cvals = [covariate[k] for k in keys]
    obs = pd.crosstab(pd.Series(lvals), pd.Series(cvals)).to_numpy()
    obs_chi2 = chi_square_stat(obs)

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(cvals)
        tab = pd.crosstab(pd.Series(lvals), pd.Series(perm)).to_numpy()
        if chi_square_stat(tab) >= obs_chi2:
            ge += 1
    p = (ge + 1) / (n_perm + 1)

    r, c = obs.shape
    denom = len(keys) * max(min(r - 1, c - 1), 1)
    cv = math.sqrt(obs_chi2 / denom) if denom > 0 else np.nan
    return {"n": len(keys), "chi2": obs_chi2, "p_empirical": p, "cramers_v": cv}


def run_pipeline(records: List[TrialRecord], w: int, s: int, kg: int, ks: int, eig_m: int) -> dict:
    sample_rows = []
    sig_rows = []
    key_order = []
    meta = {}
    win_feat = {}
    mean_adj = {}
    failures = []

    for r in records:
        try:
            feats, adjs = trial_window_features(r.x_z, w=w, s=s, kg=kg, eig_m=eig_m)
            if feats.size == 0:
                raise ValueError("no windows")
            sig = signature_from_features(feats)
            key_order.append(r.subject_key)
            sig_rows.append(sig)
            win_feat[r.subject_key] = feats
            mean_adj[r.subject_key] = np.mean(adjs, axis=0)
            meta[r.subject_key] = {
                "student_id": r.student_id,
                "month": r.month,
                "gender": r.gender,
                "trial_id": r.trial_id,
                "n_windows": int(feats.shape[0]),
            }
            sample_rows.append(
                {
                    "subject_key": r.subject_key,
                    "student_id": r.student_id,
                    "month": r.month,
                    "gender": r.gender,
                    "trial_id": r.trial_id,
                    "n_windows": int(feats.shape[0]),
                    "n_frames": int(r.x_z.shape[0]),
                    "source_path": r.raw_path,
                }
            )
        except Exception as e:
            failures.append({"subject_key": r.subject_key, "error": str(e)})

    if not sig_rows:
        raise RuntimeError("No valid samples in run_pipeline.")

    sig_mat = np.vstack(sig_rows)
    g = build_subject_graph(key_order, sig_mat, ks=ks, meta=meta)
    comms = detect_communities(g)
    labels = labels_from_communities(comms)
    mod = nx.community.modularity(g, comms, weight="weight") if g.number_of_edges() else 0.0

    return {
        "sample_df": pd.DataFrame(sample_rows),
        "sig_mat": sig_mat,
        "key_order": key_order,
        "meta": meta,
        "window_features": win_feat,
        "mean_adj": mean_adj,
        "graph": g,
        "communities": comms,
        "labels": labels,
        "modularity": float(mod),
        "failures": pd.DataFrame(failures),
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Subject similarity graph experiment from gait coupling features.")
    ap.add_argument("--project-root", type=str, default=str(default_project_root()))
    ap.add_argument("--data-root", type=str, default="")
    ap.add_argument("--months", nargs="+", default=["10", "12"])
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--kg", type=int, default=3)
    ap.add_argument("--ks", type=int, default=6)
    ap.add_argument("--eig-m", type=int, default=5)
    ap.add_argument("--bootstrap-runs", type=int, default=30)
    ap.add_argument("--bootstrap-frac", type=float, default=0.7)
    ap.add_argument("--null-runs", type=int, default=50)
    ap.add_argument("--perm-runs", type=int, default=1000)
    ap.add_argument("--top-k-edges", type=int, default=12)
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--output-dir", type=str, default="outputs/step2/experiment_step2_outputs")
    args = ap.parse_args()

    root = Path(args.project_root)
    data_root = resolve_data_root(root, args.data_root)
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_paths = {}
    for m in args.months:
        p = data_root / str(m) / "processed_raw" / "processed_manifest.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing processed manifest: {p}")
        manifest_paths[str(m)] = p

    records, load_failures = load_records(manifest_paths)
    print(f"[INFO] loaded records: {len(records)}")
    if not load_failures.empty:
        load_failures.to_csv(out_dir / "load_failures.csv", index=False, encoding="utf-8-sig")
        print(f"[WARN] load_failures: {len(load_failures)} -> {out_dir / 'load_failures.csv'}")

    base = run_pipeline(records, w=args.window, s=args.stride, kg=args.kg, ks=args.ks, eig_m=args.eig_m)
    print(f"[INFO] valid samples: {len(base['key_order'])}, communities: {len(base['communities'])}")

    # Save baseline labels and graph edges
    label_df = pd.DataFrame(
        [
            {
                "subject_key": k,
                "student_id": base["meta"][k]["student_id"],
                "month": base["meta"][k]["month"],
                "gender": base["meta"][k]["gender"],
                "trial_id": base["meta"][k]["trial_id"],
                "community": int(base["labels"][k]),
            }
            for k in base["key_order"]
        ]
    ).sort_values(["community", "subject_key"])
    label_df.to_csv(out_dir / "communities.csv", index=False, encoding="utf-8-sig")

    edge_rows = []
    for u, v, d in base["graph"].edges(data=True):
        edge_rows.append({"u": u, "v": v, "weight": float(d["weight"])})
    pd.DataFrame(edge_rows).to_csv(out_dir / "subject_similarity_edges.csv", index=False, encoding="utf-8-sig")

    # Save signatures
    sig_cols = [f"sig_{i:03d}" for i in range(base["sig_mat"].shape[1])]
    sig_df = pd.DataFrame(base["sig_mat"], columns=sig_cols)
    sig_df.insert(0, "subject_key", base["key_order"])
    sig_df = sig_df.merge(label_df, on="subject_key", how="left")
    sig_df.to_csv(out_dir / "subject_signatures.csv", index=False, encoding="utf-8-sig")
    base["sample_df"].to_csv(out_dir / "samples_used.csv", index=False, encoding="utf-8-sig")
    if not base["failures"].empty:
        base["failures"].to_csv(out_dir / "sample_failures.csv", index=False, encoding="utf-8-sig")

    # Community prototypes + discriminative edges
    proto_dir = out_dir / "prototypes"
    proto_dir.mkdir(parents=True, exist_ok=True)
    all_adj = np.stack([base["mean_adj"][k] for k in base["key_order"]], axis=0)
    global_proto = np.mean(all_adj, axis=0)
    disc_rows = []

    for cid, members in enumerate(base["communities"]):
        mem = sorted(members)
        mats = np.stack([base["mean_adj"][k] for k in mem], axis=0)
        proto = np.mean(mats, axis=0)
        pd.DataFrame(proto, index=NODE_NAMES, columns=NODE_NAMES).to_csv(
            proto_dir / f"community_{cid}_prototype.csv",
            encoding="utf-8-sig",
        )

        deltas = []
        for i, j in combinations(range(len(NODE_NAMES)), 2):
            deltas.append((i, j, float(proto[i, j] - global_proto[i, j])))
        deltas.sort(key=lambda x: abs(x[2]), reverse=True)
        for i, j, d in deltas[: args.top_k_edges]:
            disc_rows.append(
                {
                    "community": cid,
                    "node_i": NODE_NAMES[i],
                    "node_j": NODE_NAMES[j],
                    "delta_vs_global": d,
                    "community_weight": float(proto[i, j]),
                    "global_weight": float(global_proto[i, j]),
                }
            )

    pd.DataFrame(disc_rows).to_csv(out_dir / "discriminative_edges.csv", index=False, encoding="utf-8-sig")

    # Outlier ranking on subject graph
    strength = {n: float(base["graph"].degree(n, weight="weight")) for n in base["graph"].nodes()}
    clustering = nx.clustering(base["graph"], weight="weight")
    betw = nx.betweenness_centrality(base["graph"], weight="distance", normalized=True)
    z_s = zscores(strength)
    z_c = zscores(clustering)
    z_b = zscores(betw)
    outlier_rows = []
    for n in base["graph"].nodes():
        score = max(0.0, -z_s[n]) + max(0.0, -z_c[n]) + max(0.0, z_b[n])
        outlier_rows.append(
            {
                "subject_key": n,
                "student_id": base["meta"][n]["student_id"],
                "month": base["meta"][n]["month"],
                "community": int(base["labels"][n]),
                "strength": strength[n],
                "clustering": float(clustering[n]),
                "betweenness": float(betw[n]),
                "z_strength": z_s[n],
                "z_clustering": z_c[n],
                "z_betweenness": z_b[n],
                "outlier_score": score,
                "flagged": bool((z_s[n] < -1.0) or (z_c[n] < -1.0) or (z_b[n] > 1.5)),
            }
        )
    pd.DataFrame(outlier_rows).sort_values("outlier_score", ascending=False).to_csv(
        out_dir / "outliers.csv", index=False, encoding="utf-8-sig"
    )

    # Bootstrap stability (against baseline labels)
    rng = np.random.default_rng(42)
    base_labels_vec = np.array([base["labels"][k] for k in base["key_order"]], dtype=int)
    boot_rows = []
    for b in range(args.bootstrap_runs):
        b_sig = []
        for k in base["key_order"]:
            f = base["window_features"][k]
            m = f.shape[0]
            take = max(2, int(round(args.bootstrap_frac * m)))
            idx = rng.integers(0, m, size=take)
            b_sig.append(signature_from_features(f[idx, :]))
        b_sig = np.vstack(b_sig)
        g_b = build_subject_graph(base["key_order"], b_sig, ks=args.ks, meta=base["meta"])
        comm_b = detect_communities(g_b)
        lab_b = labels_from_communities(comm_b)
        b_vec = np.array([lab_b[k] for k in base["key_order"]], dtype=int)
        ari = adjusted_rand_score(base_labels_vec, b_vec)
        nmi = normalized_mutual_info_score(base_labels_vec, b_vec)
        mod = nx.community.modularity(g_b, comm_b, weight="weight") if g_b.number_of_edges() else 0.0
        boot_rows.append({"run": b, "ARI_vs_baseline": ari, "NMI_vs_baseline": nmi, "modularity": mod, "n_communities": len(comm_b)})
    boot_df = pd.DataFrame(boot_rows)
    boot_dir = out_dir / "bootstrap"
    boot_dir.mkdir(parents=True, exist_ok=True)
    boot_df.to_csv(boot_dir / "bootstrap_runs.csv", index=False, encoding="utf-8-sig")
    save_json(
        {
            "ARI_mean": float(boot_df["ARI_vs_baseline"].mean()),
            "ARI_std": float(boot_df["ARI_vs_baseline"].std(ddof=0)),
            "NMI_mean": float(boot_df["NMI_vs_baseline"].mean()),
            "NMI_std": float(boot_df["NMI_vs_baseline"].std(ddof=0)),
        },
        boot_dir / "bootstrap_summary.json",
    )

    # Parameter ablation
    if not args.skip_ablation:
        abl_rows = []
        for w, kg, ks in product([40, 50, 60], [2, 3, 4], [5, 6, 8]):
            try:
                res = run_pipeline(records, w=w, s=args.stride, kg=kg, ks=ks, eig_m=args.eig_m)
                keys_common = [k for k in base["key_order"] if k in res["labels"]]
                if len(keys_common) > 3:
                    y0 = [base["labels"][k] for k in keys_common]
                    y1 = [res["labels"][k] for k in keys_common]
                    ari = adjusted_rand_score(y0, y1)
                    nmi = normalized_mutual_info_score(y0, y1)
                else:
                    ari, nmi = np.nan, np.nan
                abl_rows.append(
                    {
                        "W": w,
                        "kg": kg,
                        "ks": ks,
                        "n_samples": len(res["key_order"]),
                        "n_communities": len(res["communities"]),
                        "modularity": float(res["modularity"]),
                        "ARI_vs_baseline": ari,
                        "NMI_vs_baseline": nmi,
                    }
                )
            except Exception as e:
                abl_rows.append(
                    {
                        "W": w,
                        "kg": kg,
                        "ks": ks,
                        "n_samples": 0,
                        "n_communities": 0,
                        "modularity": np.nan,
                        "ARI_vs_baseline": np.nan,
                        "NMI_vs_baseline": np.nan,
                        "error": str(e),
                    }
                )
        pd.DataFrame(abl_rows).to_csv(out_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")

    # Null comparison on unweighted degree-preserving swaps
    g_bin = nx.Graph()
    g_bin.add_nodes_from(base["graph"].nodes())
    g_bin.add_edges_from(base["graph"].edges())
    obs_comm_bin = detect_communities(g_bin)
    obs_mod_bin = nx.community.modularity(g_bin, obs_comm_bin, weight=None) if g_bin.number_of_edges() else 0.0
    null_mods = []
    if g_bin.number_of_edges() >= 2:
        for null_idx in range(args.null_runs):
            gr = g_bin.copy()
            try:
                nx.double_edge_swap(gr, nswap=max(10, 5 * gr.number_of_edges()), max_tries=50 * max(10, gr.number_of_edges()), seed=42 + null_idx)
                c = detect_communities(gr)
                q = nx.community.modularity(gr, c, weight=None) if gr.number_of_edges() else 0.0
                null_mods.append(float(q))
            except Exception:
                continue
    null_arr = np.array(null_mods, dtype=float) if null_mods else np.array([], dtype=float)
    null_info = {
        "observed_modularity_unweighted": float(obs_mod_bin),
        "null_runs_ok": int(null_arr.size),
        "null_mean": float(np.mean(null_arr)) if null_arr.size else np.nan,
        "null_std": float(np.std(null_arr, ddof=0)) if null_arr.size else np.nan,
        "empirical_p_ge_observed": float((np.sum(null_arr >= obs_mod_bin) + 1) / (null_arr.size + 1)) if null_arr.size else np.nan,
    }
    save_json(null_info, out_dir / "null_model_modularity.json")

    # External validation: community vs gender/month
    cov_gender = {k: base["meta"][k]["gender"] for k in base["key_order"]}
    cov_month = {k: base["meta"][k]["month"] for k in base["key_order"]}
    ext = {
        "gender": permutation_association(base["labels"], cov_gender, n_perm=args.perm_runs, seed=7),
        "month": permutation_association(base["labels"], cov_month, n_perm=args.perm_runs, seed=11),
    }
    save_json(ext, out_dir / "external_validation_permutation.json")

    # Sensitivity on trial_id: default overlap vs matched-index subset
    meta_df = label_df.copy()
    left = meta_df[meta_df["month"] == str(args.months[0])][["student_id", "trial_id", "subject_key", "community"]].rename(
        columns={"trial_id": "trial_a", "subject_key": "key_a", "community": "comm_a"}
    )
    right = meta_df[meta_df["month"] == str(args.months[1])][["student_id", "trial_id", "subject_key", "community"]].rename(
        columns={"trial_id": "trial_b", "subject_key": "key_b", "community": "comm_b"}
    )
    pair = left.merge(right, on="student_id", how="inner")
    matched = pair[pair["trial_a"] == pair["trial_b"]].copy()

    sens = {
        "overlap_pairs_n": int(len(pair)),
        "matched_index_pairs_n": int(len(matched)),
    }
    if len(matched) >= 4:
        matched_keys = sorted(set(matched["key_a"]).union(set(matched["key_b"])))
        idx = [base["key_order"].index(k) for k in matched_keys]
        sig_sub = base["sig_mat"][idx, :]
        meta_sub = {k: base["meta"][k] for k in matched_keys}
        g_sub = build_subject_graph(matched_keys, sig_sub, ks=max(2, min(args.ks, len(matched_keys) - 1)), meta=meta_sub)
        c_sub = detect_communities(g_sub)
        l_sub = labels_from_communities(c_sub)

        y_default = [base["labels"][k] for k in matched_keys]
        y_sub = [l_sub[k] for k in matched_keys]
        sens.update(
            {
                "matched_subset_ARI_vs_default": float(adjusted_rand_score(y_default, y_sub)),
                "matched_subset_NMI_vs_default": float(normalized_mutual_info_score(y_default, y_sub)),
                "matched_subset_modularity": float(nx.community.modularity(g_sub, c_sub, weight="weight") if g_sub.number_of_edges() else 0.0),
                "matched_subset_n_communities": int(len(c_sub)),
            }
        )
    else:
        sens.update(
            {
                "matched_subset_ARI_vs_default": np.nan,
                "matched_subset_NMI_vs_default": np.nan,
                "matched_subset_modularity": np.nan,
                "matched_subset_n_communities": 0,
            }
        )
    save_json(sens, out_dir / "sensitivity_trial_id.json")

    # Final summary
    summary = {
        "n_loaded_records": len(records),
        "n_load_failures": int(load_failures.shape[0]),
        "n_valid_samples": len(base["key_order"]),
        "n_failed_samples": int(base["failures"].shape[0]),
        "n_communities": len(base["communities"]),
        "modularity_weighted": float(base["modularity"]),
        "n_edges_subject_graph": int(base["graph"].number_of_edges()),
        "params": sanitize_args_for_serialization(vars(args)),
    }
    save_json(summary, out_dir / "run_summary.json")
    print("[OK] done. Outputs:", out_dir)


if __name__ == "__main__":
    main()
