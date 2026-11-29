#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import math
from itertools import combinations, product
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from step2_subject_graph_experiment import (
    EPS,
    TrialRecord,
    detect_communities,
    labels_from_communities,
    load_records,
    permutation_association,
    resolve_data_root,
    run_pipeline,
    save_json,
    signature_from_features,
    zscores,
)


def cosine_sim_matrix(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    nrm = np.where(nrm < EPS, 1.0, nrm)
    z = x / nrm
    sim = z @ z.T
    np.fill_diagonal(sim, 1.0)
    return sim


def build_mutual_knn_graph(
    keys: List[str],
    sig: np.ndarray,
    ks: int,
    meta: Dict[str, dict],
    sim_threshold: float = 0.0,
    fallback_union_knn: bool = True,
) -> nx.Graph:
    sim = cosine_sim_matrix(sig)
    n = sim.shape[0]
    topk_sets = []
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        idx = np.argsort(row)[::-1][:ks]
        topk_sets.append(set(idx.tolist()))

    g = nx.Graph()
    for k in keys:
        g.add_node(k, **meta[k])

    for i, j in combinations(range(n), 2):
        w = float(sim[i, j])
        if w <= sim_threshold:
            continue
        mutual = (j in topk_sets[i]) and (i in topk_sets[j])
        if mutual:
            g.add_edge(keys[i], keys[j], weight=w, distance=1.0 / (w + EPS))

    # 防止互近邻过稀导致图破碎：回退为并集-kNN边，但只用于保持联通性
    if fallback_union_knn and (g.number_of_edges() == 0 or nx.number_connected_components(g) > max(3, n // 20)):
        g.clear_edges()
        for i, j in combinations(range(n), 2):
            w = float(sim[i, j])
            if w <= sim_threshold:
                continue
            union = (j in topk_sets[i]) or (i in topk_sets[j])
            if union:
                g.add_edge(keys[i], keys[j], weight=w, distance=1.0 / (w + EPS))
    return g


def _run_louvain(g: nx.Graph, seed: int) -> List[set]:
    if g.number_of_nodes() == 0:
        return []
    if g.number_of_edges() == 0:
        return [{n} for n in g.nodes()]
    if hasattr(nx.community, "louvain_communities"):
        return nx.community.louvain_communities(g, weight="weight", seed=seed)
    return list(nx.community.greedy_modularity_communities(g, weight="weight"))


def consensus_communities(g: nx.Graph, n_runs: int = 30, coassoc_threshold: float = 0.5) -> List[set]:
    nodes = list(g.nodes())
    n = len(nodes)
    if n == 0:
        return []
    if n == 1:
        return [set(nodes)]

    idx = {k: i for i, k in enumerate(nodes)}
    co = np.zeros((n, n), dtype=float)

    for seed in range(100, 100 + n_runs):
        comms = _run_louvain(g, seed=seed)
        labels = {}
        for cid, mem in enumerate(comms):
            for m in mem:
                labels[m] = cid
        for i in range(n):
            co[i, i] += 1.0
        for i, j in combinations(range(n), 2):
            if labels[nodes[i]] == labels[nodes[j]]:
                co[i, j] += 1.0
                co[j, i] += 1.0

    co /= float(n_runs)
    gc = nx.Graph()
    gc.add_nodes_from(nodes)
    for i, j in combinations(range(n), 2):
        w = float(co[i, j])
        if w >= coassoc_threshold:
            gc.add_edge(nodes[i], nodes[j], weight=w, distance=1.0 / (w + EPS))

    if gc.number_of_edges() == 0:
        return [{n} for n in nodes]
    final = detect_communities(gc)
    return final


def run_pipeline_v1(
    records: List[TrialRecord],
    w: int,
    s: int,
    kg: int,
    ks: int,
    eig_m: int,
    n_consensus_runs: int,
    coassoc_threshold: float,
    sim_threshold: float,
) -> dict:
    base = run_pipeline(records, w=w, s=s, kg=kg, ks=ks, eig_m=eig_m)
    g = build_mutual_knn_graph(
        keys=base["key_order"],
        sig=base["sig_mat"],
        ks=ks,
        meta=base["meta"],
        sim_threshold=sim_threshold,
        fallback_union_knn=True,
    )
    comms = consensus_communities(g, n_runs=n_consensus_runs, coassoc_threshold=coassoc_threshold)
    labels = labels_from_communities(comms)
    mod = nx.community.modularity(g, comms, weight="weight") if g.number_of_edges() else 0.0

    base["graph"] = g
    base["communities"] = comms
    base["labels"] = labels
    base["modularity"] = float(mod)
    return base


def main():
    ap = argparse.ArgumentParser(description="Stability-enhanced v1: consensus + mutual-kNN.")
    here = Path(__file__).resolve().parent
    default_root = here.parent if here.name == "scripts" else here
    ap.add_argument("--project-root", type=str, default=str(default_root))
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
    ap.add_argument("--n-consensus-runs", type=int, default=30)
    ap.add_argument("--coassoc-threshold", type=float, default=0.5)
    ap.add_argument("--sim-threshold", type=float, default=0.0)
    ap.add_argument("--output-dir", type=str, default="outputs/step2/experiment_step2_v1_outputs_full")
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
        print(f"[WARN] load_failures: {len(load_failures)}")

    base = run_pipeline_v1(
        records=records,
        w=args.window,
        s=args.stride,
        kg=args.kg,
        ks=args.ks,
        eig_m=args.eig_m,
        n_consensus_runs=args.n_consensus_runs,
        coassoc_threshold=args.coassoc_threshold,
        sim_threshold=args.sim_threshold,
    )
    print(f"[INFO] valid samples: {len(base['key_order'])}, communities: {len(base['communities'])}")

    # core outputs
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

    sig_cols = [f"sig_{i:03d}" for i in range(base["sig_mat"].shape[1])]
    sig_df = pd.DataFrame(base["sig_mat"], columns=sig_cols)
    sig_df.insert(0, "subject_key", base["key_order"])
    sig_df = sig_df.merge(label_df, on="subject_key", how="left")
    sig_df.to_csv(out_dir / "subject_signatures.csv", index=False, encoding="utf-8-sig")
    base["sample_df"].to_csv(out_dir / "samples_used.csv", index=False, encoding="utf-8-sig")
    if not base["failures"].empty:
        base["failures"].to_csv(out_dir / "sample_failures.csv", index=False, encoding="utf-8-sig")

    # prototypes / discriminative edges
    proto_dir = out_dir / "prototypes"
    proto_dir.mkdir(parents=True, exist_ok=True)
    mean_adj = base["mean_adj"]
    key_order = base["key_order"]
    from step2_subject_graph_experiment import NODE_NAMES  # local import to avoid circular style issues

    all_adj = np.stack([mean_adj[k] for k in key_order], axis=0)
    global_proto = np.mean(all_adj, axis=0)
    disc_rows = []
    for cid, members in enumerate(base["communities"]):
        mem = sorted(members)
        mats = np.stack([mean_adj[k] for k in mem], axis=0)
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

    # outliers
    strength = {n: float(base["graph"].degree(n, weight="weight")) for n in base["graph"].nodes()}
    clustering = nx.clustering(base["graph"], weight="weight")
    betw = nx.betweenness_centrality(base["graph"], weight="distance", normalized=True)
    z_s = zscores(strength)
    z_c = zscores(clustering)
    z_b = zscores(betw)
    out_rows = []
    for n in base["graph"].nodes():
        score = max(0.0, -z_s[n]) + max(0.0, -z_c[n]) + max(0.0, z_b[n])
        out_rows.append(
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
    pd.DataFrame(out_rows).sort_values("outlier_score", ascending=False).to_csv(
        out_dir / "outliers.csv", index=False, encoding="utf-8-sig"
    )

    # bootstrap
    rng = np.random.default_rng(42)
    base_labels_vec = np.array([base["labels"][k] for k in key_order], dtype=int)
    boot_rows = []
    for b in range(args.bootstrap_runs):
        b_sig = []
        for k in key_order:
            f = base["window_features"][k]
            m = f.shape[0]
            take = max(2, int(round(args.bootstrap_frac * m)))
            idx = rng.integers(0, m, size=take)
            b_sig.append(signature_from_features(f[idx, :]))
        b_sig = np.vstack(b_sig)
        g_b = build_mutual_knn_graph(
            keys=key_order,
            sig=b_sig,
            ks=args.ks,
            meta=base["meta"],
            sim_threshold=args.sim_threshold,
            fallback_union_knn=True,
        )
        comm_b = consensus_communities(
            g=g_b,
            n_runs=args.n_consensus_runs,
            coassoc_threshold=args.coassoc_threshold,
        )
        lab_b = labels_from_communities(comm_b)
        b_vec = np.array([lab_b[k] for k in key_order], dtype=int)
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

    # ablation
    if not args.skip_ablation:
        abl_rows = []
        for w, kg, ks in product([40, 50, 60], [2, 3, 4], [5, 6, 8]):
            try:
                res = run_pipeline_v1(
                    records=records,
                    w=w,
                    s=args.stride,
                    kg=kg,
                    ks=ks,
                    eig_m=args.eig_m,
                    n_consensus_runs=args.n_consensus_runs,
                    coassoc_threshold=args.coassoc_threshold,
                    sim_threshold=args.sim_threshold,
                )
                keys_common = [k for k in key_order if k in res["labels"]]
                y0 = [base["labels"][k] for k in keys_common]
                y1 = [res["labels"][k] for k in keys_common]
                ari = adjusted_rand_score(y0, y1) if len(keys_common) > 3 else np.nan
                nmi = normalized_mutual_info_score(y0, y1) if len(keys_common) > 3 else np.nan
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

    # null comparison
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

    # external validation
    cov_gender = {k: base["meta"][k]["gender"] for k in key_order}
    cov_month = {k: base["meta"][k]["month"] for k in key_order}
    ext = {
        "gender": permutation_association(base["labels"], cov_gender, n_perm=args.perm_runs, seed=7),
        "month": permutation_association(base["labels"], cov_month, n_perm=args.perm_runs, seed=11),
    }
    save_json(ext, out_dir / "external_validation_permutation.json")

    # trial_id sensitivity
    meta_df = label_df.copy()
    left = meta_df[meta_df["month"] == str(args.months[0])][["student_id", "trial_id", "subject_key", "community"]].rename(
        columns={"trial_id": "trial_a", "subject_key": "key_a", "community": "comm_a"}
    )
    right = meta_df[meta_df["month"] == str(args.months[1])][["student_id", "trial_id", "subject_key", "community"]].rename(
        columns={"trial_id": "trial_b", "subject_key": "key_b", "community": "comm_b"}
    )
    pair = left.merge(right, on="student_id", how="inner")
    matched = pair[pair["trial_a"] == pair["trial_b"]].copy()
    sens = {"overlap_pairs_n": int(len(pair)), "matched_index_pairs_n": int(len(matched))}
    if len(matched) >= 4:
        matched_keys = sorted(set(matched["key_a"]).union(set(matched["key_b"])))
        idx = [key_order.index(k) for k in matched_keys]
        sig_sub = base["sig_mat"][idx, :]
        meta_sub = {k: base["meta"][k] for k in matched_keys}
        g_sub = build_mutual_knn_graph(
            keys=matched_keys,
            sig=sig_sub,
            ks=max(2, min(args.ks, len(matched_keys) - 1)),
            meta=meta_sub,
            sim_threshold=args.sim_threshold,
            fallback_union_knn=True,
        )
        c_sub = consensus_communities(g_sub, n_runs=args.n_consensus_runs, coassoc_threshold=args.coassoc_threshold)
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

    summary = {
        "n_loaded_records": len(records),
        "n_load_failures": int(load_failures.shape[0]),
        "n_valid_samples": len(key_order),
        "n_failed_samples": int(base["failures"].shape[0]),
        "n_communities": len(base["communities"]),
        "modularity_weighted": float(base["modularity"]),
        "n_edges_subject_graph": int(base["graph"].number_of_edges()),
        "method": "v1_consensus_mutual_knn",
        "params": vars(args),
    }
    save_json(summary, out_dir / "run_summary.json")
    print("[OK] done. Outputs:", out_dir)


if __name__ == "__main__":
    main()
