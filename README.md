# Cohort Discovery from Gait Coupling Networks

Zhe (Neko) Jin · CS 485, Deep Learning on Graphs · Emory University · Spring 2026

This course project studies gait coordination using subject similarity graphs. I built a pipeline that segments multivariate motion traces, constructs joint-coupling graphs, summarizes their structural and spectral properties, and uses Louvain modularity optimization to identify communities. The original analysis evaluated community stability using bootstrap resampling, a degree-preserving null model, and parameter sensitivity analysis.

## Run the analysis

Install the requirements with `python -m pip install -r requirements.txt`. For each month, place a processed manifest at `<data-root>/<month>/processed_raw/processed_manifest.csv`. The manifest expects `student_id`, `gender`, `trial_id`, and `raw_timeseries_path`. The trace CSVs contain the joint-angle channels identified by `NODE_NAMES` in the analysis script.

From the repository root, run the graph analysis against your authorized local inputs:

```text
python scripts/step2_subject_graph_experiment.py --data-root /path/to/authorized/data --window 60 --kg 4 --ks 6
```

The analysis writes community assignments, graph edges, and validation summaries to the local `outputs/` directory.

## Analysis scripts

- `step1_raw_extract_and_report.py` prepares motion traces and processed manifests.
- `step2_subject_graph_experiment.py` builds the subject graph, detects communities, and runs the bootstrap and null comparisons.
- `step2_stability_v1.py` and `step2_stability_v2.py` implement alternative stability configurations.
- `step3_prepost_analysis.py` and the step 4 scripts implement paired and spatiotemporal follow-up analyses for appropriately authorized inputs.
