# Evaluation Metrics and Experimental Setup

This document precisely defines the evaluation metrics and experimental setup used in the tolerance-sweep experiments for lane centerline reconstruction. All definitions are grounded in the implementation in `EvalBaseline/evaluate_against_gt.py` and the sweep runner `EvalBaseline/runners/run_tolerance_sweep.py`.

## Datasets and Ground Truth
- __Datasets__: `intersection`, `curved`, `merge`.
- __Ground truth (GT) centerlines__ are loaded by `load_gt_lines()` from:
  1) `polys/shapefile/lane_gt/final/*.geojson` (preferred), else
  2) shapefiles under `polys/shapefile/<dataset>/*.shp`.
- Input coordinates (lon, lat) are converted to a local planar XY (meters) via an equirectangular mapping at the mean location of the dataset:
  - m_per_deg_lat ≈ 111,320; m_per_deg_lon ≈ 111,320 × cos(lat0).
  - See `lonlat_to_local_xy_builder()` for details.

## Predictions (Methods)
- __LaneID__: `EvalBaseline/output/laneid/<dataset>/centerlines.geojson`
- __Ahmed2012__: `EvalBaseline/output/ahmed/{graph_vertices.txt, graph_edges.txt}` (Mercator fallback handled)
- __DeepMG__: skeleton bitmap from `Baselines/DeepMG/geometry_translation/results/<run>/concat/pred_thinned.{png,pgm}`, mapped using `Baselines/DeepMG/data/conf_<dataset>.json`
- __Arman__: `Baselines/arman/output/vectors/<dataset>/{centerlines,lane_boundaries}.geojson`

Each method’s polylines are converted to local XY and simplified/merged via `multilines_and_length()` which applies `unary_union + linemerge` and filters zero-length segments.

## Geometry Simplification and Buffering
- __Simplification__: `SIMPLIFY_TOL = 2.0 m` (Shapely `simplify(..., preserve_topology=True)`).
- __Buffer parameters__: `BUFFER_KW = {resolution=4, cap_style=2, join_style=2, mitre_limit=2.0}` (flat caps, miters limited, reduced resolution) to control buffer geometry complexity.
- These parameters are applied consistently when forming tolerance buffers.

## Core Overlap Metrics (per dataset, method, tolerance)
Let G be the GT MultiLineString and P be the predicted MultiLineString in local meters. Let |·| denote 1D length (meters) of a geometry.

- __GT buffer__: `B_t(G) = buffer(simplify(G, 2 m), tol_m)`.
- __Pred buffer__: `B_t(P) = buffer(simplify(P, 2 m), tol_m)`.

- __Correctness__ (fraction of predicted length within tol of GT), implemented in `coverage_correctness_f1()`:
  correctness = |simplify(P, 2 m) ∩ B_t(G)| / |P|, with 0 if |P|=0.

- __Coverage__ (fraction of GT length within tol of prediction):
  coverage = |G ∩ B_t(P)| / |G|, with 0 if |G|=0.

- __F1 score__ (harmonic mean):
  F1 = 2 × correctness × coverage / (correctness + coverage), with 0 when denominator is 0.

All three are recorded to 4 decimal places; `pred_len_m` and `gt_len_m` are recorded to 2 decimals.

## Symmetric Distance Statistics
Defined in `symmetric_distance_stats()` as robust, symmetric point-to-curve distances:
- Sampling step s = max(1.0 m, tol_m/5). Sample equidistant points along both G and P.
- GT→Pred distances: d_gp = { distance(P, p) : p in sampled points on G }.
- Pred→GT distances: d_pg = { distance(G, q) : q in sampled points on P }.
- Reported statistics (meters): median (p50) and 95th percentile (p95) of d_gp and d_pg, rounded to 3 decimals.

## APLS‑lite Connectivity Score
Implemented in `apls_lite()` as a light-weight, shortest-path similarity on graphs built from polylines:
- Build undirected graphs from G and P with nodes at rounded coordinates (3 decimals) and edges between consecutive polyline vertices, weighted by Euclidean length.
- Sample `n_pairs = 25` GT origin–destination node pairs whose true shortest-path length L_gt lies in [lmin=50 m, lmax=300 m]. Dijkstra is used on GT.
- For each pair, snap both endpoints to their nearest nodes in the predicted graph and compute L_pred via Dijkstra. If unreachable, treat as ∞.
- Pair score: s = 1 − min(1, |L_pred − L_gt| / max(1e−6, L_gt)). If L_pred=∞, s = 0.
- APLS‑lite = mean of pair scores; default RNG seed is 1337.

## Bootstrap 95% Confidence Intervals
Implemented in `bootstrap_ci()` with segment-level resampling over GT segments (after `unary_union/linemerge`):
- Precompute for each GT segment s:
  - len_s = |s|
  - cov_len_s = | s ∩ B_t(P) |
  - corr_len_s = | P ∩ buffer(s, tol_m) |
- For each bootstrap resample (N segments with replacement; N = number of segments; default n_boot = 200):
  - coverage_b = sum(cov_len_s) / sum(len_s)
  - correctness_b = sum(corr_len_s) / |P|  [approximation: fixed denominator |P| for stability]
  - f1_b from coverage_b, correctness_b
  - Clamp all to [0, 1]
- 95% CI bounds are empirical quantiles at 2.5% and 97.5% of the bootstrap distributions, rounded to 4 decimals.

## Tolerance Sweep and AUC
The sweep is orchestrated by `EvalBaseline/runners/run_tolerance_sweep.py` over tolerances {5, 7.5, 10, 12.5, 15, 20} meters by default. Output CSV: `coverage_correctness_f1_all_tolerances_tuned.csv` plus summaries:
- __F1-vs-tolerance AUC per dataset/method__: trapezoidal integration of F1(t) over [t_min, t_max]. With points (t_i, F1_i) sorted by t:
  AUC = Σ_i (t_{i+1} − t_i) × (F1_i + F1_{i+1}) / 2.
  Normalized AUC = AUC / (t_max − t_min).
- __Connectivity summary__: mean/min/max of APLS‑lite across tolerances.
- __Distance summary__: p50/p95 GT→Pred and Pred→GT reported at tolerance closest to 10 m (fallback to mean across tolerances).

## Reproducibility and File Outputs
- Single-tolerance evaluation entry point: `evaluate_dataset()`; writer: `write_results()`.
- Sweep runner: `run_tolerance_sweep.py` creates a timestamped directory under `EvalBaseline/output/combined/sweeps/` containing:
  - `coverage_correctness_f1_all_tolerances_tuned.csv`
  - `auc_by_dataset.csv`, `auc_overall.csv`
  - `connectivity_by_dataset.csv`, `distance_by_dataset.csv`

## Notes and Implementation Details
- Overlap computations use Shapely `intersection` length on MultiLineStrings and tolerance buffers with the parameters above.
- Simplification is applied prior to buffering to reduce numerical complexity; this is consistent for both GT and predictions as used in the metric definitions.
- All computations operate in local XY meters derived from lon/lat via an equirectangular approximation at dataset-mean latitude.
