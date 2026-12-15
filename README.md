# ATDC-experiments

[![DOI](https://zenodo.org/badge/1463543432.svg)](https://doi.org/10.5281/zenodo.25033077)
[![Companion: ATDC-py DOI](https://zenodo.org/badge/1477354254.svg)](https://doi.org/10.5281/zenodo.25032582)

Research record and reproducible benchmarks of ATDC (A Toolkit for Density
Clustering), the Python and R packages
[ATDC-py](https://github.com/dsc-chiba-u/ATDC-py) and
[ATDC-r](https://github.com/dsc-chiba-u/ATDC-r).

The name of the software is "A Toolkit for Density Clustering". The research
phases recorded here (Phases 1–2 and Phase A) began under the working name
"Adaptive Topological Density Clustering"; that name is not used for the
software, because nothing adaptive is part of it (see "The name" below). The
reports of those phases are kept as they were written.

**Current state (Phase A, November 2026).** The research question below was
answered in the negative (Phases 1–2). The project then turned to research
software: is the method that selective refinement could not beat — the uniform
subsample density cluster tree — a sound basis for an R and a Python package?
Phase A measured that before any package was written. Its report is
[`docs/phaseA_report.md`](docs/phaseA_report.md). The judgement: the software
is sound, the purpose first stated for it is not supported — **GO as a density
cluster tree toolkit** for data with at least about a thousand rows and about
ten dimensions or fewer; **not as a validator of k-means analyses**. The
decision was taken in December 2026 (next paragraph); the packages live in
their own repositories and this one remains the research record.

**Software phase (from 9 December 2026).** The maintainers decided: research
on new algorithms and on high dimension is closed, and the uniform subsample
tree is built as research software for SoftwareX — a Python package
([ATDC-py](https://github.com/dsc-chiba-u/ATDC-py)) and an R package
([ATDC-r](https://github.com/dsc-chiba-u/ATDC-r)), both named `atdc`
("A Toolkit for Density Clustering"), from one specification. This
repository keeps the research record and the benchmarks of the packages.
Progress, in Japanese: [`docs/softwarex_progress_ja.md`](docs/softwarex_progress_ja.md).

**High-dimension study (December 2026).** A follow-up asked why the tree
fails in high dimension and whether existing techniques repair it
([`docs/highdim_report.md`](docs/highdim_report.md)). The density estimate
and the subsample are not at fault; the threshold fails first, then the
neighbour graph, because a density in many irrelevant coordinates is the
wrong object at any attainable sample size. Where the structure lies in a
few directions that stand above a bulk of noise, principal components bring
the tree back to its low-dimensional accuracy; where the structure itself
has an intrinsic dimension of about twenty (text embeddings) nothing does.
Recommendation: the plan stands, with three additions to the specification
(a reference floor for the threshold, a statement about the dimension, a
reduction helper) and no new algorithm.

## Question

> Accurate recovery of density cluster hierarchies may not require uniformly
> accurate estimation of the underlying density function. Selective refinement
> of density and connectivity estimates near uncertain merging events may
> improve computational efficiency and statistical accuracy of hierarchical
> clustering.

This repository tests that hypothesis with one concrete algorithm:

* **Stage A** — merge tree (0-dimensional persistence, as in ToMATo) of a kNN
  log-density on a random subsample;
* **Stage B** — full-data density re-estimation only at the peaks and saddles of
  merge events whose log-prominence may still reach the threshold τ, with the
  tree re-derived lazily until every retained event is verified.

## Result

**Phase 2 judgement: PIVOT** ([`docs/evaluation_v2.md`](docs/evaluation_v2.md)).
Phase 1 ended in REVISE ([`docs/evaluation.md`](docs/evaluation.md)).

Two independent designs of selective refinement were built and compared with
the simplest alternative, *uniform refinement*: take m random points, give each
its kNN density in the full data, run ToMATo on their kNN graph, label the rest
by nearest vertex.

* **v1** (coarse subsample tree, then full-data densities at undecided peaks and
  saddles) beat random refinement but not uniform refinement at equal cost. Its
  overhead exceeded the density evaluations it saved.
* **v2** (uniform refinement on a few hundred vertices, then ascent of
  near-threshold peaks, new vertices at merge locations, optional verification
  of long edges and a held-out test on a disjoint half of the data) ties with
  uniform refinement at equal wall time on unused seeds: exact recovery of the
  true modes 0.917 vs 0.917, difference 0.000 [−0.05, +0.05] over 120 paired
  runs. It places peaks closer to the true modes (+0.07 strict peak F1) and
  loses on a 64-cluster data set.
* The method neither design could beat is the useful result: at n = 10⁶ uniform
  refinement on 1 000 vertices takes 0.85 s and 6 MB against 16.3 s and 3 GB for
  GUDHI's ToMATo on all points, with comparable recovery. It combines known
  ideas (DBSCAN++-style subsample density, ToMATo's tree) and is not claimed as
  new.

## Phase A in brief

* **Subsample size.** From 4 000 vertices the subsample tree is as accurate as
  the tree on all 20 000 points (exact recovery of the true modes 0.86 against
  0.84). What it loses is predictable: in 2-D a cluster is found when about 12
  or more vertices fall into it, so a 0.5 % cluster needs m ≥ 4 000; in ten
  dimensions 20–30 vertices are needed. The loss is invisible to a stability
  diagnostic. Sixty-four clusters of 312 rows each are not all found even with
  every point (57.7): that is a limit of the bandwidth, not of the subsample.
* **Dimension.** Right up to d ≈ 5, usable at 10, wrong from 20 when the extra
  coordinates are noise — with all points as well. On 50-d expression data and
  384-d text embeddings as given the tree is unstable; after reduction to 5–10
  dimensions it is level with or above HDBSCAN and at or below k-means.
* **Existing tools.** Same partition as GUDHI's ToMATo (ARI 0.909 against
  0.908 on the true basins), level with densityCut (0.931 over 18 sets; 0.927
  against 0.957 for the tree without the one set built to be undecidable), far
  above HDBSCAN at its defaults (0.464). AuToMATo at its defaults keeps only
  very prominent clusters (0.619 against 0.904 on the 16 sets it completed)
  and needs minutes to hours per fit; the reference is the tree's own target.
* **Sample size.** The tree needs 100–400 rows per cluster where k-means needs
  a few dozen in total; on small tables it reports one cluster where k-means is
  right.
* **As a check of a k-means partition.** On 16 public tables the tree
  confirmed the partition on 2, contradicted it on 1 and could say nothing on
  13, as given and after reduction by principal components alike. A parametric
  check keeps that silence from being read as a refutation; it cannot turn it
  into an answer.
* **Cost.** A million rows in 2-D: 0.9 s and 0.2 GB against 16 s and 3.3 GB
  for ToMATo on all points. Approximate neighbour search does not pay (the
  index costs more than the m exact queries) and is dropped.
* **What exists already.** Each of the three diagnostics of the plan is
  available somewhere: the prominence path from GUDHI's `Tomato` in two lines,
  tree plots from hdbscan (both languages) and TDA, resampling stability from
  fpc in R, a bootstrap rule for the threshold from AuToMATo. Missing are a
  prominence-pruned density tree in R, stability as a function of the
  threshold, a statement of resolution, and the same analysis in both
  languages.
* **The name.** "Adaptive" no longer describes anything that would be
  shipped; the report proposes `atdc` without that expansion. (Decided in
  December 2026: ATDC stands for "A Toolkit for Density Clustering".)
* **R and Python.** An R prototype written from the description reproduces the
  Python reference exactly on shared vertices (densities to 9e-14, identical
  graph, peaks and labels) at 1.0–1.3 times the Python time in 2-D and two to
  three times from ten dimensions.

## High-dimension study in brief

Data with known signal coordinates (2-D structure plus noise coordinates; the
same structure on a rolled-up sheet; structure in every coordinate), oracle
references, development seeds 1100–1104 and report seeds 1200–1209.

* **What fails first.** With noise coordinates at the cluster scale the ARI
  at the default threshold is 0.71 / 0.53 / 0.32 at D = 10 / 20 / 50. The best
  threshold in hindsight gives 0.90 / 0.75 / 0.44, the exact D-dimensional
  density on top of that 0.93 / 0.77 / 0.49, and the estimator on the two
  signal coordinates 0.98 at every D. The kNN estimate ranks the vertices as
  the true density does (0.98); that density is dominated by the noise
  coordinates (rank correlation with the signal density 0.26 at D = 20).
* **No graph or density variant helps** (mutual kNN, shared neighbours, local
  scaling, midpoint check; K = 20–400, distance to measure, kernel, per-point
  dimension, PAk), nor do more vertices.
* **The default threshold is not calibrated above ten dimensions**: one
  20-dimensional Gaussian is split in nine cases of ten. A reference floor
  (largest prominence on samples of one Gaussian with the covariance of the
  data) reduces that to one in ten and gains 0.07 ARI at D = 10–20; it does
  not restore resolution.
* **More rows** help slowly at D = 10 (0.68 → 0.87 for 64 times the data)
  and not at D = 20 or 50: the neighbourhood radius shrinks like n^(−1/D).
* **Principal components above the noise bulk** give 0.98–0.99 at every
  dimension up to 100 when the signal has the larger variance — the tree of
  the signal coordinates, not only a partition. Keeping too many components
  (10: 0.70), whitening or standardising (0.04 at D = 20) undo it. When the
  noise is louder than the signal PCA fails (0.24) and least-Gaussian
  directions (FastICA) still find the structure (0.88–0.96).
* **Curved sheet.** Exact without noise at any ambient dimension; with noise
  around the sheet PCA (0.87–0.97) or a local PCA projection (0.93–0.98)
  repair it; UMAP tears a noise-free sheet into 25 clusters.
* **Real data.** Cells (50 principal components, a visible bulk): reduction
  and the reference floor take the agreement with five major cell classes
  from 0.39 to 0.76; the eleven annotated types stay at 0.24. Documents (384-d
  embeddings, no bulk, intrinsic dimension 22): nothing linear helps; UMAP
  gives reproducible partitions (ARI 0.38–0.41) that belong to the embedding.
* **Existing tools.** On the observed data every density method fails alike
  (subsample tree 0.52, the same on all rows 0.52, ToMATo 0.45, HDBSCAN 0.04
  on twelve sets of the first kind); after the reduction the tree is the most
  accurate method compared (0.99; ToMATo 0.96; HDBSCAN 0.79 at its best
  setting). k-means with the true k (0.79) and Leiden (0.76) work on the
  observed data without reduction: the neighbour graph still knows cluster
  membership when it no longer resolves density levels.
* **Cost.** The reduction makes the pipeline no slower (1.0 s against 1.3 s
  for 20 000 × 50, 72 s against 84 s for a million rows): the estimator then
  runs in two dimensions. The reference floor adds ten fits; the local
  projection costs 10–22 times the fit and scales with all rows; UMAP takes
  39–108 s.
* **R and Python.** PCA, the reference floor on shared samples and the local
  projection agree to 10⁻¹² with identical labels; FastICA agrees to a few
  degrees; UMAP cannot be made identical.

## Software phase in brief

The packages ([ATDC-py](https://github.com/dsc-chiba-u/ATDC-py),
[ATDC-r](https://github.com/dsc-chiba-u/ATDC-r)) implement one specification
(version 1.0, in the package repositories). Their benchmarks are here
([`docs/softwarex_benchmark.md`](docs/softwarex_benchmark.md)); every run
calls the installed packages in processes of their own.

* **Structures.** On compact groups, small groups, a hierarchy and unimodal
  data (20 000 rows, ten repetitions) the package is as accurate as ToMATo on
  all rows (adjusted Rand index 0.95–0.99; sixteen groups 0.93 against 0.96).
  Rings are split in 3 runs of 10 at the default threshold (HDBSCAN: exact).
  k-means with the true number of clusters is as good on compact Gaussian
  groups, in any number of columns.
* **Columns.** With two structured directions among 10, 20, 50 columns the
  default fit falls to 0.79, 0.61, 0.38 and is flagged; `pca="mle"` restores
  0.98. Parallel analysis selects the two directions in 56 % of the runs
  (100 % on standardised columns), the evidence in 100 %; neither works when
  the structure has the smaller variance.
* **Two packages.** Given the same vertices, R and Python return identical
  labels (66 of 66 fits); the report files of four analyses are identical
  byte for byte.
* **Cost** (one core, measured alone). A million rows take about 1 s in two
  columns, 23 s (Python) and 44 s (R) in ten, 47 s and 95 s in fifty; from
  100 000 to a million rows the time grows by a factor of 5 to 9. For
  100 000 rows in fifty
  columns ToMATo on all rows needs 22 minutes, HDBSCAN 7 minutes, ATDC 5 s
  and 12 s. k-means is faster than ATDC in many columns.

## Documents

| File | Content |
|---|---|
| [`docs/softwarex_progress_ja.md`](docs/softwarex_progress_ja.md) | Software phase: report of every phase, in Japanese (self-contained) |
| [`docs/softwarex_benchmark.md`](docs/softwarex_benchmark.md) | Benchmarks of the packages: structures, PCA modes, cost, agreement of R and Python, real data |
| [`docs/softwarex_requirements.md`](docs/softwarex_requirements.md) | What SoftwareX asks for (template version 6, March 2026) |
| [`paper/softwarex/`](paper/softwarex/) | Manuscript in the journal's template; figures and numbers are generated |
| [`docs/highdim_report.md`](docs/highdim_report.md) | High-dimension study: what fails first, what repairs it, consequences |
| [`docs/highdim_memo_ja.md`](docs/highdim_memo_ja.md) | The same in Japanese: a self-contained summary |
| [`docs/highdim_literature.md`](docs/highdim_literature.md) | prior work and software for the high-dimension study |
| [`docs/phaseA_report.md`](docs/phaseA_report.md) | Phase A: measurements, judgement, decisions needed |
| [`docs/phaseA_memo_ja.md`](docs/phaseA_memo_ja.md) | Phase A in Japanese: a self-contained summary of the report |
| [`docs/phaseA_spec_draft.md`](docs/phaseA_spec_draft.md) | common specification for both languages, draft 0.1; section 17: additions proposed by the high-dimension study |
| [`docs/phaseA_api.md`](docs/phaseA_api.md) | architecture, R and Python APIs, conformance plan (proposal) |
| [`docs/phaseA_software_survey.md`](docs/phaseA_software_survey.md) | existing software, literature, SoftwareX requirements |
| [`docs/literature_review.md`](docs/literature_review.md) | competing methods, what is not new, the remaining claim |
| [`docs/algorithm_design.md`](docs/algorithm_design.md) | candidate designs, the chosen one, pseudocode, cost, limits |
| [`docs/evaluation.md`](docs/evaluation.md) | Phase 1: results, failure cases, judgement |
| [`docs/refinement_v2.md`](docs/refinement_v2.md) | Phase 2: why v1 lost, candidate designs, v2 |
| [`docs/evaluation_v2.md`](docs/evaluation_v2.md) | Phase 2: audit, final comparison, ablation, judgement |

## Implementation status

| Part | Status |
|---|---|
| Merge tree on graphs (`src/atdc/mergetree.py`) | done; tested against hand computation, brute force and GUDHI ToMATo |
| v1: Stage A, Stage B, uniform controls (`src/atdc/core.py`) | done |
| v2: adaptive graph refinement, held-out test (`src/atdc/v2.py`) | done; graph logic tested against the true density |
| Exact-density synthetic data, true trees, metrics | done |
| Wrappers: GUDHI ToMATo, HDBSCAN, DADApy (ADP), AuToMATo | done (their own packages) |
| Uniform subsample tree, reference implementation (`src/atdc/subsample.py`) | done (Phase A); equal to `ATDC2` without refinement on the same vertices |
| True trees of Gaussian mixtures in any dimension (`src/atdc/truth_gmm.py`) | done (Phase A) |
| Stability path and listing of stable thresholds (`src/atdc/diagnostics.py`) | prototype (Phase A) |
| R prototype of the estimator (`benchmarks/r/atdc_proto.R`) | done (Phase A); used only to measure agreement and speed |
| densityCut | run in Phase A through its R package (Bitbucket, 0.0.1); not run in Phases 1–2 |
| Leiden | run in Phase A (`leidenalg`) |
| AuToMATo | Phase 1 (n = 5 000) and Phase A (n = 20 000): 16 of 18 data sets; the two ten-dimensional ones were stopped (about three hours per fit) |
| Nested multi-level refinement, adaptive bandwidth, stratified vertex selection | **not implemented** (see design documents) |
| Real data | Phase A: 16 public tables, 68 579 cells (PCA-50), 18 221 documents (384-d and 768-d embeddings) |
| High-dimension study utilities (`src/atdc/highdim.py`): data with known signal coordinates, representations, graph and density variants, reference floor, local projection | study code, tested (`tests/test_highdim.py`); not package code |
| R versions of the candidate preparations (`benchmarks/r/hd_cross_language.R`) | done; used only to measure agreement with Python |
| R and Python packages | in their own repositories (ATDC-py, ATDC-r); benchmarks here call the installed packages (`benchmarks/pkg_worker.py`, `pkg_once.py`, `r/pkg_worker.R`) |
| Manuscript | draft in `paper/softwarex/` |

## Running

```sh
# environments (project-local; the global Python is untouched)
mamba env create -p ./.conda-env -f environment.yml
mamba create -p ./.conda-env-dadapy -c conda-forge python=3.11 "numpy<2" scipy scikit-learn pip
./.conda-env-dadapy/bin/pip install dadapy==0.3.4        # optional, for the ADP comparison

PY=./.conda-env/bin/python
$PY -m pytest tests -q                    # 53 tests, half a minute

$PY benchmarks/02_sensitivity.py          # development seeds: parameter choice
$PY benchmarks/01_ablation.py             # coarse / uniform / random / selective / full
$PY benchmarks/01_ablation.py --n 200000 --seeds 5 --tag n200k \
     --datasets gauss3_close hetero moons circles hier unimodal gauss3_noise3
$PY benchmarks/03_competitors.py          # + ToMATo (GUDHI), HDBSCAN, DADApy
$PY benchmarks/03_competitors.py --n 5000 --seeds 3 --automato --tag automato_n5k \
     --datasets gauss3_close hetero moons circles hier unimodal
$PY benchmarks/03b_hdbscan.py             # HDBSCAN with noise-aware scoring
$PY benchmarks/05_tradeoff.py             # accuracy against cost
$PY benchmarks/05_tradeoff.py --tag many --datasets many64
$PY benchmarks/05_tradeoff.py --n 100000 --seeds 5 --tag many_n100k --datasets many64
$PY benchmarks/04_scaling.py              # time by stage and peak memory (run alone)
$PY benchmarks/06_report.py               # results/summary/*.csv, results/figures/*.png

# Phase 2
$PY benchmarks/09_audit.py                # stability of the ground-truth tree
$PY benchmarks/07_v2_dev.py               # development seeds 200-204
$PY benchmarks/07b_v2_dev_lean.py         # development seeds 205-214
$PY benchmarks/08_v2_final.py             # final seeds 300-309 (run alone: wall time)
$PY benchmarks/08_v2_final.py --n 200000 --seeds 5 --tag n200k --no_hdbscan \
     --datasets gauss3_close hetero moons circles hier unimodal gauss3_noise3 hier_noise3 many64
$PY benchmarks/10_v2_scaling.py           # time by stage and memory (run alone)
$PY benchmarks/11_report_v2.py            # results/summary/08_*, results/figures/08_*

# Phase A (R environment and data environment: see environment.yml)
./.conda-env-data/bin/python benchmarks/data_prep.py pbmc      # data/pbmc68k_pca50.npy
./.conda-env-data/bin/python benchmarks/data_prep.py text      # data/ng20_*.npy
$PY benchmarks/12_subsample.py --tag dev --variants base kg5 kg20 mid     # seeds 400-404
$PY benchmarks/12_subsample.py --tag final --seed0 500 --seeds 10         # seeds 500-509
$PY benchmarks/13_dimension.py --tag dev2                                 # seeds 400-404
$PY benchmarks/13_dimension.py --tag final --seed0 500 --seeds 10
$PY benchmarks/15_competitors_A.py --tag main
$PY benchmarks/17_tabular.py --tag main2            # 16 public tables (scikit-learn, OpenML)
$PY benchmarks/19_small_n.py --tag main
$PY benchmarks/20_real_data.py --tag main
$PY benchmarks/21_detectability.py --tag main        # also --tag pca10 --pca 10, --tag pca5 --pca 5
$PY benchmarks/21_detectability.py --synthetic       # the same check where the answer is known
$PY benchmarks/23_rare_dimension.py --tag main       # small clusters in 2, 5, 10 dimensions (seeds 820-829)
$PY benchmarks/15_competitors_A.py --tag automato --only_automato --jobs 20   # AuToMATo, same data and seeds
$PY benchmarks/22_existing_features.py --tag main    # what GUDHI, hdbscan, AuToMATo, TDA, dbscan, fpc return
$PY benchmarks/14_cross_language.py --tag main --repeat 3   # R against Python (run alone)
$PY benchmarks/14_cross_language.py --tag matrix --nn matrix dbscan --backend auto \
     --configs hier_noise8:20000:1000 hier_noise8:200000:1000 blobs5_d20:20000:1000 \
               blobs5_d20:20000:4000 hier_noise48:20000:4000      # R matrix search (run alone)
$PY benchmarks/16_cost.py --tag main                # time by stage, memory (run alone; hours)
$PY benchmarks/16_cost.py --tag brute2 --only sub:brute
$PY benchmarks/16_cost.py --tag automato --only automato --timeout 3600
$PY benchmarks/24_automato_bootstrap.py              # one bootstrap fit of AuToMATo in 2, 5, 10 dimensions
$PY benchmarks/finish_partial.py NAME --reason TEXT  # metadata for a run stopped by hand
$PY benchmarks/18_report_A.py                       # results/summary/A_*, results/figures/A_*

# High-dimension study (development seeds 1100-1104: --tag dev; report seeds: as below)
$PY benchmarks/26_hd_decompose.py --tag final --seed0 1200 --seeds 10     # values, graph, labels apart (oracle references)
$PY benchmarks/26b_hd_pak.py --tag final                                  # DADApy densities on the same graph
$PY benchmarks/25_hd_subspace.py --tag final --seed0 1200 --seeds 10 --skip "pca3|pcaw5|pcaw20|rp5"   # representations
$PY benchmarks/27_hd_threshold.py --tag final --seed0 1200 --seeds 10 --Ks_rules 100   # bandwidth, threshold rules
$PY benchmarks/28_hd_embeddings.py --tag main                             # the two real data sets
$PY benchmarks/29_hd_sample_size.py --tag main                            # n up to 320 000 (seeds 1300-1302)
$PY benchmarks/31_hd_local.py --design final --tag final --seed0 1200 --seeds 10   # local projection, kNN mean
$PY benchmarks/32_hd_compare.py --tag final                               # next to ToMATo, HDBSCAN, k-means, Leiden
$PY benchmarks/34_hd_cross_language.py --tag main                         # R against Python
$PY benchmarks/30_hd_cost.py --tag main                                   # end-to-end time and memory (run alone)
$PY benchmarks/33_report_H.py                                             # results/summary/H_*, results/figures/H_*

# Software phase: the installed packages (ATDC-py in ../ATDC-py/.venv, ATDC-r in ./.conda-env-r)
$PY benchmarks/35_pca_selection_dev.py --tag dev                          # candidate definitions of the PCA modes (seeds 1600-1602)
$PY benchmarks/36_structure.py --tag dev --seed0 1800 --seeds 3           # structures, development seeds
$PY benchmarks/36_structure.py --tag final                                # structures next to ToMATo, HDBSCAN, DBSCAN, k-means (seeds 1900-1909)
$PY benchmarks/38_pca_rules.py --tag final                                # what the PCA modes select (seeds 1700-1709)
$PY benchmarks/39_real.py --tag main                                      # the two real data sets
$PY benchmarks/41_cross_language.py --tag main                            # R against Python on real runs (packages 0.9.0)
$PY benchmarks/41_cross_language.py --tag v091                            # the same with packages 0.9.1
$PY benchmarks/37_cost.py --tag main                                      # time and memory, packages 0.9.0 and existing methods (run alone; 2 hours)
$PY benchmarks/37_cost.py --tag v091 --only atdc                          # the packages alone at 0.9.1 (run alone; 25 minutes)
$PY benchmarks/40_report_S.py                                             # results/summary/S_*, results/figures/S_*
(cd paper/softwarex && $PY make_numbers.py && ../../../ATDC-py/.venv/bin/python make_figures.py \
   && latexmk -pdf atdc_softwarex.tex)                                    # manuscript
```

All methods run single-threaded. Seeds: Phase 1 reported on 0–9 with Stage B
parameters chosen on 100–104; Phase 2 developed on 200–214 and reported on
300–309; Phase A developed on 400–404 and reported on 500–519, with 700–702
for cost, 800 and 810 for the public tables, 811–815 for the controlled cases
of the detectability check, 820–829 for small clusters by dimension and 900
for the real data; the high-dimension study developed on 1100–1104 and reported on
1200–1209, with 1300–1302 for the sample size, 1400–1402 for cost, 1500 for the R
comparison and 910–912 for the real-data vertex draws. `results/raw/01_ablation_v1.csv` is the first Phase-1 run, made before
its parameter choice. The development rounds 07 and 07b were run as four
processes and concatenated.

## Layout

```
src/atdc/      mergetree.py  core.py (v1)  v2.py  density.py  datasets.py  truth.py  metrics.py  baselines.py
               subsample.py  truth_gmm.py  diagnostics.py                      (Phase A)
               highdim.py                                                      (high-dimension study)
tests/         correctness of the tree, the estimators and the ground truth
benchmarks/    numbered scripts; each writes results/raw/NN_*.csv
benchmarks/r/  R prototype, Rcpp loop used for timing only, densityCut runner, checks of existing R packages
data/          real data prepared by data_prep.py (not in git; provenance in data/*.json)
results/raw/       one row per run
results/summary/   tables built by 06_report.py, 11_report_v2.py, 18_report_A.py, 33_report_H.py
results/figures/   figures built by the same scripts
docs/          literature review, design, evaluations, Phase A report and proposals
```

## Minimal example (Phase A reference implementation)

```python
import numpy as np, sys
sys.path.insert(0, "src")
from atdc import datasets
from atdc.subsample import SubsampleTree
from atdc.diagnostics import default_K, noise_floor

X = datasets.make("hier").sample(20000, np.random.default_rng(0))
K = default_K(len(X))
fit = SubsampleTree(X, m=4000, K=K, seed=0, dim="auto")
est = fit.estimate(noise_floor(K))          # labels for all rows at the default threshold
print(len(est.peak_idx), "clusters;", fit.n_clusters(2.0), "at threshold 2")
```

## Minimal example (Phases 1–2)

```python
import numpy as np, sys
sys.path.insert(0, "src")
from atdc import datasets
from atdc.v2 import ATDC2

X = datasets.make("hier").sample(20000, np.random.default_rng(0))

# uniform refinement: 1000 vertices with full-data densities, ToMATo tree
est = ATDC2(X, K=100, m0=1000, seed=0).estimate(tau=0.5)

# v2: fewer vertices, then ascent and saddle vertices
est2 = ATDC2(X, K=100, m0=400, seed=0).refine(0.5, hidden=False, edges=False).estimate(0.5)
print(len(est.peak_idx), len(est2.peak_idx), "clusters")
```
