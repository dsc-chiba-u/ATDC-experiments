# CLAUDE.md — ATDC-experiments

## What this repository is

Research record and benchmarks of ATDC. The name of the software is
"A Toolkit for Density Clustering" (final; confirmed by the director on
15 December 2026). "Adaptive Topological Density Clustering" was the working
name of the research phases; it stays in the records of those phases
(`docs/phaseA_report.md`, `docs/phaseA_memo_ja.md`) and is used nowhere else.
Phases 1–2 tested a hypothesis — does *selective* refinement of density
estimates near uncertain merge events recover a density cluster tree more
cheaply than uniform refinement? — and answered no. Phase A (after the pivot to
research software for SoftwareX, R and Python) measured whether the uniform
subsample tree is a sound basis for a package. This repository stays an
experiment repository; packages, when built, go into their own repository.

Read first: `docs/softwarex_progress_ja.md` (state of the software phase:
the two packages ATDC-py and ATDC-r, Japanese), `docs/highdim_report.md` (December 2026: why the tree fails in
high dimension and what repairs it; **the plan stands, three additions to the
specification proposed, the high-dimension line is closed**),
`docs/phaseA_report.md` (Phase A measurements and judgement:
**GO as a density cluster tree toolkit, not as a validator of k-means
analyses**; decisions pending), `docs/phaseA_spec_draft.md`
and `docs/phaseA_api.md` (proposals), `docs/evaluation_v2.md` (Phase 2:
**PIVOT**), `docs/refinement_v2.md`, `docs/evaluation.md`,
`docs/algorithm_design.md`, `docs/literature_review.md` and
`docs/phaseA_software_survey.md` (what is not new, what exists).

## State of the research (after Phase 2)

- Two designs of selective refinement (v1 `core.py`, v2 `v2.py`) were tested.
  Neither beats **uniform refinement** (m random vertices with full-data kNN
  densities, ToMATo on their graph) at equal wall time. v2 vs uniform on unused
  seeds: exact mode recovery 0.917 vs 0.917, difference 0.000 [−0.05, +0.05].
- Structural reason: one density evaluation costs ~10 µs, a few hundred to a few
  thousand consistent vertices suffice, and wall time is dominated by the
  full-data index and the labelling. There is nothing left for an adaptive
  strategy to save in low dimension.
- What v2 does improve: peak location (ascent). What it does not: saddles, merge
  order, the 64-cluster case (worse).
- Sample splitting with a held-out prominence estimate is calibrated but lowers
  accuracy at fixed bandwidth: it removes the upward selection bias that was
  compensating the downward smoothing bias.
- Do not present selective refinement as the contribution. The useful object is
  the uniform subsample tree, which is a combination of known ideas.

## State after Phase A (uniform subsample tree as software)

- The estimator is `src/atdc/subsample.py` (`SubsampleTree`): m uniform
  vertices, kNN log-density against all rows, merge tree on the vertex kNN
  graph, prominence threshold, nearest-vertex labels. Nothing in it is new.
- It is as accurate as the full-data tree from m = 4 000; it finds a cluster
  only when about 12 or more vertices fall into it in 2-D, 15–20 in 5-D and
  20–30 in 10-D (printed resolution: 3·k_graph/m); stability under resampling
  does not reveal a missed cluster ("stable" is not "complete"). Many clusters
  of a few hundred rows are missed with all points too (bandwidth, not
  subsample).
- Density trees (this one, ToMATo, HDBSCAN) stop working above an intrinsic
  dimension of about 10–20 and need 100–400 rows per cluster. Small tables and
  embeddings as given are outside the working regime; never present them as
  successes, and never select examples to hide this.
- The use case the plan put first — defending the number of clusters of a
  k-means analysis — is not supported: on 16 public tables the comparison was
  informative on 3 (2 confirmed, 1 contradicted), with or without PCA. The
  detectability check (`21_detectability.py`) prevents reading silence as
  refutation but cannot say "not supported" when k-means cut one mode. Do not
  describe the software as a validator of k-means results.
- Approximate neighbour search does not pay (index on n rows for m queries)
  and is not part of version 1. R is 2–3 times slower than Python from ten
  dimensions (neighbour search, not the tree).
- Accuracy equals ToMATo and is level with densityCut (each ahead on
  different data; never claim to beat either). AuToMATo (run on 16 of 18
  sets; ten dimensions need about three hours per fit) scores lower on our
  reference because its bootstrap band is conservative; the reference is the
  tree's own target, so say that it answers a stricter question, not that it
  is wrong. The candidate software
  contribution is the R + Python pair from one specification, the diagnostic
  workflow and the stated limits — not the estimator.
- None of the three diagnostics of the plan is new as an object
  (`22_existing_features.py`, report §6.1): GUDHI's `Tomato` gives the
  prominence path in two lines and the merge arrays, hdbscan and TDA plot
  trees, fpc gives resampling stability in R, AuToMATo a bootstrap rule for
  the threshold. Missing elsewhere: a prominence-pruned density tree in R,
  stability as a function of the threshold, the resolution statement, the
  same analysis in both languages. Never present the diagnostics as new.
- The name: "Adaptive" describes nothing that would be shipped (report §6.3).
  Decided: ATDC stands for "A Toolkit for Density Clustering".
- Defaults chosen in Phase A: K = min(100, max(10, n // 20)), m = min(n, 4000),
  k_graph = 10, `dim="auto"`, threshold = noise floor 3.5·sqrt(2·trigamma(K)).
  The stability rule never replaces the default partition; it lists thresholds
  with stability ≥ 0.8.
- Proposed architecture: shared specification and conformance data, native
  numerics in each language, no compiled code of our own (the R prototype
  `benchmarks/r/atdc_proto.R` reproduces Python exactly on shared vertices).
- Phase B (package implementation) starts only after the user has accepted the
  Phase A report and decided the repository layout, name, organisation,
  visibility and licence. Creating a GitHub repository is the user's decision.

## State after the high-dimension study (December 2026)

- Question of the director: which ingredient fails first in high dimension,
  and can existing techniques repair it. Scripts `benchmarks/25`–`34`, study
  code `src/atdc/highdim.py` (not package code), report
  `docs/highdim_report.md`, Japanese summary `docs/highdim_memo_ja.md`.
- Not at fault: the kNN density estimate (rank correlation with the true
  D-dimensional density 0.98; the exact density does no better), the
  subsample, the choice of graph or of K. Never propose another graph or
  density estimate as a remedy: mutual kNN, shared neighbours, local scaling,
  distance to measure, kernel, PAk and per-point dimensions were measured
  and do not help (per-point dimensions make values incomparable).
- At fault: first the threshold (the noise floor ignores peaks that come
  from sampling a D-dimensional density; one 20-D Gaussian is split in 9 of
  10 cases), then the neighbour graph (edges jump over valleys). Root: with
  irrelevant coordinates the D-dimensional density is the wrong object, and
  from about 20 dimensions no sample size resolves it (radius ~ n^(-1/D)).
- Three kinds of high dimension must be kept apart in every statement:
  (I) low-dimensional signal plus irrelevant coordinates — repaired by
  principal components above the noise bulk when the signal has the larger
  variance (0.98–0.99 up to D = 100; the tree, not only the partition);
  (II) structure on a curved sheet — exact without noise at any ambient
  dimension, repaired by PCA or a local PCA projection when there is
  moderate noise around the sheet; (III) structure in every coordinate —
  no repair that keeps the density.
- Harmful and never to be recommended as a default: standardising columns,
  whitening, keeping "enough" components (10 of them already lose the tree).
- The reference floor (largest prominence on samples of one Gaussian with
  the covariance of the data) removes false clusters and does not restore
  resolution; it can remove true shallow clusters. It is the gap-statistic /
  SigClust idea applied to prominences — not new.
- Least-Gaussian directions (FastICA) find structure that is quieter than
  Gaussian noise, fail on curved or noise-free data, and agree between R and
  Python only to a few degrees. UMAP gives usable partitions for the text
  embeddings and wrong ones for the cell data; a tree of a UMAP embedding
  describes the embedding (a fifth of the partition changes with the seed)
  and cannot be reproduced across the two languages. Neither belongs in a
  conformance-tested package.
- Real data: the cells are kind I (bulk from the 21st component; major cell
  classes after reduction, ARI 0.76 with five classes, 0.24 with the eleven
  annotated types); the text embeddings are kind III (154 of 384 eigenvalues
  above the bulk, intrinsic dimension 22). Never present embeddings as a
  success of the density tree.
- Proposed, pending the user's decision (`docs/phaseA_spec_draft.md`,
  section 17): reference floor, a statement about the dimension in
  `summary`, a PCA reduction helper. No further remedies are to be explored
  unless the user asks; there is no "v2" of this study.
- The directive that started this study reached the session with its
  sections 14, 15 and the first items of 16 cut off; the report covers items
  4–10 of section 16 and infers the first three.

## State of the software phase (from 9 December 2026)

- Decision of the director, passed on by the user: research on new
  algorithms and on high dimension is **closed**; the uniform subsample tree
  is built as two packages, `../ATDC-py` and `../ATDC-r` (both named `atdc`,
  "A Toolkit for Density Clustering", MIT, public on GitHub under
  dsc-chiba-u), and a SoftwareX manuscript is written. Both packages are
  first-class; neither is a reference implementation of the other.
- The common specification (version 1.0) lives in the package repositories
  as identical files; the drafts `docs/phaseA_spec_draft.md` and
  `docs/phaseA_api.md` here are superseded records. Read the `CLAUDE.md` of
  each package repository before touching it.
- Adopted from the high-dimension study: the reference threshold, the
  intrinsic-dimension note and warning, and a principal component step with
  exactly four modes — `none` (default), `parallel`, `mle`, `manual`. Not
  adopted: the Marchenko–Pastur rule of the study, a `stability` mode for
  the number of components (a possible separate study, not part of this
  work), any other graph, density estimate, distance or non-linear
  reduction.
- `pca="parallel"` is the permutation form of parallel analysis on the
  matrix that is decomposed; `pca="mle"` is Minka's evidence as in
  scikit-learn. Measured on development seeds
  (`benchmarks/35_pca_selection_dev.py`, tables `S_35_*`): the permutation
  form detects dependence between columns, selects nothing for a signal in
  uncorrelated columns and loses a second direction after a dominant one
  (right number in 56 % of the rotated cases); the evidence selects the right
  number whenever the noise is isotropic and not larger than the signal
  (100 %), and neither works when the structure has the smaller variance.
  Never call either "optimal for clustering".
- Phases of the plan: 1 specification, 2 core in both languages, 3 the three
  additions, 4 plots and documents, 5 benchmarks by structure and a small
  comparison of the PCA rules, 6 cross-language checks and release
  preparation, 7 manuscript. Progress and the report of each phase:
  `docs/softwarex_progress_ja.md` (Japanese, self-contained).
- Benchmarks of the packages are written here (scripts `36`–`39`, report
  script `40_report_S.py`, tables `S_*`) and use the **installed packages**,
  not `src/atdc`. The success criterion is recovery of the density structure
  of data with a known generating process, not agreement with k-means.
- Measured with the packages (`docs/softwarex_benchmark.md`): as accurate as
  ToMATo on all rows on structures made of density peaks (within 0.01;
  sixteen groups 0.93 against 0.96 — the one case in which the subsample
  costs accuracy); one cluster for unimodal data in two dimensions in every
  run; rings split in 3 runs of 10 at the default threshold while HDBSCAN is
  exact; modes within about 0.1 of the threshold are not decided; k-means
  with the true k is as good or better on compact Gaussian groups in any
  number of columns. Say all of this together; never quote the strengths
  without the weaknesses.
- Tie rule found in the benchmarks: when the component of a merged peak
  reaches two kept clusters at one vertex, the edge order of the
  specification (higher neighbour first) decides which receives it. The
  packages follow it; `src/atdc/mergetree.py` (research code) does not in
  its reduced edge list, so its partitions differ from the packages' in rare
  cases (1 of 3255 fits) with the same peaks and prominences. Do not "fix"
  the research code (old results depend on it); for partitions of package
  fits use the package's labels.
- Timing must be measured alone. `37_cost_main` (packages 0.9.0 and the
  existing methods) and `37_cost_v091` (the packages alone, 0.9.1) were
  measured on the idle machine; the tables take the packages from the later
  run. `37_cost_loaded` was measured under a load of about 100 from other
  sessions, was stopped and is not used. Do not mix timings of different
  package versions without naming the version (it is recorded in each row
  from `v091` on).
- The cost run found a term in the matrix search of both packages that grew
  with the square of the number of rows (the table was read once per block
  of queries); 0.9.1 reads it once, in blocks of rows, with unchanged
  results. Measured: from 100 000 to a million rows the time grows by a
  factor of 5 to 9; a
  million rows in 50 columns take 47 s (Python) and 95 s (R) on one core.
  ATDC is not faster than k-means; say so when times are quoted.
- Release state (10 December 2026): ATDC-py 0.9.1 is on PyPI (tag `v0.9.1`,
  GitHub Release, Zenodo 10.5281/zenodo.25032583; all versions
  10.5281/zenodo.25032582). ATDC-r 0.9.1 is prepared for CRAN: the user
  submits the tarball by hand; tag, GitHub Release and Zenodo DOI of ATDC-r
  follow after acceptance. This repository was released as `v0.9.1` on the
  same day (Zenodo 10.5281/zenodo.25033078; all versions
  10.5281/zenodo.25033077, the DOI cited in the manuscript); a further
  release marks the state at submission of the manuscript. The first release keeps the number 0.9.1
  (the code is the code that was measured); 1.0.0 after acceptance of the
  paper. Container images of both packages are published
  (`ghcr.io/dsc-chiba-u/atdc-py`, `atdc-r`; Docker Hub `koki/…`).
- Out of scope for the first release (do not start them): new density
  estimates or graphs, work on embeddings, selection of a representation by
  stability, automatic UMAP tuning, interactive interfaces, distributed
  computation, constrained clustering, unverified theoretical claims.

## Positioning (keep consistent in code comments and docs)

- Peaks, prominence, union-find merging are ToMATo; peak-vs-saddle significance
  is DPA; subsample density against the full data is DBSCAN++. None of these is
  claimed. `R = log p_peak − log p_saddle` is 0-dim persistence of a log-density.
- The selective refinement loop was the only candidate algorithmic
  contribution. It was compared against uniform refinement **at equal cost**
  (`global_matched`) twice and did not win; it is closed (no v3) and is not
  claimed as novelty anywhere.
- Computational accuracy (how well the full-data estimator at bandwidth K is
  approximated) and statistical accuracy (how good that estimator is) are
  different axes. ATDC only moves along the first.
- Ground truth is the merge tree of the true density, never the generating
  mixture components.

## Hard rules

- No fabricated or hand-edited results. Everything under `results/` is written
  by a script in `benchmarks/`. A method that was not run is recorded as not run
  with the reason (e.g. densityCut: R only).
- Competitors are used through their own packages (`gudhi`, `hdbscan`,
  `dadapy`, `automato`); do not re-implement them.
- Design choices are made on development seeds, reported comparisons on seeds
  not seen before: Phase 1 dev 100–104 / final 0–9; Phase 2 dev 200–214 / final
  300–309; Phase A dev 400–404 / final 500–519, cost 700–702, public tables
  800 and 810, detectability controls 811–815, small clusters by dimension
  820–829, real-data vertex draws 900; high-dimension study dev 1100–1104 /
  final 1200–1209, sample size 1300–1302, cost 1400–1402, R comparison 1500,
  real-data vertex draws 910–912; software phase: PCA rules dev 1600–1602 /
  final 1700–1709, benchmarks by structure dev 1800–1802 / final 1900–1909,
  cost 2000–2002. A new design needs new final seeds.
  The 16 public tables were looked at while the stability rule was changed:
  they are development data for that rule.
  The two real data sets were looked at while representations were compared
  in the high-dimension study: development data for any recommendation.
- Never seed a method with the plain integer that generated the data
  (`default_rng(seed)` twice gives correlated streams); use seed sequences.
- Wall time is the criterion for cost; run timing benchmarks alone.
- Existing result files are not overwritten; new evaluations get new names.
- Packages and manuscript are being written (decision of 9 December 2026).
  R and Python are equals: neither is a port of the other, and the R side
  must not require Python.
- Do not add features or select results for the sake of the submission.
- Progress reports to the user are in Japanese; code, comments and docs in
  English.

## Environment and execution

```sh
mamba env create -p ./.conda-env -f environment.yml      # main environment
./.conda-env/bin/python -m pytest tests -q               # correctness
./.conda-env/bin/python benchmarks/01_ablation.py        # see README for the rest
```

DADApy needs numpy < 2 and lives in `./.conda-env-dadapy` (see README). R
(prototype, densityCut) lives in `./.conda-env-r`; start `Rscript` with
`./.conda-env-r/bin` on `PATH`. Data preparation (scanpy, sentence-transformers)
lives in `./.conda-env-data`; `data/` is not in git. Recipes are in
`environment.yml`. All benchmarks run single-threaded; never run anything else
while a timing benchmark (`14`, `16`, `30`) runs. The machine is shared with other
sessions of the user: check `uptime` before a timing run and do not touch
jobs that are not ours. `16_cost.py` stores the load before each run and the
CPU seconds; rows measured under load (the `automato` tag) are upper bounds
and are reported as such.

## Layout

- `src/atdc/mergetree.py` — merge tree / 0-dim persistence on graphs (tested
  against brute force and GUDHI)
- `src/atdc/core.py` — v1: Stage A, Stage B, uniform controls
- `src/atdc/v2.py` — v2: uniform refinement, graph refinement, held-out test
- `src/atdc/subsample.py` — Phase A reference estimator; `diagnostics.py` —
  default rules, stability path, stable thresholds (prototype)
- `src/atdc/highdim.py` — high-dimension study: data with known signal
  coordinates, representations, graph and density variants, reference floor,
  local projection (study code); helpers in `benchmarks/hd_common.py`, which
  must be imported before numpy (it sets the thread limits)
- `src/atdc/truth.py`, `truth_gmm.py`, `datasets.py`, `metrics.py` — true trees
  (2-D grid; Gaussian mixtures in any dimension), exact densities, evaluation
- `src/atdc/baselines.py` — wrappers around existing implementations
- `benchmarks/NN_*.py` — numbered, each writes `results/raw/NN_*.csv`;
  `06_report.py` (Phase 1), `11_report_v2.py` (Phase 2), `18_report_A.py`
  (Phase A, files `A_*`), `33_report_H.py` (high-dimension study, files
  `H_*`) and `40_report_S.py` (software phase, files `S_*`) build
  `results/summary/` and `results/figures/`
- `benchmarks/r/` — R prototype and densityCut runner (called by `14`, `15`, `16`)
