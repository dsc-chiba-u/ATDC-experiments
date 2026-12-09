# Benchmarks of the packages (software phase, December 2026)

What the released interface of ATDC does on data with a known generating
process, next to existing methods; what the two automatic PCA modes select;
what the packages cost; and whether the R and the Python package agree. All
runs call the **installed packages** (`ATDC-py`, `ATDC-r`) in processes of
their own; competitors are called through their own packages. Scripts:
`benchmarks/36`–`41`; tables `results/summary/S_*` (built by
`40_report_S.py`); numbers of the manuscript: `paper/softwarex/numbers.md`.

The purpose is not to rank methods. A density tree, HDBSCAN and k-means
answer different questions; the tables say on which structures each answer
coincides with the density clusters of the data, and where the package
should not be used.

## 0. Summary

| Structure | ATDC at its defaults | Better or equal elsewhere |
|---|---|---|
| compact groups: equal, unequal density, unequal size | ARI 0.95–0.99; right number of clusters in every run | ToMATo on all rows the same; k-means with the true k the same on equal groups, 0.38 with very unequal sizes |
| small group (0.5–5 % of 20 000 rows) | found in every run | ToMATo the same; HDBSCAN with a minimum cluster size of 1 % misses 0.5 % by construction |
| sixteen groups | 0.93; one shallow group missed in 6 runs of 10 | ToMATo on all rows 0.96 (missed in 2 of 10): the one case in which the subsample costs accuracy |
| hierarchy of five groups | 0.97; true peaks in every run; merge order recall 0.98 | ToMATo the same; HDBSCAN 0.38 (best setting 0.55); k-means by silhouette 0.38 |
| two moons | 0.97 (right number in 9 of 10) | HDBSCAN 0.93–0.95; k-means 0.25 |
| two rings | 0.90 (right number in 7 of 10); 1.00 at a larger threshold | **HDBSCAN 1.00** |
| unimodal, curved unimodal, uniform noise (2-D) | one cluster in every run | ToMATo 97 %; HDBSCAN at the fixed setting and k-means by silhouette never |
| modes just below the reference level (true prominence 0.40–0.45) | reported as clusters in every run | no method agrees with the one-cluster reference except k-means told k = 1 |
| 2 structured directions among 10, 20, 50 columns | 0.79, 0.61, 0.38; every fit flagged | `pca="mle"` 0.98; **k-means with the true k 0.98**; HDBSCAN ≤ 0.16 |

In one sentence: ATDC is as accurate as ToMATo on all rows on structures
made of density peaks, reports one cluster when there is one, and exposes
the hierarchy; HDBSCAN is the better tool for curved bands, k-means (given
k) for compact Gaussian groups in many columns, and nothing density-based
works when the structure fills many dimensions.

Cost (section 4, one core): a million rows take about 1 s in two columns,
23 s (Python) and 44 s (R) in ten and 47 s and 95 s in fifty; from 100 000
to a million rows the time grows by a factor of 5 to 9. For 100 000 rows in fifty columns ToMATo on
all rows needs 22 minutes and HDBSCAN 7 minutes, ATDC 5 s (Python) and 12 s
(R). k-means is faster than ATDC in many columns. The cost run exposed a
term in the matrix search that grew with the square of the number of rows;
it was removed in version 0.9.1 of both packages without changing results.

## 1. Protocol

* **Data** (`36_structure.py`): 17 two-dimensional data sets for nine kinds of
  structure and six data sets with noise columns; 20 000 rows; ten
  repetitions on seeds 1900–1909 that were used for nothing else. Settings
  were fixed on three development seeds (1800–1802); the only change after
  the development run was to add the leaf selection to the HDBSCAN grid,
  which favours HDBSCAN.
* **Reference**: the basin partition of the *true* density, pruned at a
  prominence of 0.5 (`truth.py`). It is the target of ATDC and ToMATo by
  construction. For HDBSCAN and k-means the tables say how far their own
  definition of a cluster lands from the density clusters, not that they are
  wrong. Agreement with the generating groups is in
  `S_36_structure_ari_generating_groups.csv` as a secondary column.
* **Methods**
  * `atdc`: the Python package, all defaults (4 000 vertices, K = 100,
    threshold = noise floor 0.50). `atdc_ref`: `threshold="reference"`.
    `atdc best`: the best threshold in hindsight (an upper bound).
  * `tomato`: GUDHI ToMATo on all rows, logDTM density with 101 neighbours,
    11-neighbour graph, the same threshold; `best` over eleven thresholds.
  * `hdbscan`: package defaults (minimum cluster size 5); `rule`: minimum
    cluster size n/100, 10 samples; `best` of 24 settings in hindsight.
  * `dbscan`: 10 samples, eps = the 0.9 quantile of the tenth-neighbour
    distance (`rule`); `best` of five quantiles.
  * `kmeans`: with the true number of clusters (knowledge that the other
    methods do not have); with the number chosen by the mean silhouette
    (2–10; it cannot answer 1).
* **What is comparable**: the partition scores (ARI, NMI, number of
  clusters, share of noise) for every method; peaks, merge order and saddle
  depths only for the tree of ATDC. Times in this run were taken under
  parallel load and are for orientation; cost is section 4.
* Two independent implementations of the tree (the package and the research
  code of this repository) are applied to the package's vertex densities and
  graph in every fit; their partitions were identical in all 990 fits.

## 2. Results by structure

Mean adjusted Rand index with the true density clusters
(`S_36_structure_ari.csv`; standard deviations in `..._ari_sd.csv`).

| data set | atdc | atdc ref | atdc best | tomato | tomato best | hdbscan default | hdbscan rule | hdbscan best | dbscan rule | dbscan best | k-means true k | k-means silhouette |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gauss3 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.00 | 0.89 | 0.91 | 0.66 | 0.81 | 1.00 | 1.00 |
| gauss3_close | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.00 | 0.40 | 0.44 | 0.00 | 0.41 | 0.99 | 0.99 |
| moons | 0.97 | 0.97 | 0.99 | 0.87 | 1.00 | 0.10 | 0.93 | 0.95 | 0.90 | 0.91 | 0.25 | 0.26 |
| circles | 0.90 | 0.90 | 1.00 | 0.70 | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 | 0.00 | 0.19 |
| density2 | 0.98 | 0.98 | 0.98 | 0.99 | 0.99 | 0.06 | 0.90 | 0.91 | 0.88 | 0.88 | 0.86 | 0.86 |
| hetero | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.30 | 0.90 | 0.92 | 0.79 | 0.86 | 0.94 | 0.94 |
| sizes3 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.00 | 0.92 | 0.94 | 0.89 | 0.89 | 0.38 | 0.91 |
| rare05 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.07 | 0.88 | 0.90 | 0.62 | 0.81 | 0.86 | 0.99 |
| rare1 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.02 | 0.88 | 0.90 | 0.62 | 0.82 | 1.00 | 1.00 |
| rare2 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.04 | 0.88 | 0.90 | 0.54 | 0.80 | 1.00 | 1.00 |
| rare5 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.09 | 0.91 | 0.92 | 0.73 | 0.82 | 1.00 | 1.00 |
| many16 | 0.93 | 0.93 | 0.96 | 0.96 | 0.97 | 0.08 | 0.53 | 0.56 | 0.01 | 0.39 | 0.96 | 0.63 |
| gauss3_border | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| hier | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.37 | 0.38 | 0.55 | 0.36 | 0.42 | 0.96 | 0.38 |
| unimodal | 1.00 | 1.00 | 1.00 | 0.90 | 0.90 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| banana | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.90 | 0.00 | 0.00 | 1.00 | 0.00 |
| uniform | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.10 | 0.00 | 0.70 | 1.00 | 0.00 |

Reading the table.

* **Compact groups.** ATDC and ToMATo on all rows are within 0.01 of each
  other everywhere except `many16` (0.93 against 0.96), where ATDC misses one
  group in six runs of ten and ToMATo in two: sixteen groups share 4 000
  vertices, and the shallowest falls to the noise floor. Raising
  `n_vertices` is the remedy the documentation gives. The standard
  deviation over the repetitions is at most 0.02 on these data sets.
* **One cluster.** For one Gaussian, one curved band and uniform noise ATDC
  reports one cluster in all 30 runs. (The adjusted Rand index against a
  one-cluster reference is 1 for one cluster and 0 for anything else, which
  is why these rows are 0 or 1.) HDBSCAN at its default and at the rule
  setting reports several clusters or labels a large share of the rows noise
  (43–79 %); with a single cluster allowed and the best of the grid it is
  right for the Gaussian in every run, for the band in nine runs of ten and
  for uniform noise in one. The silhouette cannot answer 1.
* **Rings and moons.** HDBSCAN recovers the rings exactly at every setting.
  ATDC splits a ring in three runs of ten at the default threshold (0.90;
  standard deviation 0.16); the best threshold gives 1.00. On the moons ATDC
  is at 0.97, HDBSCAN at 0.93–0.95, ToMATo with its logDTM density at 0.87.
  The split of a band along its ridge is the known weakness of a
  peak-based method; it is in the documentation with this number.
* **Overlap and hierarchy.** HDBSCAN with a minimum cluster size of 1 % keeps
  the enclosing groups: 0.40 on three overlapping Gaussians, 0.38 on the
  hierarchy (two super-groups instead of five groups), 0.53 on sixteen
  groups; the best of the grid, with the leaf selection, reaches 0.44, 0.55
  and 0.56. k-means with the true k is at 0.96–0.99 on these three.
* **Unequal sizes.** k-means with the true k splits the large group (0.38
  with 85 % / 12 % / 3 %); with the silhouette it chooses two clusters and
  scores higher (0.91).
* **Modes just below the reference level.** The three modes of
  `gauss3_border` have true prominences of 0.40–0.45, so the reference
  partition at 0.5 is one cluster. ATDC and ToMATo report several clusters
  in every run: the estimated prominences scatter by more than the
  0.1 that separates these modes from the reference level, and upwards
  (a maximum is compared with a minimum). The package cannot decide such
  cases and its documentation does not say it can.

Number of clusters (`S_36_structure_count_right.csv`, `..._over_segmented`,
`..._under_segmented`, `..._n_clusters_median`). Over the 17 two-dimensional
data sets the reported number is the true one in 88 % of the runs for ATDC,
85 % for ToMATo, 57 % for HDBSCAN at the rule setting, 46 % for k-means by
silhouette. ATDC over-segments only the rings (3 of 10), the moons (1 of
10) and `gauss3_border`; it under-segments only `many16` (6 of 10).

Tree of ATDC (`S_36_structure_tree.csv`). On the compact data sets the
estimated peaks are exactly the true ones in 95 % of the runs (peak F1
1.00), the order of merges is recovered with a recall of 0.90–1.00 (0.98 on
the hierarchy, 0.79 with sixteen groups), and saddle depths are estimated
with a mean absolute error of 0.09–0.24 in log-density (0.43 on the
hierarchy, 0.90 on `hetero`, 4.8 on the rings).

Small groups (`S_36_structure_small_group_found.csv`). The group of 0.5 %
(100 rows of 20 000, about 20 vertices) is found by ATDC and by ToMATo in
every run; by HDBSCAN at the rule setting never (its minimum cluster size is
200 rows) and at its default always; by k-means never, also with the true k.
At 1 % HDBSCAN at the rule finds it in 3 runs of 10.

Repeatability (`S_36_structure_repeat.csv`). Two fits of ATDC with different
random vertices agree with an adjusted Rand index of 0.94–0.99 on the
two-dimensional data sets (0.90 on the rings, 0.72 on `gauss3_border`, 1.00
on unimodal data).

## 3. Noise columns and the PCA modes

### 3.1 Two structured directions among 10, 20, 50 columns (`36_structure.py`)

Noise columns with the standard deviation of the groups, all columns
rotated; `gauss3` (three groups) and `hier` (five groups in two levels);
mean adjusted Rand index (`S_36_structure_ari.csv`).

| columns | intrinsic dimension | atdc | atdc ref | `pca="parallel"` | `pca="mle"` | manual, 2 | tomato | hdbscan best | k-means true k |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 8.9 | 0.79 | 0.73 | 0.75 | 0.98 | 0.98 | 0.88 | 0.16 | 0.98 |
| 20 | 14.9 | 0.61 | 0.62 | 0.76 | 0.98 | 0.98 | 0.51 | 0.03 | 0.98 |
| 50 | 27.3 | 0.38 | 0.20 | 0.74 | 0.98 | 0.98 | 0.23 | 0.00 | 0.98 |

* Every default fit carries a dimension note (10 columns) or warning.
* The default fit over-segments the three groups from 20 columns (5–6
  clusters instead of 3) and under-segments the hierarchy at 10 columns
  (4 instead of 5): sampling peaks appear and shallow true peaks sink at the
  same time.
* The reference threshold restores the right number for the three groups in
  20 columns (8 runs of 10; 0.86 against 0.78) and removes true clusters of
  the hierarchy (0.50, 0.39, 0.26 against 0.63, 0.44, 0.32); at 50 columns
  it leaves too few clusters in 8 runs of 10 for the three groups as well.
  It does what the documentation says: it removes what one Gaussian also
  produces, and no more.
* `pca="mle"` selects two components in every run and the tree is back at
  its two-dimensional accuracy. `pca="parallel"` selects two components for
  the three groups (0.99) and one for the hierarchy (0.48–0.53), whose first
  direction dominates.
* k-means with the true k is at 0.96–1.00 in any number of columns: the
  groups are spherical and the noise is isotropic. A density tree offers no
  advantage in accuracy on such data; it offers the hierarchy and does not
  need k.

### 3.2 What the two automatic rules select (`38_pca_rules.py`)

54 conditions, ten repetitions on seeds 1700–1709, 20 000 rows; the modes
were defined on other seeds (`35_pca_selection_dev.py`). Table
`S_38_pca_rules.csv`; `parallel std` is `pca="parallel"` with
`standardize=True`, the classical form on the correlation matrix.

Share of runs in which the true number of components (2) is selected, and
the mean adjusted Rand index of the tree of the selected components:

| condition | parallel | parallel std | mle | ARI none | ARI parallel | ARI parallel std | ARI mle | ARI manual 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| noise sd 0.5 × cluster scale, rotated | 62 % | 100 % | 100 % | 0.73 | 0.81 | 0.94 | 0.98 | 0.98 |
| noise sd 1 ×, rotated | 56 % | 100 % | 100 % | 0.52 | 0.80 | 0.88 | 0.98 | 0.98 |
| noise sd 2 ×, rotated | 50 % | 60 % | 50 % | 0.13 | 0.75 | 0.70 | 0.58 | 0.71 |
| noise sd 4 ×, rotated | 5 % | 0 % | 0 % | 0.01 | 0.11 | 0.01 | 0.01 | 0.19 |
| noise sd ≤ 1 ×, structure in two uncorrelated columns | 0 % (no selection in half of the runs) | 5–8 % | 100 % | 0.52–0.73 | 0.53–0.55 | 0.07 | 0.98 | 0.98 |
| three strong noise factors | 0 % (selects 4–5) | 0 % | 0 % (selects 5) | 0.31 | 0.67 | 0.65 | 0.67 | 0.21 |
| curved sheet, noise 0.3 | 25 % (selects 3) | 0 % (4) | 0 % (6) | 0.70 | 0.97 | 0.97 | 0.96 | 0.75 |

* **Evidence (`"mle"`).** Right in every run when the noise is isotropic and
  not larger than the groups, whether the structure is rotated or not; right
  in half of the runs at twice the scale (the three groups: yes; the
  hierarchy: it keeps all but one component, with a warning); never at four
  times. On one Gaussian it returns one component (it cannot return none),
  and on 32 groups that fill five columns it also returns one, which
  destroys the structure (0.93 without reduction, 0.02 with it).
* **Parallel analysis (`"parallel"`).** On the covariance matrix it selects
  the two directions in 50–62 % of the runs: always for the three groups,
  mostly one direction for the hierarchy. With `standardize=True` it selects two in
  every run up to a noise scale of 1; the tree of the standardised
  components is somewhat less accurate than that of the unstandardised ones
  (0.88–0.94 against 0.98). For a structure in two uncorrelated columns it
  stops in half of the runs with "no dependence between columns" and keeps
  one component in the others. For one Gaussian it stops in 27 of 30 runs,
  and for the 32 groups in five columns in all ten: here the failure to
  select is the useful answer.
* **Neither.** When the structure has the smaller variance (noise scale 4),
  both keep noise directions and the tree of the reduced data has no
  clusters; with noise factors both keep the factors as well, which is still
  better than no reduction (0.67 against 0.31) and better than keeping "the
  true number" of two components, which are then the two strongest noise
  factors (0.21). On a curved sheet the number of linear components needed
  is larger than the dimension of the sheet: both rules keep more than two
  and do better (0.96–0.97) than two components (0.75).
* Time (20 000 rows, 50 columns, under load): parallel analysis 1.3 s with
  20 permutations, the evidence 0.02 s.

No rule is better in general. The evidence is the one to use when the noise
can be taken as isotropic and the columns share a unit; parallel analysis
when the columns are on different scales and are standardised, or as a check
that there is any common variation at all; both must be read with the
eigenvalue plot, and neither estimates the number of components that is best
for clustering.

## 4. Cost

`37_cost.py` (tables `S_37_*`). Every fit ran in a fresh process, one at a
time, on one thread of a Xeon Gold 6226R (2.9 GHz, 93 GB of memory) while
nothing else ran: the load average before a run was at most 2.0, CPU time
and wall time agree within 1 %, and the three repetitions (seeds 2000–2002)
differ by at most 9 %. The time is the wall time of the fit alone, median of
three; starting the interpreter and reading the data are not counted. Memory
is the peak resident memory of the process, the data included. Data: three
Gaussian groups in two columns; for more columns, noise columns of the same
scale are added and all columns rotated.

There are two runs. `main`: the packages at version 0.9.0 and the existing
methods. `v091`: the packages alone at version 0.9.1, after the change
described in 4.1. The tables below take the packages from `v091` and the
existing methods from `main`. A first run under load (`loaded`, load average
70–115 from other jobs, stopped by hand) is kept as a record and is not used.

Wall time in seconds (– : not run; the reasons are in `S_37_cost_not_run.csv`):

| rows | columns | ATDC Python | ATDC R | Python, reference threshold | Python, `pca="mle"` | Python, `pca="parallel"` | R, `pca="mle"` | ToMATo, all rows | HDBSCAN | k-means |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 2 | 0.08 | 0.13 | 0.72 | – | – | – | 0.31 | 1.00 | 0.84 |
| 10 000 | 10 | 0.60 | 1.65 | 5.10 | 0.08 | 0.11 | 0.13 | 1.19 | 1.95 | 0.84 |
| 10 000 | 50 | 0.72 | 2.80 | 6.23 | 0.08 | 0.27 | 0.17 | 5.59 | 5.63 | 0.87 |
| 100 000 | 2 | 0.16 | 0.24 | 1.11 | – | – | – | 1.52 | 3.76 | 0.97 |
| 100 000 | 10 | 4.45 | 6.47 | 35.0 | 0.17 | 0.51 | 0.33 | 39.6 | 62.6 | 1.01 |
| 100 000 | 50 | 5.21 | 12.5 | 41.6 | 0.25 | 2.49 | 0.84 | 1304 | 443 | 1.47 |
| 1 000 000 | 2 | 0.94 | 1.36 | 5.30 | – | – | – | – | – | 2.25 |
| 1 000 000 | 10 | 23.4 | 44.2 | – | 1.15 | 8.11 | 2.26 | – | – | 3.34 |
| 1 000 000 | 50 | 47.1 | 95.1 | – | 2.06 | 41.4 | 7.70 | – | – | 7.77 |

Peak memory in GB:

| rows | columns | ATDC Python | ATDC R | Python, reference threshold | Python, `pca="mle"` | Python, `pca="parallel"` | R, `pca="mle"` | ToMATo, all rows | HDBSCAN | k-means |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 2 | 0.16 | 0.12 | 0.16 | – | – | – | 0.10 | 0.16 | 0.15 |
| 10 000 | 10 | 0.34 | 0.34 | 0.35 | 0.16 | 0.16 | 0.12 | 0.10 | 0.16 | 0.15 |
| 10 000 | 50 | 0.34 | 0.44 | 0.36 | 0.16 | 0.16 | 0.13 | 0.10 | 0.16 | 0.16 |
| 100 000 | 2 | 0.16 | 0.12 | 0.17 | – | – | – | 0.37 | 0.19 | 0.16 |
| 100 000 | 10 | 0.35 | 0.12 | 0.37 | 0.17 | 0.17 | 0.13 | 0.38 | 0.22 | 0.17 |
| 100 000 | 50 | 0.37 | 0.62 | 0.42 | 0.26 | 0.26 | 0.30 | 0.40 | 0.30 | 0.26 |
| 1 000 000 | 2 | 0.19 | 0.24 | 0.24 | – | – | – | – | – | 0.26 |
| 1 000 000 | 10 | 0.41 | 0.61 | – | 0.37 | 0.37 | 0.50 | – | – | 0.38 |
| 1 000 000 | 50 | 1.26 | 2.66 | – | 1.26 | 1.26 | 2.46 | – | – | 1.27 |

* **Rows.** From 100 000 to a million rows the time grows by a factor of 5
  to 9, in both packages and for 2, 10 and 50 columns (from 10 000 to
  100 000 rows: 2 to 7). A million rows take about 1 s in two
  columns, 23 s (Python) and 44 s (R) in ten, and 47 s and 95 s in fifty.
  For a million rows in 50 columns — a table of 0.4 GB — the peak memory is
  1.3 GB in Python and 2.7 GB in R.
* **R against Python.** R needs 1.4 to 3.9 times the time of Python, about
  twice for the large tables.
* **Existing methods** were run through their packages with the neighbour
  search these choose, on one thread. For 100 000 rows in ten columns ToMATo
  on all rows took 40 s and HDBSCAN 63 s, against 4.5 s (Python) and 6.5 s
  (R); in fifty columns 1 304 s and 443 s, against 5.2 s and 12.5 s. In two
  columns the difference is small in absolute terms (1.5 s and 3.8 s against
  0.2 s). Neither was run above 100 000 rows. **k-means** (three clusters,
  ten starts) is the fastest method from 100 000 rows in ten or more columns
  (1.0–7.8 s); ATDC is not faster than k-means.
* **Options.** The reference threshold multiplies the time by 6 to 9 (ten
  more fits). A PCA mode that keeps two components makes the whole fit
  faster than the fit without reduction (`mle`: 2.1 s against 47 s for a
  million rows in 50 columns), because the searches then run in two
  dimensions. With `pca="parallel"` the 20 permutations dominate (41 s at
  that size).

Where the time goes (median seconds by stage, version 0.9.1):

| package | rows | columns | densities (s) | tree (s) | labels (s) | total (s) |
|---|---|---|---|---|---|---|
| ATDC Python | 10 000 | 2 | 0.05 | 0.02 | 0.01 | 0.08 |
| ATDC Python | 10 000 | 10 | 0.32 | 0.13 | 0.14 | 0.60 |
| ATDC Python | 10 000 | 50 | 0.41 | 0.14 | 0.16 | 0.72 |
| ATDC Python | 100 000 | 2 | 0.08 | 0.02 | 0.05 | 0.16 |
| ATDC Python | 100 000 | 10 | 2.94 | 0.13 | 1.38 | 4.45 |
| ATDC Python | 100 000 | 50 | 3.41 | 0.14 | 1.59 | 5.21 |
| ATDC Python | 1 000 000 | 2 | 0.38 | 0.02 | 0.48 | 0.94 |
| ATDC Python | 1 000 000 | 10 | 9.52 | 0.13 | 13.6 | 23.4 |
| ATDC Python | 1 000 000 | 50 | 30.4 | 0.14 | 15.8 | 47.1 |
| ATDC R | 10 000 | 2 | 0.08 | 0.03 | 0.00 | 0.13 |
| ATDC R | 10 000 | 10 | 1.23 | 0.24 | 0.17 | 1.65 |
| ATDC R | 10 000 | 50 | 1.45 | 0.72 | 0.63 | 2.80 |
| ATDC R | 100 000 | 2 | 0.14 | 0.03 | 0.04 | 0.23 |
| ATDC R | 100 000 | 10 | 3.59 | 0.24 | 2.59 | 6.47 |
| ATDC R | 100 000 | 50 | 5.39 | 0.69 | 6.10 | 12.5 |
| ATDC R | 1 000 000 | 2 | 0.74 | 0.03 | 0.43 | 1.36 |
| ATDC R | 1 000 000 | 10 | 16.4 | 0.25 | 26.9 | 44.2 |
| ATDC R | 1 000 000 | 50 | 33.4 | 0.65 | 57.4 | 95.1 |

The tree takes 0.02–0.14 s in Python and 0.03–0.7 s in R whatever the number
of rows. The rest is the neighbour search for the densities of the vertices
and the assignment of every row to its nearest vertex.

### 4.1 What the first run showed, and the change in version 0.9.1

In the run `main` the Python package needed 15 times the time for ten times
the rows in 50 columns (5.2 s for 100 000 rows, 79 s for a million). The
cause, confirmed by timing the search alone: the exact matrix search, which
is used where a k-d tree does not pay (many columns), took the queries in
blocks and compared each block with all rows. The work array is bounded, so
a block holds fewer queries the more rows there are, and the whole table was
read once per block: a term that grows with the square of the number of
rows. The R package had the same structure.

In version 0.9.1 the rows are taken in blocks instead, each read once, and
only the entries below a query's current k-th best distance are looked at
(Python: for more than 250 000 rows; smaller tables take the same path as
before, which is as fast there. R: for all sizes, where it also replaces a
loop over the queries).

| package | rows | columns | 0.9.0 (s) | 0.9.1 (s) | memory 0.9.0 (GB) | memory 0.9.1 (GB) |
|---|---|---|---|---|---|---|
| ATDC Python | 10 000 | 10 | 0.60 | 0.60 | 0.34 | 0.34 |
| ATDC Python | 10 000 | 50 | 0.72 | 0.72 | 0.34 | 0.34 |
| ATDC Python | 100 000 | 10 | 4.47 | 4.45 | 0.35 | 0.35 |
| ATDC Python | 100 000 | 50 | 5.15 | 5.21 | 0.37 | 0.37 |
| ATDC Python | 1 000 000 | 10 | 23.4 | 23.4 | 0.41 | 0.41 |
| ATDC Python | 1 000 000 | 50 | 78.8 | 47.1 | 1.26 | 1.26 |
| ATDC R | 10 000 | 10 | 1.96 | 1.65 | 0.27 | 0.34 |
| ATDC R | 10 000 | 50 | 3.31 | 2.80 | 0.35 | 0.44 |
| ATDC R | 100 000 | 10 | 6.47 | 6.47 | 0.12 | 0.12 |
| ATDC R | 100 000 | 50 | 20.0 | 12.5 | 0.43 | 0.62 |
| ATDC R | 1 000 000 | 10 | 44.3 | 44.2 | 0.61 | 0.61 |
| ATDC R | 1 000 000 | 50 | 199 | 95.1 | 2.59 | 2.66 |

Results are unchanged. Both searches are exact; the new one is tested
against the conformance data and against all pairwise distances in both
packages, and the comparison of section 5 was repeated with version 0.9.1
(run `v091`) with the same outcome. The benchmarks of sections 2, 3 and 6
use the Python package with at most 68 579 rows, for which the code path is
the one of version 0.9.0. The price in R is memory: up to 0.2 GB more at the
sizes measured.

## 5. Agreement of the two packages

`41_cross_language.py` (table `S_41_*`), 20 000 rows (3 000 for the two
example data sets), each package in a process of its own. The run was made
with version 0.9.0 (`main`) and repeated with version 0.9.1 (`v091`, the
tables); the counts and averages below are the same in both.

| comparison | setting | fits | identical labels | note |
|---|---|---:|---:|---|
| R is given the vertices drawn by Python | defaults | 27 | 27 | vertex densities equal to 2e-12 |
| | `pca="manual"` (2) | 13 | 13 | |
| | `pca="mle"` | 13 | 13 | the same number of components in every fit |
| | `pca="parallel"` | 13 | 13 | each language draws its own permutations; the same number of components in every fit |
| | `threshold="reference"` | 17 | 12 | each language draws its own reference samples: the floors differ (mean 0.86 and 0.88), and with them the partition when a prominence lies between |

When each language draws its own vertices, the adjusted Rand index between
the languages is the same as between two seeds of one language: defaults
0.78 (Python 0.76, R 0.77; the average includes the data sets with noise
columns, where partitions change with the vertices), `pca="mle"` and manual
0.98 (0.98, 0.98), `pca="parallel"` 0.96 (0.95, 0.98), reference threshold
0.73 (0.79, 0.79).

Exported files. For four analyses of the example data in which every row is
a vertex (defaults; `pca="mle"`; manual PCA with standardising and a manual
threshold; a number of clusters with another bandwidth), the tables written
by `report` — peaks, prominence path, labels, vertices, eigenvalues — are
identical byte for byte in the two languages, and the Methods paragraph is
identical up to the name of the language (`tools/cross_language.sh` in both
package repositories; run in their continuous integration against the other
repository).

Two implementations of the tree. The partition of every package fit was
compared with the partition that the research code of this repository
(`src/atdc/mergetree.py`) derives from the package's vertex densities and
graph: identical in all 990 fits of `36_structure.py` and in 2 264 of 2 265
fits of `38_pca_rules.py`. The one difference (adjusted Rand index 0.2859
against 0.2873) was traced to a configuration that ToMATo leaves open: all
edges from one vertex to higher neighbours have the same weight, and when
the component of a merged peak reaches two kept clusters at one vertex, the
order of these edges decides which cluster receives it. The specification
fixes the order (the higher neighbour first) and the packages follow it; the
research code picks, among edges of equal weight between the same two
basins, an arbitrary one before ordering. Peaks, prominences and the number
of clusters are the same either way. The specification now states the
consequence explicitly and the conformance data contain a hand-checked case
(`saddle_vertex_between_two_kept_clusters`).

## 6. Two real data sets

`39_real.py`, table `S_39_real.csv`; three seeds. Both sets were looked at
during the high-dimension study, so this is a record of what the released
interface does on them, not a new evaluation.

**68 579 blood cells, 50 principal components of the expression**

| fit | components | intrinsic dimension | notes | threshold | clusters | ARI, 5 major classes | ARI, 11 types | ARI between seeds |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| default | – | 16.6 | warning (dimension) | 0.50 | 11 | 0.38 | 0.09 | 0.48 |
| reference | – | 16.6 | warning | 0.91 | 8 | 0.32 | 0.08 | 0.71 |
| `pca="parallel"` | **selection fails** | | | | | | | |
| `pca="mle"` | 21 | 12.3 | warning | 0.50 | 11 | 0.54 | 0.19 | 0.54 |
| `pca="mle"`, reference | 21 | 12.3 | warning | 0.95 | 7 | 0.67 | 0.18 | 0.75 |
| manual, 5 | 5 | 4.8 | none | 0.50 | 7 | 0.76 | 0.24 | 0.93 |
| manual, 10 | 10 | 8.0 | note | 0.50 | 11 | 0.56 | 0.23 | 0.67 |
| manual, 20, reference | 20 | 12.0 | warning | 0.87 | 9 | 0.66 | 0.19 | 0.63 |

* The input columns are principal components, hence uncorrelated: parallel
  analysis finds no dependence between them and the fit stops with that
  message — the behaviour described in the specification, on real data.
* The evidence keeps 21 components (the Marchenko–Pastur count of the earlier
  study was 20); the intrinsic dimension is then still 12 and the fit warns.
* With five components nothing is flagged, two seeds agree (0.93), and the
  seven clusters are T cells (all annotated T subtypes in one cluster,
  together with a third of the B cells and most progenitor cells), NK cells,
  B cells, and two groups of monocytes; NK cells are the last to separate
  from the T cells. The annotated subtypes are not density clusters in
  these coordinates (0.24).
* The default fit takes 19 s under load, the fit on five components 3 s.

**18 221 newsgroup posts, sentence embeddings with 384 columns**

| fit | components | intrinsic dimension | notes | clusters | ARI, 20 groups | ARI between seeds |
|---|---:|---:|---|---:|---:|---:|
| default | – | 21.8 | warning | 10 | 0.15 | 0.55 |
| reference | – | 21.8 | warning | 10 | 0.15 | 0.55 |
| `pca="mle"` | **selection fails** | | | | | |
| `pca="parallel"` | 102 | 17.0 | warning | 15 | 0.20 | 0.33 |
| manual, 10 | 10 | 7.4 | note | 6 | 0.08 | 0.39 |
| manual, 50 | 50 | 13.6 | warning | 17 | 0.20 | 0.28 |

* The covariance matrix of the embeddings has rank 381 of 384; the evidence
  is refused with that reason instead of returning a number.
* Every fit is flagged, no representation gives partitions that agree
  between seeds, and none agrees with the newsgroups. The data are outside
  the working range of a density tree, as found before; the package says so
  at every step and the documentation does not present this case as a use.

## 7. What may be said, and what may not

* May be said: on structures made of density peaks the package is as
  accurate as ToMATo on all rows (within 0.01, sixteen groups excepted); it
  reports one cluster for unimodal data in low dimension; it finds groups
  down to 0.5 % of 20 000 rows; it recovers a five-group hierarchy with its
  merge order; the R and Python packages return identical results.
* Must be said with it: rings are split in 3 runs of 10 at the default
  threshold and HDBSCAN is better there; modes whose prominence is within
  about 0.1 of the threshold are not decided reliably; with noise columns
  the default fit degrades from ten columns on and is flagged; k-means with
  the true k is as good or better on compact Gaussian groups, in any number
  of columns.
* May not be said: that ATDC is more accurate than ToMATo or than HDBSCAN in
  general; that a selected number of principal components is optimal; that
  the reference threshold guarantees anything for unimodal data that are not
  Gaussian; that embeddings are a use case.
