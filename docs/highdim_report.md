# High-dimension study: what fails first, and what repairs it

Follow-up to the Phase A report (`phaseA_report.md`, section 2: the tree
degrades from about 20 dimensions, with all points as well). The question
set by the director: when the uniform subsample density cluster tree fails
in high dimension, which ingredient fails first — the distance, the density
estimate, the neighbour graph, the threshold, the subsample, or the sample
size itself — and can existing techniques or limited changes repair it?
No new algorithm was to be invented, and no result was expected in advance.

Scripts `benchmarks/25`–`34`, study code `src/atdc/highdim.py`, prior work in
`highdim_literature.md`. The Japanese summary is `highdim_memo_ja.md`.

## 0. Summary

| Question | Answer |
|---|---|
| What fails first in high dimension? | The **threshold** (from D ≈ 10): peaks that exist only because a D-dimensional density is sampled at n points exceed the noise floor — one 20-dimensional Gaussian is split in 9 cases of 10. Then the **neighbour graph** (from D ≈ 20): its edges jump over the valleys. Section 1. |
| What does not fail? | The **density estimate** (it ranks the vertices as the true D-dimensional density does, 0.98; the exact density does no better) and the **subsample** (all rows as vertices: 0.51 against 0.53 at D = 20). Section 1. |
| The root cause? | With irrelevant coordinates the D-dimensional density is the wrong object: at the data points it is dominated by the noise coordinates (rank correlation with the density of the signal 0.26 at D = 20), and its neighbourhoods shrink like n^(−1/D) — 16 to 64 times the rows change nothing from D = 20. Sections 1, 4. |
| Is the information still in the data? | Yes. On the signal coordinates the unchanged estimator gives 0.98 at every dimension up to 100. Sections 1, 2. |
| What repairs it? | **Principal components above the noise bulk**, when the structure has more variance than the noise: 0.98–0.99 up to D = 100, the tree and not only the partition. A **reference floor** for the threshold removes false clusters (+0.07 ARI at D = 10–20, no gain in resolution). For structure quieter than Gaussian noise, least-Gaussian directions (0.88–0.96); for a curved sheet with noise, PCA (0.87–0.97) or a local PCA projection (0.93–0.98). Sections 2, 3, 5. |
| How far from the oracle? | Kind I after PCA: 0.00–0.01. Curved sheet after PCA: 0.01–0.11, after the local projection 0.00–0.12. Signal quieter than the noise, least-Gaussian rule: 0.02–0.10. Structure of intrinsic dimension 20 or more: no oracle exists and nothing helps. Sections 2, 5, 6. |
| What does not repair it? | Another graph (mutual kNN, shared neighbours, local scaling), another density estimate (K, distance to measure, kernel, per-point dimension, PAk), more vertices, more rows; whitening and standardising make it worse (0.04 at D = 20). Sections 1–4. |
| Real data? | Cells (a visible noise bulk): reduction and the reference floor take the agreement with five major cell classes from 0.39 to 0.76; the eleven annotated types stay at 0.24. Text embeddings (no bulk, intrinsic dimension 22): nothing linear helps; UMAP gives reproducible partitions (0.38–0.41) that describe the embedding, not the data. Section 7. |
| Next to existing tools? | On the observed data every method that estimates a density fails alike (subsample tree 0.52, the same on all rows 0.52, ToMATo 0.45, HDBSCAN 0.04): it is not the subsample tree's failure. After the reduction the tree is the most accurate method compared (0.99; ToMATo 0.96; HDBSCAN 0.79 at its best setting). k-means with the true k (0.79) and Leiden (0.76) work on the observed data without reduction — they need no density. Section 8. |
| Cost? | The PCA pipeline is as fast as the fit on the observed data or faster (1.0 s against 1.3 s for 20 000 × 50; 72 s against 84 s for a million rows), because the estimator then runs in two dimensions. The reference floor adds ten fits (0.7–1.9 s after the reduction). The local projection costs 10–22 times the fit and scales with all rows; UMAP 39–108 s. For compact clusters with a known k, k-means is faster and as accurate as anything here. Section 9. |
| Is any of it new? | No. Section 10. |
| R and Python? | PCA, the reference floor (on shared samples) and the local projection agree to 10⁻¹² with identical labels; FastICA to a few degrees; UMAP cannot be made identical. Section 11. |
| Consequence | **GO**: the SoftwareX plan stands. Three additions to the specification are proposed (reference floor, a statement about the dimension, a PCA reduction helper), no new algorithm, and the scope is stated as "structure of intrinsic dimension up to about five to ten, directly or after reduction". Embeddings are not claimed. Section 12. |

The directive reached this session with its sections 14 and 15 and the first
three items of section 16 missing (the paste was cut). The report covers the
visible items 4–10 of section 16 and what the first three evidently were
(what fails first; what improved; the distance to the oracle).

## Protocol

**Estimator.** Unchanged from Phase A: m = 4 000 uniform vertices, kNN
log-density with K = 100 against all rows, undirected 10-NN graph of the
vertices, merge tree, prominence threshold = noise floor (0.50 at K = 100),
`dim = "auto"`, every row labelled by its nearest vertex. n = 20 000 unless
stated.

**Data with known signal coordinates** (`atdc.highdim`). The 2-D structures
of Phases 1–A carry the clusters: `gauss3` (three equal clusters),
`hier` (five clusters, shallow saddles, true log-prominences 0.9–1.1),
`hetero` (four clusters of unequal size and density) and `moons` (two curved
clusters). Around them:

| Kind | Construction | What is known |
|---|---|---|
| I: signal + irrelevant coordinates | D − 2 noise coordinates independent of the structure: isotropic at 0.5, 1, 2 or 4 times the cluster scale; with three strong correlated factors; rotated so that no observed column is a signal column | The density is a product, so the tree of the D-dimensional density **is** the tree of the 2-D density, with the same prominences. The signal coordinates are a rotation away. |
| II: structure on a curved sheet | The 2-D density on a flat sheet rolled up isometrically in D = 4, 20 or 100 dimensions (unit-speed curves through D/4 planes per coordinate; radius of curvature 2.8 cluster scales, and 1.4 for the "tight" variant), plus noise normal to the sheet at 0, 0.1, 0.3 or 1 cluster scale | Lengths along the sheet are preserved: the density with respect to the area of the sheet is the 2-D density. No linear map flattens the sheet. |
| III: structure in every coordinate | `cube`k: 2^k unit Gaussians on the corners of a k-cube (k independent bimodal coordinates); `blobs5_d`D of Phase A: five Gaussians of unequal scale in D dimensions | No smaller signal space exists. Truth by modal EM (`truth_gmm`). |

The reference partition is, as in Phase A, the basin partition of the true
density pruned at log-prominence 0.5 — the target of the tree, not of
k-means or Leiden.

**Oracle conditions are references, never methods.** "Signal coordinates"
means running the estimator on the two coordinates that carry the structure;
"exact density" means giving the vertices the true log-density of the
observed data; "best threshold" means the threshold with the highest ARI in
hindsight. They say what could be reached, and which ingredient stands in
the way.

**Measurements.** Besides ARI and the Phase A tree metrics:

* *Prominence split* (independent of any threshold): the smallest prominence
  among the peaks that represent a true cluster, and the largest prominence
  among all other peaks. A threshold can recover exactly the true clusters
  only if the first exceeds the second ("separable").
* *Saddle depth error*: estimated minus true depth of the saddle below the
  lower of two matched peaks (no additive constant involved).
* *Density agreement*: rank correlation of the vertex values with the true
  log-density of the observed data, and with the log-density of the signal
  coordinates.
* *Graph*: share of edges that join two true clusters, connected components,
  skewness of the in-degree (hubness), share of the neighbours in the signal
  coordinates that are neighbours in the observed space.
* *Distance concentration*: median distance to a random row divided by the
  distance to the K-th neighbour.

**Seeds.** Choices (which rules to evaluate, their constants) were made on
seeds 1100–1104. Tables use seeds 1200–1209, which were not looked at before
the designs were fixed; the sample-size runs use 1300–1302, the cost runs
1400–1402, the R comparison 1500. The two real data sets were looked at
while representations were compared: they are development data for anything
recommended from them.

**Machine.** Xeon Gold 6226R, 16 cores. Accuracy runs in parallel, one thread
per process; cost runs alone, one process per run.

## 1. What fails first (`26_hd_decompose.py`, `26b_hd_pak.py`)

One vertex draw per data set; the tree is rebuilt with one ingredient
replaced at a time. Kind I, noise at the cluster scale, mean of the four
structures, seeds 1200–1209. ARI with the true partition.

| D | estimator (noise floor) | + best threshold | + exact density | + values of the signal density | + graph in the signal coordinates |
|---|---|---|---|---|---|
| 2 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| 5 | 0.88 | 0.96 | 0.97 | 0.97 | 0.99 |
| 10 | 0.71 | 0.90 | 0.93 | 0.93 | 0.99 |
| 20 | 0.53 | 0.75 | 0.77 | 0.81 | 0.99 |
| 50 | 0.32 | 0.44 | 0.49 | 0.43 | 0.99 |
| 100 | 0.23 | 0.33 | 0.33 | 0.10 | 0.99 |

Columns 3–5 are at the best threshold in hindsight. The unchanged estimator
on the two signal coordinates gives 0.98 at every D
(`H_26_ladder.csv`; per structure in the figure).

![decomposition](../results/figures/H_26_decompose.png)

**The six candidate causes, in the order of the directive.**

1. *The distance.* Yes, and it is the root. Median distance to a random row
   over the distance to the 100th neighbour falls from 18 (D = 2) to 2.7
   (10), 1.9 (20), 1.4 (50), 1.3 (100). Of the ten nearest vertices in the
   signal coordinates, 12 % are among the ten nearest in the observed space at
   D = 5 and 3 % at D = 20. The share of graph edges that join two true
   clusters grows from 0.7 % to 5 % (D = 20) and 16 % (D = 100).
2. *The density estimate.* No. The kNN estimate ranks the vertices almost
   exactly as the true D-dimensional density does (rank correlation 0.97–0.99
   at every D), and giving the vertices the exact density changes the ARI by
   at most 0.05 in the table (0.09 for the shallow saddles at D = 10). What is wrong is the target: the true D-dimensional
   log-density at the data points is dominated by the noise coordinates —
   its rank correlation with the density of the signal coordinates is 0.56 at
   D = 5, 0.26 at D = 20 and 0.12 at D = 100.
3. *The graph.* Yes, as a consequence of 1; no variant repairs it. With ideal
   vertex values (the signal density itself) on the observed-space graph, the
   saddle between the three clusters keeps 1.87 of its true depth of 2.39 at
   D = 5, 1.16 at D = 10, 0.55 at D = 20 and 0.14 at D = 50: edges jump over
   the valleys.
4. *The threshold.* Yes, and it is the first thing to fail (D ≈ 10). Peaks
   that exist only because a D-dimensional density is sampled at n points
   reach a prominence of 0.5 at D = 10, 1.2 at D = 20, 2.1 at D = 50 and 3.7
   at D = 100 **with the exact density** (lower panels), against a noise floor
   of 0.5 that accounts for the variance of the estimate only. A threshold
   chosen in hindsight recovers 0.71 → 0.90 at D = 10 and 0.53 → 0.75 at
   D = 20, and little beyond.
5. *The subsample.* No. With all 20 000 rows as vertices the ARI at the noise
   floor is 0.51 at D = 20 (4 000 vertices: 0.53) and the number of clusters
   found rises from 7.4 to 11.1; at the best threshold all rows give 0.82
   against 0.75.
6. *The sample size.* Yes, in the sense of section 4: the spurious
   prominence of point 4 is a property of n points in D dimensions and
   crosses the true prominence between D = 20 and 50 for clear clusters
   (2.4) and between D = 10 and 20 for shallow ones (0.9).

So: first the threshold (from D ≈ 10), then the graph (from D ≈ 20), both
because the D-dimensional density is the wrong object to estimate when most
coordinates carry no structure. Neither the estimator of that density nor
the subsample is at fault.

**Vertex values and graph must come from the same space.** Estimated or exact
D-dimensional values on the graph of the signal coordinates give 217–262
clusters at D = 20: neighbours in the signal coordinates have unrelated noise
coordinates, and with them unrelated densities. Attaching the rows to their
vertices in the signal coordinates instead of the observed space changes
nothing (0.76 against 0.74 for three clusters at D = 20).

**Graph variants** (C1; estimated values; `H_26_graphs_type1.csv`).

| Graph on the observed space | D = 10 | D = 20 | D = 50 | D = 100 | note |
|---|---|---|---|---|---|
| 10-NN (the estimator) | 0.71 / 0.90 | 0.53 / 0.75 | 0.32 / 0.44 | 0.23 / 0.33 | |
| 20-NN | 0.74 / 0.92 | 0.62 / 0.79 | 0.34 / 0.44 | 0.23 / 0.31 | fewer spurious peaks |
| 40-NN | 0.73 / 0.91 | 0.64 / 0.77 | 0.31 / 0.41 | 0.24 / 0.29 | |
| mutual 10-NN | 0.62 / 0.85 | 0.38 / 0.67 | 0.20 / 0.37 | 0.14 / 0.28 | 382 components at D = 20 |
| mutual 40-NN | 0.74 / 0.91 | 0.64 / 0.78 | 0.30 / 0.42 | 0.23 / 0.30 | 35 components at D = 20 |
| shared neighbours (50 → 10) | 0.54 / 0.89 | 0.26 / 0.79 | 0.21 / 0.58 | 0.18 / 0.44 | |
| local scaling (30 → 10) | 0.65 / 0.88 | 0.33 / 0.70 | 0.19 / 0.40 | 0.12 / 0.29 | |
| 10-NN with midpoint check | 0.71 / 0.90 | 0.54 / 0.76 | 0.32 / 0.44 | 0.23 / 0.33 | binds on 9 % of the edges at D = 2, none from D = 10 |

ARI at the noise floor / at the best threshold. The mutual graph falls apart
(every component is a cluster at any threshold). Shared neighbours cut the
share of cross-cluster edges from 10 % to 5 % at D = 50 and are the only
variant ahead at the best threshold there (0.58 against 0.44), far from 0.99
and behind at the default threshold. The midpoint check of Phase A cannot
bind: the midpoint of two points on a shell lies inside the shell, where the
estimated density is higher than at both ends.

**Density variants** (C2; 10-NN graph; `H_26_densities_type1.csv`). kNN with
K = 20 … 400, distance to measure, mean log distance and a Gaussian kernel
all give 0.73–0.78 at the best threshold at D = 20 and 0.43–0.46 at D = 50.
At the noise floor small K looks better (0.62 at K = 20 against 0.44 at
K = 400, D = 20) only because its floor is higher (1.12 against 0.25). A
dimension estimated per point makes values that cannot be compared: 48
clusters instead of 3.5 in two dimensions; averaged over the graph
neighbours it is level with the reference and never ahead by more than 0.06.
The densities of an existing package built for this purpose — DADApy's PAk
(point-adaptive neighbourhood size, intrinsic dimension by TWO-NN) and its
k*NN variant, on the same graph and vertices (`26b_hd_pak.py`; three clusters
and the hierarchy, five seeds) — give 0.78 / 0.68 / 0.39 and 0.84 / 0.70 / 0.43
at the best threshold at D = 10 / 20 / 50, against 0.83 / 0.70 / 0.40 for the
kNN estimate and 0.87 / 0.73 / 0.46 for the exact density. They choose small
neighbourhoods in high dimension (median 14, 8 and 6 neighbours) and follow
the true density less closely (rank correlation 0.85–0.92 for PAk against
0.99).

**The other two kinds.**

* *Curved sheet (II).* Without noise the estimator is exact at ambient
  dimension 4, 20 and 100 (0.97–0.99): the ambient dimension is irrelevant,
  the intrinsic one counts (`dim = "auto"` returns 2.0). Noise normal to the
  sheet at 0.3 cluster scales brings it to 0.75–0.78 at D = 20 and 0.59–0.65
  at D = 100, where the best threshold still reaches 0.87–0.97 and 0.72–0.96;
  at 1.0 cluster scales it behaves like kind I (0.36–0.58 and 0.08).
* *Structure in every coordinate (III).* Five clusters of unequal scale:
  0.99, 0.97, 0.74, 0.32 at D = 5, 10, 20, 50, and the exact density does no
  better (0.99, 0.98, 0.87, 0.37 at the best threshold). The 128 clusters of
  the 7-cube (156 rows each) are a different failure: 0.25 with the estimate,
  0.81 with the exact density — the bandwidth (K = 100 of 156 rows) and the
  31 vertices per cluster, the resolution limits of Phase A section 1.1, not
  the dimension.

## 2. Is the information there? Signal coordinates against reductions (`25_hd_subspace.py`)

Every representation is followed by the unchanged estimator; two vertex
draws shared by all representations; seeds 1200–1209, no failed run.

**Kind I, noise at the cluster scale** (mean of the four structures; ARI at
the noise floor):

| Representation | D = 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| observed data | 0.89 | 0.71 | 0.55 | 0.33 | 0.23 |
| **signal coordinates (reference)** | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 |
| PCA, components above the bulk (2 here) | 0.98 | 0.99 | 0.99 | 0.99 | 0.98 |
| PCA rule (reduce only if the intrinsic dimension of the raw fit exceeds 5) | 0.89 | 0.99 | 0.99 | 0.99 | 0.98 |
| PCA, 5 / 10 / 20 components | | 0.90 | 0.89 / 0.70 | 0.89 / 0.71 / 0.55 | 0.90 / 0.70 / 0.54 |
| the 2 components, whitened | 0.97 | 0.98 | 0.97 | 0.97 | 0.97 |
| 10 components, whitened | | | 0.41 | 0.47 | 0.41 |
| all components whitened | 0.85 | 0.44 | 0.06 | 0.00 | 0.00 |
| every column standardised | 0.81 | 0.28 | 0.04 | 0.00 | 0.00 |
| random projection to 2 / 10 dimensions | 0.31 | 0.07 | 0.00 / 0.45 | 0.00 / 0.11 | 0.00 / 0.04 |
| least-Gaussian directions: 2 given / number by rule / 5 given | 0.98 / 0.97 / 0.82 | 0.96 / 0.96 / 0.80 | 0.97 / 0.96 / 0.80 | 0.96 / 0.95 / 0.79 | 0.96 / 0.93 / 0.80 |
| UMAP to 2 / 5 dimensions | | | 0.79 / 0.72 | 0.79 / 0.72 | |

![representations](../results/figures/H_25_representations.png)

* **The information is there, and a linear projection reaches it.** With the
  components that stand above the noise bulk the result is that of the
  signal coordinates at every dimension, the partition is reproducible
  (0.99 between vertex draws; observed data: 0.55 at D = 20) and the tree is
  the right one: for the hierarchy the five clusters are exactly found in
  every run up to D = 100, the merge order is right in 98–100 % of the
  triples, the peaks sit as close to the true modes as in two dimensions
  (0.27 against 0.26 cluster scales) and the saddle depths have the same bias
  (−0.34 against −0.33). Observed data at D = 20: exact in 5 %, merge order
  50 %, peaks 0.68 away, depths −1.18 (`H_25_by_dataset.csv`).
* This is not only a convenient representation. For this kind of data the
  projection onto the signal coordinates **is** the density whose tree is
  wanted: the D-dimensional density is that density times a factor that
  does not depend on the cluster.
* **Keeping too many components brings the problem back** in proportion:
  0.90 with 5, 0.70 with 10, 0.55 with 20. The number matters more than the
  method.
* **Whitening and standardising destroy the structure.** Both shrink the
  directions that carry the clusters (their variance is the largest
  *because* of the clusters) to the level of the noise. Standardising every
  column — routine preparation — takes three well separated clusters in 20
  dimensions from 0.78 to 0.08. Whitening the two retained components is
  harmless; whitening ten is not.
* A random projection keeps nothing. UMAP on the observed data finds clear
  clusters (three clusters: 0.98 and 0.97 at D = 20 and 50 in two
  dimensions) and breaks thin ones (two moons: 6–8 clusters, 0.31–0.37; the
  best threshold in hindsight would give 0.98–0.99); its peaks are displaced
  (0.96–1.20 cluster scales) and its saddles 0.9–1.3 log units too deep.

**When the leading components are not the signal.** ARI at D = 10 / 20 / 50
(three clusters and the hierarchy):

| Noise | observed | PCA rule (components kept) | least-Gaussian, number by rule | 2 least-Gaussian given |
|---|---|---|---|---|
| isotropic, 0.5 × cluster scale | 0.90 / 0.78 / 0.64 | 0.98 / 0.98 / 0.98 (2) | 0.96 / 0.94 / 0.92 | 0.96 / 0.96 / 0.94 |
| isotropic, 2 × (noise variance ≈ signal variance) | 0.58 / 0.28 / 0.07 | 0.77 / 0.74 / 0.76 (1–2) | 0.96 / 0.96 / 0.89 | 0.96 / 0.96 / 0.94 |
| isotropic, 4 × (noise louder than the signal) | 0.13 / 0.01 / 0.00 | 0.24 / 0.24 / 0.21 (0–1) | 0.96 / 0.95 / 0.88 | 0.96 / 0.95 / 0.94 |
| 1 × plus three strong correlated factors | 0.60 / 0.39 / 0.23 | 0.67 / 0.67 / 0.67 (5) | 0.96 / 0.94 / 0.90 | 0.96 / 0.96 / 0.94 |
| 1 ×, rotated (D = 20) | 0.60 | 0.98 | – | 0.95 |

* A variance criterion finds the signal only when the signal has the larger
  variance. When the noise is as loud or louder, the leading components are
  noise (Chang 1983) and PCA fails; with three strong noise factors it keeps
  them together with the signal (five components, 0.67), and whitening those
  five does not help (0.68–0.70).
* The structure is still findable by a different criterion: Gaussian noise
  is Gaussian in every direction, clusters are not. The two least-Gaussian
  FastICA directions give 0.94–0.96 in all four rows. Choosing their number
  by a fixed number of standard errors let noise directions in from D = 20
  on the development seeds; comparing with the same search on Gaussian
  reference samples (the rule reported) keeps 2.0–2.5 directions on average
  and loses 0.02–0.06 at D = 50.
* This remedy is specific to Gaussian noise around non-Gaussian structure.
  On the sheet without noise it returns 0.06–0.31 with two directions, and
  on the real data nothing (section 7). It is slow (three reference fits)
  and not identical between R and Python (section 11).
* Rotating the data changes nothing for the observed data, PCA and the
  least-Gaussian directions (0.60, 0.98, 0.95 rotated; 0.60, 0.98, 0.96
  not), as it must. It changes standardising: 0.57 rotated against 0.05 —
  the damage is done when a column *is* a signal coordinate.

**Curved sheet (kind II)**, ARI at D = 20 / 100:

| Sheet, noise | observed | PCA rule (components) | 5 components | UMAP, 2-d | local PCA, 2 passes (section 5) |
|---|---|---|---|---|---|
| gentle, none | 0.98 / 0.98 | 0.98 / 0.98 (unchanged) | 0.98 / 0.98 | 0.31 / 0.32 | – |
| gentle, 0.3 | 0.76 / 0.64 | 0.96 / 0.97 (6, 5) | 0.97 / 0.97 | 0.85 / 0.95 | 0.98 / 0.97 |
| gentle, 1.0 | 0.46 / 0.09 | 0.87 / 0.90 (3) | 0.82 / 0.73 | 0.90 / 0.74 | 0.86 / – |
| tight, 0.1 | 0.67 / 0.51 | 0.89 / 0.90 (9) | 0.96 / 0.95 | 0.55 / 0.55 | 0.98 / – |
| tight, 0.3 | 0.73 / 0.48 | 0.93 / 0.92 (8, 7) | 0.92 / 0.85 | 0.88 / 0.92 | 0.96 / 0.93 |

* Without noise nothing needs repair and the rule leaves the data alone
  (intrinsic dimension 2.0). UMAP then *breaks* the data: 25 clusters
  instead of 3 or 5 (the "false tears" its documentation warns of).
* With noise around the sheet a linear reduction is again most of the
  remedy, although no linear map flattens the sheet: the leading 5–9
  components hold the sheet, the rest only noise. The local projection is
  0.01–0.09 better on the tight sheet, at a cost given in section 9.
* A noise of one tenth of the cluster scale around the tight sheet is
  enough to break the estimator on the observed data (0.67 at D = 20, 0.51
  at D = 100; best threshold 0.96): the intrinsic dimension estimate jumps
  from 2 to 9 and 25, and with it the unit of the prominences.
* In four ambient dimensions the count above the bulk alone (2 components)
  would cut the sheet (0.74–0.77); the condition on the intrinsic dimension
  prevents that (0.93–0.98).

**Structure in every coordinate (kind III).**

| Data | observed | PCA rule | count above the bulk alone | saddle depth after PCA, estimate − truth |
|---|---|---|---|---|
| five unequal Gaussians, D = 10 / 20 / 50 | 0.97 / 0.74 / 0.30 | 0.99 / 0.99 / 0.80 (4 components) | the same | −0.6 / 0.0 / +1.5 |
| cube, 8 / 32 / 128 clusters in 3 / 5 / 7 dimensions | 0.98 / 0.93 / 0.27 | unchanged | 0.21 / 0.04 / 0.01 | – |

* The five Gaussians differ in scale in every coordinate, yet their means
  span four dimensions, and in those the partition is recovered (0.99 at
  D = 20). The **tree is not the same object**: the saddle depths in the
  projection stay near 2.4–2.8 while those of the D-dimensional density
  change with D (weakest true prominence in the projection: 2.4–2.8 at every
  D). The projection gives the right clusters and a different density.
* The cube has no bulk; the count returns zero and the rule leaves the
  data. Forcing a reduction there is fatal.

**The PCA rule in one line.** Fit the observed data; if the intrinsic
dimension estimate exceeds 5 and at least one eigenvalue stands above the
Marchenko–Pastur edge of the bulk, keep those components and fit again. Its
threshold of 5 is Phase A's ("right up to d ≈ 5"), not tuned here; its two
failure modes are the rows "noise louder than the signal" and the real text
embeddings (154 components above the edge: there is no bulk to cut).

## 3. Bandwidth and threshold (`27_hd_threshold.py`)

**The bandwidth does not matter; the threshold does.** Kind I, noise at the
cluster scale, mean of the four structures: ARI at the noise floor of each K /
at the best threshold in hindsight, and (third line) the ratio of the weakest
true to the strongest spurious prominence.

| K | noise floor | D = 5 | D = 10 | D = 20 | D = 50 |
|---|---|---|---|---|---|
| 20 | 1.12 | 0.90 / 0.97 | 0.79 / 0.91 | 0.63 / 0.77 | 0.34 / 0.45 |
| 50 | 0.70 | 0.94 / 0.97 | 0.74 / 0.91 | 0.59 / 0.76 | 0.35 / 0.44 |
| 100 | 0.50 | 0.88 / 0.96 | 0.71 / 0.90 | 0.53 / 0.75 | 0.32 / 0.44 |
| 200 | 0.35 | 0.84 / 0.96 | 0.66 / 0.89 | 0.48 / 0.75 | 0.30 / 0.44 |
| 400 | 0.25 | 0.82 / 0.96 | 0.64 / 0.89 | 0.45 / 0.72 | 0.28 / 0.42 |
| ratio true / spurious, K = 20 … 400 | | 3.3–6.2 | 2.3–2.6 | 1.1–1.4 | 0.6–0.7 |

At the best threshold all K agree to within 0.03. Small K looks better at its
own noise floor only because that floor is higher. A larger K suppresses
spurious peaks (0.73 → 0.42 at D = 10) and shrinks the true ones by about the
same factor (1.68 → 1.06): the ratio, which decides whether any threshold can
work, does not move. It falls below 1 between D = 20 and D = 50.

**The noise floor is not calibrated above about ten dimensions.** One
Gaussian, n = 20 000, K = 100, ten seeds:

| D | clusters at the noise floor (more than one in … of 10) | at the reference floor | finest stable threshold |
|---|---|---|---|
| 2, 5, 10 | 1.0 (0) | 1.0 (0) | 1.0 (0) |
| 20 | 2.5 (9) | 1.1 (1) | 1.0 (0) |
| 50 | 3.7 (9) | 1.2 (2) | 1.0 (0) |

The default threshold of Phase A splits a single 20-dimensional Gaussian in
nine cases of ten. With K = 200 or 400 it does so in every case, with K = 400
already in half of the cases at D = 10 (`H_27_one_gaussian.csv`).

**Reference floor** (a rule written for this study on the development seeds;
`atdc.highdim.reference_prominence`): the largest prominence that the same
estimator finds on ten samples of one Gaussian with the mean and covariance
of the data (same n, K, m and unit); the threshold is the larger of this and
the noise floor. It is the reference-distribution idea of the gap statistic
with the Gaussian null of SigClust, applied to prominences; it costs ten
more fits.

| D | noise floor | reference floor | finest stable threshold (Phase A rule) | best in hindsight | count exactly right: noise floor → reference |
|---|---|---|---|---|---|
| 2 | 0.98 | 0.98 | 0.99 | 0.99 | 98 % → 98 % |
| 5 | 0.88 | 0.88 | 0.91 | 0.96 | 78 % → 78 % |
| 10 | 0.71 | 0.78 | 0.81 | 0.90 | 48 % → 55 % |
| 20 | 0.53 | 0.60 | 0.38 | 0.75 | 3 % → 38 % |
| 50 | 0.32 | 0.23 | 0.04 | 0.44 | 0 % → 10 % |

![thresholds](../results/figures/H_27_threshold.png)

* The reference follows the spurious peaks (right panel) and is never below
  them on average: 0.31 / 0.22 / 0.47 / 0.94 / 1.42 at D = 2 … 50 against a
  strongest spurious peak of 0.26 / 0.13 / 0.30 / 0.64 / 0.98 in one Gaussian.
  Below D = 10 it stays under the noise floor and changes nothing.
* What it buys is the removal of false clusters, not resolution: at D = 20
  the number of clusters is right in 38 % of the runs instead of 3 %, the
  mean ARI rises by 0.07. Thin or noisy shapes gain most (two moons at
  D = 10: 0.33 → 0.73; the sheet with noise 0.3 at D = 20, three clusters:
  0.75 → 0.97).
* It can remove true clusters whose prominence has sunk to the level of the
  reference: the shallow hierarchy at D = 10 goes from 4.2 to 3.0 clusters
  and from 0.65 to 0.52. That answer is the correct statement about what
  n = 20 000 can show in ten dimensions, and a worse ARI.
* At D = 50 it reports one or two clusters where the noise floor reports six
  to eleven wrong ones. No threshold recovers the partition there (best in
  hindsight 0.44).
* The stability rule of the specification draft is right up to D = 10
  (0.81) and silent from D = 20 ("no stable partition" in most runs: 0.38,
  0.04). It never reports a cluster in one Gaussian.

**Is a stable threshold a correct one?** All thresholds of the stability
grid with at least two clusters (K = 100, all data sets of this section):

| stability | thresholds | mean ARI | 10 % quantile | right number of clusters |
|---|---|---|---|---|
| ≤ 0.5 | 2 877 | 0.32 | 0.00 | 7 % |
| 0.5–0.7 | 1 279 | 0.56 | 0.28 | 16 % |
| 0.7–0.8 | 629 | 0.65 | 0.36 | 26 % |
| 0.8–0.9 | 618 | 0.84 | 0.52 | 61 % |
| 0.9–0.95 | 384 | 0.90 | 0.74 | 82 % |
| > 0.95 | 2 361 | 0.82 | 0.38 | 72 % |

Instability is a reliable sign of a wrong partition; stability is necessary
and not sufficient — the most stable thresholds include the coarse ones that
merge true clusters (Phase A: "stable is not complete"). From D = 20 a
stability above 0.95 goes with the right number of clusters in 65 % of the
cases.

**Answers to the five questions of the directive.** (1) At D = 10–20 peaks
and saddles are still there and the threshold is what is wrong; from D = 50
they are not. (2) A different K does not suppress spurious peaks relative to
true ones. (3) A larger K lowers small true peaks and spurious ones alike.
(4) Threshold tuning helps up to about D = 20 for clear clusters and D = 10
for shallow ones. (5) Stable thresholds are more often correct, but the rule
"finest stable threshold" is conservative and silent from D = 20.

## 4. More rows (`29_hd_sample_size.py`)

Kind I (three clusters and the shallow hierarchy, noise at the cluster
scale), n = 5 000 … 320 000, three seeds. The graph of the estimator lives on
the vertices, so m is varied as well. ARI at the noise floor / at the best
threshold; last column: median distance to the 100th neighbour.

| D | vertices | n = 5 000 | 20 000 | 80 000 | 320 000 | kNN radius, n = 5 000 → 320 000 |
|---|---|---|---|---|---|---|
| 10 | 4 000 | 0.68 / 0.78 | 0.75 / 0.83 | 0.81 / 0.83 | 0.87 / 0.88 | 3.02 → 1.86 |
| 10 | 16 000 | | 0.88 / 0.88 | 0.90 / 0.90 | 0.91 / 0.91 | |
| 10 | 64 000 | | | 0.94 / 0.94 | 0.93 / 0.93 | |
| 20 | 4 000 | 0.60 / 0.69 | 0.56 / 0.66 | 0.61 / 0.70 | 0.63 / 0.70 | 4.90 → 3.66 |
| 20 | 16 000 | | 0.61 / 0.70 | 0.57 / 0.72 | 0.57 / 0.73 | |
| 20 | 64 000 | | | 0.56 / 0.75 | 0.54 / 0.74 | |
| 50 | 4 000 | 0.36 / 0.45 | 0.40 / 0.46 | 0.32 / 0.41 | 0.36 / 0.44 | 8.57 → 7.31 |
| 50 | 64 000 | | | 0.26 / 0.48 | 0.24 / 0.46 | |

![sample size](../results/figures/H_29_sample_size.png)

* In ten dimensions more data help, slowly: 64 times the rows and 16 times
  the vertices bring 0.68 to 0.93–0.94 (the hierarchy alone: 0.58 → 0.88 at
  the best threshold).
* In 20 and 50 dimensions 320 000 rows change nothing, with the estimate
  (table) or with the exact density (`H_29_mean.csv`: 0.72–0.82 and
  0.44–0.55 at the best threshold for every n). More vertices only add
  spurious clusters at the default threshold (18 at D = 20 and 38 at D = 50
  with 64 000 vertices).
* The reason is in the last column. The neighbourhood radius shrinks like
  n^(−1/D): by a factor 0.62 in ten dimensions, 0.75 in twenty and 0.85 in
  fifty for 64 times the data. Halving it takes 2^D times the rows — a
  thousand-fold in ten dimensions, a million-fold in twenty. This is the
  sample complexity of cluster tree estimation (Chaudhuri et al. 2014: the
  number of rows grows like (2/σ)^d for clusters separated by σ; lower bound
  of the same order), measured.

Cause 6 of the directive is therefore real and decisive from about twenty
dimensions: at any sample size that can be collected, the D-dimensional
density of such data cannot be resolved, whatever the estimator.

## 5. Local geometry before the tree (`31_hd_local.py`)

Run because sections 1–2 leave one case open: structure on a curved sheet
with noise around it, which no linear map can flatten. Two existing ideas,
each followed by the unchanged estimator (seeds 1200–1209):

* **local PCA projection** — every row is projected onto the q-dimensional
  affine space spanned by the leading principal directions of its 100
  nearest neighbours (a plain relative of manifold denoising);
* **kNN mean** — every row is replaced by the mean of its 15 nearest
  neighbours (one step of a blurring mean shift).

ARI at the noise floor (`H_31_by_dataset.csv`):

| Data | D | observed | local PCA, q = 2: 1 / 2 / 3 passes | q = 5, 2 passes | kNN mean, 1 / 2 passes | signal coordinates |
|---|---|---|---|---|---|---|
| sheet, noise 0.3 | 20 | 0.76 | 0.55 / **0.98** / 0.98 | 0.94 | 0.60 / 0.64 | 0.98 |
| sheet, noise 0.3 | 100 | 0.62 | 0.45 / **0.97** / 0.98 | 0.91 | 0.54 / 0.60 | 0.98 |
| sheet, noise 1.0 | 20 | 0.47 | 0.66 / **0.86** / 0.69 | 0.86 | 0.65 / 0.78 | 0.98 |
| tight sheet, noise 0.1 | 20 | 0.66 | 0.98 / **0.98** / 0.98 | 0.97 | 0.87 / 0.88 | 0.98 |
| tight sheet, noise 0.3 | 20 | 0.73 | 0.54 / **0.96** / 0.97 | 0.92 | 0.60 / 0.62 | 0.98 |
| tight sheet, noise 0.3 | 100 | 0.45 | 0.48 / **0.93** / 0.94 | 0.86 | 0.50 / 0.60 | 0.98 |
| kind I, 3 clusters | 20 / 50 | 0.74 / 0.33 | 2 passes: 0.89 / 0.66 | 0.97 / 0.86 | 2 passes: 0.77 / 0.77 | 0.99 |
| kind I, shallow hierarchy | 20 / 50 | 0.42 / 0.32 | 2 passes: 0.88 / 0.79 | 0.89 / 0.78 | 2 passes: 0.83 / 0.79 | 0.97 |
| kind I, two moons | 20 / 50 | 0.24 / 0.25 | 2 passes: 0.27 / 0.18 | 0.26 / 0.14 | 2 passes: 0.20 / 0.20 | 0.97 |
| five unequal Gaussians | 20 | 0.74 | 2 passes: 0.97 | 0.99 | 0.84 / 0.88 | – |
| 5-cube, 32 clusters | 5 | 0.93 | 2 passes: 0.95 | 0.93 | 0.96 / 0.97 | – |

* Two passes of the local projection bring the sheet with moderate noise to
  the accuracy of the signal coordinates, in 20 and in 100 ambient
  dimensions, also when the sheet is rolled twice as tightly: the number of
  clusters is exactly right in 96 % of the sheet runs (observed data: 2 %).
* It is not a general repair. One pass is not enough at the default
  threshold; a third pass makes the noisier sheet worse (0.86 → 0.69); thin
  curved clusters with noise (the moons) are not recovered at all; where a
  linear reduction applies (kind I), it does better (0.99, section 2).
* It changes the object. The projection moves rows towards their
  neighbours' flat, which sharpens the density: the saddle depths come out
  0.1 (q = 2) to 1.2 (q = 5) log units too deep on the sheets and 0.6 too
  deep for kind I. The partition is that of the data; the prominences are
  not.
* It is not a subsample operation: it needs the 100 nearest neighbours and
  one small eigenproblem for **every** row and pass. The local dimension is
  an input (a wrong q = 5 costs up to 0.07 on the sheets).
* The kNN mean gains little at the default threshold and reaches the same
  level only at the best threshold in hindsight (0.94–0.98 on the sheets):
  it removes less of the normal noise per pass and leaves the spurious
  peaks.

Of the list in the directive (local intrinsic dimension, local PCA, local
metric, local scaling, adaptive neighbourhood size, graph reliability), the
entries that concern the density or the graph were tested in section 1 and
did not help; the local projection of the data is the one that does, for
the one kind of data it is made for.

## 6. Three kinds of "high-dimensional", and where repair is possible

"High dimension" is three different situations; the estimator, and every
remedy, behaves differently in each.

| | I: low-dimensional signal + irrelevant coordinates | II: structure on a curved sheet | III: structure in every coordinate |
|---|---|---|---|
| The estimator on the data as given | fails from D ≈ 10 (shallow) to 20 (clear); false clusters first | exact without noise at any ambient dimension; fails like I with noise around the sheet, already at a tenth of the cluster scale when the sheet is tight | follows the intrinsic dimension: right at 5, usable at 10, wrong from 20 |
| Is the information there? | yes: 0.98 in the signal coordinates at every D | yes: 0.98 in the sheet coordinates | no smaller space exists |
| What repairs it | PCA above the bulk when the signal has the larger variance (0.98–0.99); least-Gaussian directions when it has not and the noise is Gaussian (0.88–0.96) | PCA above the bulk for moderate noise (0.87–0.97); local projection (0.93–0.98) | nothing that keeps the density; PCA can still give the partition when the cluster means span few dimensions (0.99 at D = 20) |
| What does not | another graph, another density estimate, another K, more vertices, 16 times more rows from D = 20 | UMAP when there is no noise (it tears the sheet); least-Gaussian directions | more rows (2^D per halving of the bandwidth) |
| Is the result the density tree of the data? | yes (the projection is the density that carries the structure) | approximately for PCA; no for the local projection (sharpened) and for UMAP | no (a marginal: right clusters, other depths) |
| How to tell from the data | a bulk of equal eigenvalues below a few large ones; intrinsic dimension estimate well below the ambient one after reduction | intrinsic dimension estimate far below the ambient dimension; grows with the scale when there is noise | no bulk; intrinsic dimension estimate above 10 that reduction does not lower |
| Real example | the expression data: bulk from the 21st component; major cell classes recovered after reduction (section 7) | – | the text embeddings: 154 of 384 eigenvalues above the edge, intrinsic dimension 22 (section 7) |

The boundary between "can be improved" and "cannot" is therefore not a
number of columns. It is whether a space of intrinsic dimension up to
about five to ten exists in which the structure lives, and whether a
criterion exists that finds it: variance (PCA), non-Gaussianity, or local
flatness. Where the structure itself needs twenty dimensions, the limit is
the sample size of section 4, and no estimator of this family passes it.

## 7. Two real data sets: distance and reduction (`28_hd_embeddings.py`)

18 221 documents × 384-d sentence embeddings (20 newsgroups) and 68 579
cells × 50 principal components (11 annotated cell types), the data of
Phase A section 5.3. Unchanged estimator after every representation; three
vertex draws. Four different questions are kept apart: are the original
neighbours kept (recall of the 15 nearest), does the partition agree with an
external label (ARI; "coarse" = six topic groups, or T / NK / B / myeloid /
progenitor cells, defined before the runs), is it reproducible (ARI between
vertex draws), and does the tree order the merges as the coarse classes do
(share of triples; chance 1/3). Both data sets were looked at while
representations were compared — they are development data for what follows.

**Documents.**

| Representation | dims | intrinsic dim. | neighbours kept | clusters | ARI | reproducible | merge order |
|---|---|---|---|---|---|---|---|
| as given (Euclidean = cosine: unit vectors) | 384 | 21.8 | 1.00 | 11 | 0.16 | 0.50 | 0.66 |
| PCA, 5 / 10 / 20 / 50 | | 4.7–13.7 | 0.04 / 0.12 / 0.24 / 0.46 | 3 / 7 / 13 / 17 | 0.05 / 0.07 / 0.20 / 0.20 | 0.58 / 0.66 / 0.30 / 0.33 | – / 0.25 / 0.41 / 0.35 |
| PCA above the bulk | 154 | 18.9 | 0.78 | 13 | 0.19 | 0.41 | 0.69 |
| the same, whitened | 154 | 22.9 | 0.67 | 10 | 0.10 | 0.25 | 0.42 |
| all components whitened | 384 | 34.4 | 0.55 | 7 | 0.02 | 0.08 | 0.10 |
| least-Gaussian directions, 10 | 10 | 8.1 | 0.06 | 8 | 0.02 | 0.73 | 0.32 |
| UMAP, 18 settings × 2 seeds | 2–10 | 1.6–3.0 | 0.12–0.34 | 22–32 | 0.38–0.41 | 0.80–0.89 | 0.57–0.70 |

* There is no low-dimensional linear signal space: 154 of the 384
  eigenvalues stand above the bulk, and no number of principal components
  gives more than 0.20 or a reproducible partition from 15 components on.
  Whitening and the least-Gaussian directions destroy what there is.
* The reference floor (section 3) changes nothing here (11 clusters, 0.17);
  the stability rule returns "no stable partition" for the data as given and
  for every PCA from 15 components.
* UMAP gives the only reproducible partitions, 22–32 clusters, ARI 0.38–0.41
  for all 18 combinations of 2 / 5 / 10 components, 15 / 30 / 100
  neighbours and min_dist 0 / 0.1 (`H_28_umap_grid.csv`) — in Phase A,
  k-means with the true number of topics reached 0.43 and Leiden 0.36 on the
  same kind of embedding. Many of the clusters are single topics (baseball
  96 %, cryptography 95 %, medicine 84 %, space 79 %; `H_28_cluster_contents.csv`).
* What this is and is not. A UMAP embedding keeps 12–34 % of the original
  neighbours and has an intrinsic dimension of 2 to 3. Two embeddings of the same
  data with different seeds give partitions that agree with ARI 0.81
  (0.69–0.87): a fifth of the partition is the embedding's own randomness.
  The tree describes the density of the embedding. In the original space
  the estimator finds 11 groups, one of them a third of the corpus.

**Cells.**

| Representation | dims | intrinsic dim. | clusters | ARI, 11 types | ARI, 5 classes | reproducible | at the reference floor: clusters, ARI 5 classes |
|---|---|---|---|---|---|---|---|
| as given | 50 | 16.7 | 11 | 0.10 | 0.39 | 0.71 | 8, 0.35 |
| rows scaled to unit length | 50 | 15.8 | 24 | 0.19 | 0.28 | 0.55 | 21, 0.29 |
| PCA, 2 / 3 / 5 | | 2.0–4.8 | 5 / 7 / 8 | 0.24 / 0.24 / 0.24 | 0.77 / 0.76 / 0.76 | 0.98 / 0.97 / 0.97 | 6–8, 0.76–0.77 |
| PCA, 10 / 15 | | 8.0 / 10.1 | 11 / 11 | 0.21 / 0.18 | 0.63 / 0.42 | 0.68 / 0.48 | 12 / 9, 0.61 / 0.76 |
| PCA above the bulk (20) | 20 | 12.0 | 12 | 0.19 | 0.62 | 0.75 | 8, 0.76 |
| the same, whitened | 20 | 11.1 | 10 | 0.13 | 0.36 | 0.25 | 6, 0.45 |
| UMAP, 18 settings × 2 seeds | 2–10 | 1.8–3.5 | 50–85 | 0.10–0.18 | 0.03–0.09 | 0.71–0.95 | unchanged |

* These data are of kind I with a visible bulk: the variances of the
  components are 29.9, 15.6, 11.9, 10.9, 5.9, …, 1.6 (11th), and 1.02–1.10
  from the 21st on. With the components above the bulk and
  the reference floor the tree separates the major cell classes (ARI with
  the five classes 0.76, against 0.39 for the data as given): B cells 98 %
  pure, NK cells in clusters of 65–100 %, dendritic cells 97 %, progenitors
  99 %, monocytes 59–79 %; the T-cell subtypes of the annotation stay in one
  cluster of 43 000 cells. Two to five components give the same classes with
  a reproducibility of 0.97.
* Against the 11 annotated types nothing exceeds 0.24 (k-means with 11
  clusters: 0.31 in Phase A). The annotation of T-cell subtypes is not a
  set of density modes, in any representation tried.
* UMAP is the wrong choice here: 50–85 clusters, ARI with the five classes
  0.03–0.09. The embedding breaks the large T-cell population into many
  blobs that the tree then reports.
* Scaling the rows to unit length (the cosine geometry) does not help.

**Reading.** The two sets fall on different sides of the line drawn in
sections 1–2. Where a bulk of noise directions exists, cutting it and
calibrating the threshold recovers the coarse structure in a space whose
density is a marginal of the data's. Where the structure has an intrinsic
dimension of about 20 and no bulk, nothing linear helps; a nonlinear
embedding gives a usable partition that belongs to the embedding. Neither
case is a density cluster tree of data with an intrinsic dimension of 20.

## 8. Next to existing tools (`32_hd_compare.py`)

Same data, seeds 1200–1209 (not used for any choice), every method through
its own package on every representation. Truth: the basins of the true
density — the target of the tree methods, not of k-means or Leiden. The
subsample tree is run at fixed settings; for HDBSCAN and Leiden the package
defaults are given and, after the slash, the member of a small grid that is
closest to the truth (hindsight, in their favour). k-means is given the true
number of clusters. "PCA" is the rule of section 2.

**Kind I, noise at the cluster scale** (12 data sets: four structures,
D = 10, 20, 50), mean ARI:

| Input | subsample tree | same, reference floor | tree, all rows | GUDHI ToMATo | HDBSCAN | k-means (true k) | Leiden |
|---|---|---|---|---|---|---|---|
| observed data | 0.52 | 0.54 | 0.52 | 0.45 | 0.04 / 0.05 | 0.79 | 0.76 / 0.93 |
| PCA rule | **0.99** | 0.99 | 0.98 | 0.96 | 0.23 / 0.79 | 0.79 | 0.12 / 0.55 |
| least-Gaussian rule | 0.96 | 0.96 | 0.96 | 0.95 | 0.16 / 0.76 | 0.72 | 0.13 / 0.52 |
| local PCA projection | 0.69 | 0.81 | 0.68 | 0.21 | 0.18 / 0.51 | 0.78 | 0.50 / 0.78 |
| UMAP, 5-d | 0.71 | 0.71 | 0.72 | 0.56 | 0.83 / 0.88 | 0.97 | 0.26 / 0.78 |

![comparison](../results/figures/H_32_compare.png)

* **The failure on the observed data is not the subsample tree's.** The same
  estimator on all rows (0.52), ToMATo (0.45) and HDBSCAN (0.04, and 0.05 at
  its best setting) fail with it. Whatever estimates a density in the
  observed space fails; section 1 says why.
* **Methods that do not estimate a density are less affected.** k-means
  with the true k (0.79: 0.94–1.00 on the three convex structures, 0.25 on
  the moons) and Leiden on the 15-NN graph (0.76; 0.93 at its best
  resolution) work on the observed data. The neighbour graph still knows
  which cluster a point belongs to (5 % of its edges cross clusters at
  D = 20) long after it has stopped resolving density levels. A user who
  needs only a partition of such data, and knows k or accepts a resolution
  parameter, does not need the tree.
* **After the reduction the tree is the most accurate method in the table**,
  with fixed settings: 0.99, exactly the right number of clusters in every
  run, level with the same estimator on all rows and with ToMATo (0.96; it
  over-counts the moons). HDBSCAN reaches 0.79 at its best setting and 0.23
  at its defaults; k-means with the true k stays at 0.79 because of the
  moons; Leiden at resolution 1 over-partitions two-dimensional data (0.12).
* **UMAP as the reduction** gives 0.83 with HDBSCAN at its defaults and 0.97
  with k-means when the true k is supplied — good partitions without any
  rule about dimensions. With the tree it gives 0.71: the embedding's own
  density blobs exceed the noise floor (the moons: 0.13–0.16), and HDBSCAN
  on the same embedding merges the shallow hierarchy (0.38–0.39 on the three
  hierarchy sets). No combination with UMAP returns a tree of the data.
* ToMATo with GUDHI's default density takes the ambient dimension as the
  unit of its prominences; on the locally projected data (ambient 20–50,
  intrinsic about 5) the same threshold gives 0.21. The tree itself is the
  same as ours (column "all rows").

**The other data** (mean ARI, default settings; best representation of each
method in bold where it matters):

| Data | Input | subsample tree | ToMATo | HDBSCAN, default / best | k-means (true k) | Leiden, default / best |
|---|---|---|---|---|---|---|
| noise 4 × louder (2 sets) | observed | 0.02 | 0.04 | 0.00 / 0.00 | 0.11 | 0.17 / 0.18 |
| | PCA rule | 0.24 | 0.20 | 0.00 / 0.21 | 0.29 | 0.03 / 0.08 |
| | least-Gaussian rule | **0.95** | 0.96 | 0.21 / 0.64 | 0.76 | 0.14 / 0.53 |
| | UMAP | 0.17 | 0.13 | 0.19 / 0.19 | 0.15 | 0.05 / 0.19 |
| correlated noise (2 sets) | observed | 0.36 | 0.28 | 0.01 / 0.01 | 0.13 | 0.38 / 0.68 |
| | PCA rule | 0.67 | 0.69 | 0.11 / 0.20 | 0.13 | 0.30 / 0.72 |
| | least-Gaussian rule | **0.94** | 0.96 | 0.18 / 0.62 | 0.76 | 0.16 / 0.57 |
| | UMAP | 0.36 | 0.17 | 0.68 / 0.68 | 0.62 | 0.15 / 0.63 |
| sheet with noise (5 sets) | observed | 0.62 | 0.38 | 0.09 / 0.11 | **0.97** | 0.83 / 0.96 |
| | PCA rule | 0.93 | 0.95 | 0.32 / 0.55 | 0.97 | 0.35 / 0.84 |
| | local projection | 0.94 | 0.15 | 0.17 / 0.41 | 0.96 | 0.36 / 0.86 |
| | UMAP | 0.78 | 0.49 | 0.68 / 0.76 | 0.96 | 0.24 / 0.86 |
| tight sheet with noise (2 sets) | observed | 0.73 | 0.46 | 0.07 / 0.09 | 0.91 | 0.63 / 0.97 |
| | PCA rule | 0.94 | 0.96 | 0.20 / 0.29 | 0.91 | 0.47 / 0.96 |
| | local projection | 0.96 | 0.09 | 0.14 / 0.23 | 0.94 | 0.22 / 0.91 |
| | UMAP | 0.75 | 0.27 | 0.70 / 0.77 | 0.97 | 0.16 / 0.74 |
| structure in every coordinate (2 sets) | observed | 0.83 | 0.79 | 0.12 / 0.14 | 0.98 | 0.98 / 0.98 |
| | PCA rule | 0.96 | 0.98 | 0.39 / 0.45 | 0.98 | 0.74 / 0.98 |
| | UMAP | 0.98 | 0.88 | 0.98 / 0.98 | 0.98 | 0.73 / 0.98 |

* When the noise is louder than the signal, or correlated, every method
  fails on the observed data and after PCA or UMAP, k-means with the true k
  included (0.11–0.29, 0.13). Only the least-Gaussian directions recover the
  structure, for every method that is then applied to them.
* On the sheets the structures are compact along the sheet, and k-means
  with the true k (0.91–0.97) and Leiden at its best resolution (0.96–0.97)
  are right on the observed data; the tree needs the reduction to reach
  0.93–0.96.
* HDBSCAN at its defaults is poor everywhere except on UMAP embeddings; its
  best grid member is used in the comparison, and it is still behind the
  tree after the reduction in every row but the last.

**One Gaussian in 20 dimensions** (how often is one cluster reported?):
subsample tree at the noise floor 1 of 10, at the reference floor 9 of 10;
tree on all rows 0; ToMATo 0; HDBSCAN at its defaults 0 (2.4 clusters on
the observed data, about 250 after any reduction; 5–10 of 10 at its best
setting, which allows a single cluster); Leiden 0 (it always partitions:
8.5 communities). After the PCA rule the answers are nearly the same (the
reference floor: 8 of 10); the rule
itself reduces a pure Gaussian to one component in 2 of 10 runs, because
the largest eigenvalue of pure noise can exceed the edge by chance —
harmless there, and a reason to give the edge a margin in a package.

**What this means for differentiation.** The reduction is what repairs the
data, and it repairs them for ToMATo as well; it is a preparation any user
of any density tree can apply. What a package can add is the part that is
not in the other tools: the dimension estimate that says when the
preparation is needed, the spectrum check that says whether it can work,
and a threshold that does not report clusters in a single Gaussian — in R
and Python alike.

## 9. Cost: end-to-end time and memory (`30_hd_cost.py`)

One process per run, one thread, the machine otherwise idle (load 1.0–2.0
before every run), seeds 1400–1402; one run where a run takes more than a
minute. Wall time **including the preparation**; "+ reference" adds the ten
reference fits. The PCA rule needs the neighbours of the raw vertices once,
for the dimension estimate; that is counted.

| Data | observed | PCA rule (components) | + reference: observed / PCA | least-Gaussian rule | local PCA projection | UMAP |
|---|---|---|---|---|---|---|
| 3 clusters + noise, 20 000 × 50 | 1.3 s | 1.0 s (2) | 10.6 / 1.7 s | 17 s | 28 s | 41 s |
| hierarchy + noise, 20 000 × 20 | 1.2 s | 0.9 s (2) | 9.4 / 1.6 s | 5.9 s | 11 s | 39 s |
| sheet with noise, 20 000 × 20 | 1.2 s | 1.1 s (6) | 9.5 / 2.9 s | 6.3 s | 11 s | 39 s |
| documents, 18 221 × 384 | 2.9 s | 4.6 s (154) | 25 / 17 s | 19 s | 135 s | 39 s |
| cells, 68 579 × 50 | 3.8 s | 6.2 s (20) | 30 / 29 s | 56 s | 152 s | 108 s |
| 3 clusters + noise, 200 000 × 50 | 12 s | 9.5 s (2) | – / 10.8 s | 228 s | – | – |
| 3 clusters + noise, 1 000 000 × 50 | 84 s | 72 s (2) | – | – | – | – |

Reference methods on the same input (seconds; observed / after the PCA
rule):

| Data | GUDHI ToMATo | HDBSCAN (min_cluster_size n/100) | k-means | Leiden |
|---|---|---|---|---|
| 20 000 × 50 | 21 / 1.2 | 18 / 1.4 | 0.12 / 1.1 | 6.4 / 2.9 |
| 20 000 × 20 | 7.3 / 1.1 | 5.9 / 1.2 | 0.15 / 0.9 | 6.2 / 2.8 |
| documents | 137 / 63 | 212 / 83 | 5.2 / 4.7 | 8.3 / 9.2 |
| cells | 348 / 62 | 163 / 48 | 0.8 / 3.4 | 50 / 51 |
| 200 000 × 50, after PCA | 12 | 18 | 0.8 (observed) | – |

* **The repair that works costs nothing.** With two components the estimator
  itself takes 0.09 s instead of 1.3 s; the preparation (0.8–1.0 s, most of
  it the raw neighbour query for the dimension estimate) makes the whole
  pipeline as fast as the fit on the observed data or faster, also at
  200 000 and a million rows. Where more components are kept (the documents:
  154; the cells: 20) it costs 60 % more.
* **By stage** (20 000 × 50, observed): neighbour query of the vertices 0.76 s,
  vertex graph 0.15 s, merge tree 0.01 s, labels of all rows 0.37 s. After
  the reduction: 0.04, 0.01, 0.01, 0.01 s. At a million rows the raw
  neighbour query is 66 s of the 84 s; the PCA pipeline spends 71 of its 72 s
  on the same query for the dimension estimate, which a package would take
  from a few hundred vertices instead of 4 000.
* **Reference floor**: ten more fits — 0.7–1.9 s after the reduction, 8–9 s
  on 20 000 observed rows, 13–26 s on the real data.
* **Local PCA projection**: 11–28 s for 20 000 rows (10–22 times the fit on
  the observed data), 135–152 s on the real data, and 0.5–2.3 GB of memory
  against 0.34–0.45 GB. It scales with all rows, not with the vertices.
* **Least-Gaussian rule**: 6–19 s for about 20 000 rows (four FastICA fits),
  228 s for 200 000.
* **UMAP**: 39–41 s for 20 000 rows and 108 s for the cells, one thread —
  14 to 33 times the tree on the observed data.
* Memory of the tree pipelines at 20 000 rows: 0.34–0.36 GB (process
  included); a million rows in 50 dimensions: 1.3 GB observed, 2.1 GB with
  the SVD.

**Accuracy against time** (ARI from section 8, time from this section;
`H_30_accuracy_time.csv`):

![accuracy and time](../results/figures/H_30_accuracy_time.png)

| Data | on the frontier (no other pipeline is both faster and at least as accurate) | the same without k-means, which is given the true k |
|---|---|---|
| 3 clusters + 48 noise coordinates | k-means on the observed data (0.12 s, 0.997) | tree after PCA (1.0 s, 0.991), ToMATo after PCA (1.2 s, 0.993) |
| 5 clusters + 18 noise coordinates | k-means (0.15 s, 0.965), tree after PCA (0.9 s, 0.971), ToMATo after PCA (1.1 s, 0.973) | tree after PCA, ToMATo after PCA |
| 5 clusters on a rolled sheet, D = 20 | k-means (0.13 s, 0.966), tree after the local projection (11.5 s, 0.966) | tree after PCA (1.1 s, 0.941), ToMATo after PCA (1.5 s, 0.959), tree after the local projection |

For compact clusters and a known k, k-means is on the frontier in all three
cases, 6 to 8 times faster than anything else; it is not a density tree and it
has no answer when k is the question. Among the methods that find the
number of clusters, the tree after PCA and ToMATo after PCA are the
frontier: same accuracy, about one second for 20 000 rows. The difference
between them appears with n, as in Phase A: at 200 000 rows ToMATo takes
2.8 s on the two components and the subsample tree 0.23 s, both after 9.2 s of
preparation. Everything slower — Leiden, the least-Gaussian rule, UMAP,
the local projection — buys no accuracy on the first two data sets; the
local projection buys 0.025 on the sheet for ten times the time.

## 10. Relation to prior work and software

Sources, with what was verified, are in `highdim_literature.md`. Nothing in
this study is a new method.

| Finding or technique | Already known as |
|---|---|
| The tree needs a number of rows that grows exponentially with the dimension of the support (section 4) | Chaudhuri, Dasgupta, Kpotufe & von Luxburg 2014 (upper and lower bound of order (2/σ)^d); Wang, Lu & Rinaldo 2019 |
| The ambient dimension is irrelevant, the intrinsic one counts (sheet without noise) | Balakrishnan et al. 2013, "Cluster trees on manifolds" |
| Noise off the sheet brings the ambient dimension back | The same paper proves recovery only for bounded noise of size about ρε/(24 d) and leaves general additive noise open; Genovese et al. 2012 give a logarithmic rate for manifold estimation under Gaussian noise |
| Density-peak methods stop at an intrinsic dimension of 10–20 | stated by the authors of PAk / DPA (d'Errico et al. 2021) |
| Distances concentrate, hubs appear | Beyer et al. 1999; Radovanović et al. 2010 |
| Mutual kNN, shared neighbours, local scaling | Brito et al. 1997, Maier et al. 2009; Jarvis & Patrick 1973, Ertöz et al. 2003 (`dbscan::sNNclust`); Zelnik-Manor & Perona 2004, Schnitzer et al. 2012. No study was found that shows them to help a density tree; here they do not. |
| Distance to measure; point-adaptive density with intrinsic dimension | Chazal et al. 2011 (GUDHI's default); PAk and k*NN in DADApy |
| Leading principal components need not carry the clusters; standardising and whitening can hide them | Chang 1983; Yeung & Ruzzo 2001; the scikit-learn documentation on whitening |
| Least-Gaussian directions for cluster structure | projection pursuit (Friedman & Tukey 1974), kurtosis directions (Peña & Prieto 2001), invariant coordinate selection (Tyler et al. 2009; R `ICS`, `ICSClust`) |
| A threshold calibrated on a reference distribution | gap statistic (Tibshirani, Walther & Hastie 2001), SigClust's Gaussian null (Liu et al. 2008), confidence sets for persistence diagrams (Fasy et al. 2014), AuToMATo's bootstrap |
| Denoising a noisy sample of a manifold before clustering; neighbour averaging | Hein & Maier 2006; MAGIC (van Dijk et al. 2018); blurring mean shift (Fukunaga & Hostetler 1975) |
| UMAP before density clustering, and its caveats | UMAP documentation ("does not completely preserve density", "false tears"); BERTopic's default pipeline; densMAP; Herrmann et al. (in favour); Chari & Pachter 2023 (against) |
| PCA on 10–50 components, then a neighbour graph and Leiden, for expression data | Luecken & Theis 2019 and the single-cell best-practice guides |

What the study adds is a measurement of each of these on data with a known
tree, in one setting and against oracle references: which ingredient costs
how much, and where each remedy stops.

## 11. R and Python (`34_hd_cross_language.py`, `r/hd_cross_language.R`)

The candidate preparations were written in R next to the Phase A prototype
and run on the same data and vertices as the Python code (n = 20 000,
m = 4 000, seed 1500). The R code needs no Python; the comparison passes it
only the inputs that must be shared.

| Step | R | Result against Python |
|---|---|---|
| principal components above the bulk | `prcomp`, base R | same number of components (2, 2, 6, and none for the quiet signal); scores equal to 2·10⁻¹⁴ up to the sign of a column, vertex densities to 10⁻¹³ (10⁻¹² and 7·10⁻¹¹ for the quiet signal, where one component is kept); **labels identical** |
| reference floor, the same reference samples | base R + prototype | largest prominences equal to 10⁻¹⁵–10⁻¹² |
| reference floor, each language's own random numbers | `rnorm` / NumPy | same distribution, not the same numbers: mean of five draws 0.23–0.46 (Python) and 0.27–0.48 (R) |
| local PCA projection, two passes | `RANN::nn2` + `eigen` | coordinates equal to 2·10⁻¹⁴; **labels identical**; 21 s in R against 10 s (kd-tree search in 20 dimensions and an R loop over rows) |
| least-Gaussian directions | `fastICA` 1.2-8 against scikit-learn `FastICA`, same start matrix | the plane of the two selected directions agrees to 3.4°, kurtosis −1.02 and −0.97 in both; labels agree with ARI 0.987, not identically; 10 s in R against 1.5 s |
| UMAP | not run | the documentation of `umap` (R), `uwot` and umap-learn states that identical embeddings across languages or machines are not available (`highdim_literature.md`, 7) |

Consequences for a package pair that must agree:

* PCA and the reference floor can be part of the common specification. The
  sign of a principal component is arbitrary in both languages and does not
  reach the tree (distances do not see it); the reference floor is
  conformance-tested with supplied reference samples and is otherwise a
  random quantity in each language, like the stability path.
* The local projection is exactly reproducible and twice as slow in plain R.
* Least-Gaussian directions and UMAP cannot be conformance-tested to
  identity. They can be documented as preparations a user may apply, not
  shipped as part of an analysis that both packages promise to reproduce.

## 12. What follows for the software and for the SoftwareX plan

**In the terms of the directive.** Four outcomes were named as possible.
The measurements say:

| Outcome | Verdict | Evidence |
|---|---|---|
| A. Simple preparation repairs the tree | **Yes, for one kind of data**: structure in a few linear directions that stand above a bulk of noise (and, mostly, a sheet with moderate noise around it) | section 2: 0.98–0.99 at every dimension up to 100, equal to the signal coordinates |
| B. A better graph or density estimate repairs it | **No** | section 1: no variant gains at the best threshold; the exact density does not either |
| C. A better threshold repairs it | **Partly**: false clusters go, resolution does not come back | section 3: one Gaussian split in 9 of 10 cases at the default threshold, in 1 of 10 at the reference floor; +0.07 ARI at D = 10–20 |
| D. An intrinsic limit dominates | **Yes, from an intrinsic dimension of about 20** | section 4: 16 to 64 times the rows change nothing at D = 20; section 7: the text embeddings |

**Recommendation: GO — the SoftwareX plan of Phase A stands, with three
additions to the specification and no new algorithm. The high-dimension
line of work ends here.** Nothing found changes what the software is (not
PIVOT), and nothing found undermines its low-dimensional core (not STOP).
The study replaces the sentence "the tree fails from about 20 dimensions"
by a statement of which data can be brought back into its regime, how, and
how the software says so.

**Proposed for the specification** (text in `phaseA_spec_draft.md`,
section 17; nothing is adopted until decided):

1. *Reference floor* — the prominence that the same fit produces on samples
   of one Gaussian with the covariance of the data; reported always when
   computed, and usable as the threshold. It is what keeps the default
   partition honest above ten dimensions.
2. *The dimension in `summary`* — the intrinsic dimension estimate with a
   note above 5 and a warning above 10.
3. *A reduction helper* — principal components above the bulk, explicit,
   never applied silently, with the spectrum shown so that the user sees
   whether a bulk exists.

All three are identical in R and Python on shared inputs (section 11) and
need no compiled code.

**Not proposed**: other graphs, other density estimates, per-point
dimensions (no gain); whitening or standardising inside the package
(harmful — and the existing warning on unequal column scales must not
suggest standardising as a default); least-Gaussian directions, the local
projection and UMAP as parts of the package (useful for particular data,
but respectively not reproducible between the languages, not a subsample
operation, and not a density of the data). They can be shown in the
documentation as preparations a user may choose.

**What changes in the claims of the paper** (Phase A report, section 8):

* Unchanged: the contribution is the R and Python pair from one
  specification, the diagnostic workflow and the stated limits — not the
  estimator, and none of the diagnostics as an object.
* Scope, more precisely than "ten dimensions or fewer": data whose structure
  has an intrinsic dimension of up to about five to ten — low-dimensional
  tables, or high-dimensional tables in which a few principal directions
  stand above a bulk of noise, analysed as "reduce, then tree".
* Limits, stated with numbers: the three kinds of section 6; the default
  threshold above ten dimensions and what the reference floor does about
  it; standardising and whitening; more rows do not help from twenty
  dimensions.
* A candidate example: the expression data, where the reduction and the
  reference floor take the agreement with the five major cell classes from
  0.39 to 0.76 — shown together with the agreement with the eleven
  annotated types (0.24, below k-means at 0.31), not instead of it.
* Not to be claimed: text or other embeddings (reachable only through
  UMAP, whose partition belongs to the embedding and cannot be reproduced
  across the two languages); "works in high dimension"; novelty of the
  reference floor or of the reduction rule.

**Effect on the judgement of Phase A.** The case for the submission gains a
defensible answer to the obvious question about dimension and a modest
widening of the range of use (tables of kind I). The case against is
unchanged in its main points: nothing is new, and the regime remains
narrow. The hope stated in the directive — that text embeddings and
expression data would become a selling point — is met for the coarse
structure of the expression data and not for the embeddings.

**Decisions for the maintainers**, in addition to the four still open from
Phase A (purpose, repository, name, licence):

5. Accept or reject the three additions, and decide whether
   `threshold = "auto"` should mean the reference floor when the intrinsic
   dimension estimate exceeds 5 (ten more fits in exactly the regime where
   the default partition otherwise contains false clusters).
6. Confirm that no further remedies for high dimension are pursued.
7. Whether the expression-data example goes into the paper.

## Files

| What | Where |
|---|---|
| Study code (not package code), tested in `tests/test_highdim.py` | `src/atdc/highdim.py`, `benchmarks/hd_common.py` |
| Experiment A: representations | `benchmarks/25_hd_subspace.py` |
| Experiment C: values, graph, labels apart; DADApy densities | `benchmarks/26_hd_decompose.py`, `26b_hd_pak.py` |
| Experiment D: bandwidth, threshold rules | `benchmarks/27_hd_threshold.py` |
| Experiment B: the two real data sets | `benchmarks/28_hd_embeddings.py` |
| Sample size | `benchmarks/29_hd_sample_size.py` |
| Experiment E: local projection, kNN mean | `benchmarks/31_hd_local.py` |
| Existing tools; end-to-end cost | `benchmarks/32_hd_compare.py`, `30_hd_cost.py` |
| R against Python | `benchmarks/34_hd_cross_language.py`, `benchmarks/r/hd_cross_language.R` |
| Tables and figures | `benchmarks/33_report_H.py` → `results/summary/H_*.csv`, `results/figures/H_*.png` |
| Raw results | `results/raw/25_hd_*` … `34_hd_*`; files tagged `dev` are the development seeds on which the rules were fixed, `final` and `main` the reported runs |
| Prior work | `docs/highdim_literature.md` |
| Proposed specification and API text (pending) | `docs/phaseA_spec_draft.md` section 17, `docs/phaseA_api.md` section 6 |
