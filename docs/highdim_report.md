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

<!-- SUMMARY -->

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
