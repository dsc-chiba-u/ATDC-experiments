# High-dimension study: prior work and software

Addendum to `literature_review.md` and `phaseA_software_survey.md` for the
study of why density cluster trees fail in high dimension
(`highdim_report.md`). Compiled 2026-12-07 from fetched sources.

**Marks.** **[V]** = statement read in fetched text; **[A]** = only abstract,
bibliographic record or search snippet fetched; **[M]** = from memory, not
verified. `ar5iv:ID` = full text at ar5iv.labs.arxiv.org/html/ID; `CR` =
Crossref record; `EPMC` = Europe PMC; CRAN = cran.r-project.org/web/packages/NAME;
PyPI = pypi.org/pypi/NAME/json.

## 1. Statistical limits

- **Chaudhuri, Dasgupta, Kpotufe, von Luxburg 2014** (IEEE TIT,
  arXiv:1406.1546; NIPS 2010 version [A]). [V ar5iv:1406.1546]
  - Thm 3.3: with k ≥ C(d log n/ε²)log²(1/δ), (σ,ε)-separated clusters at
    level λ are recovered once n ≥ k/(v_d(σ/2)^d λ)·(1+ε/2).
  - Thm 6.1 (Fano lower bound): n ≥ C₂/(v_d σ^d λ ε² d^{1/2})·log(1/(v_d σ^d λ d^{1/2})).
    "The only room for improvement, therefore, is in constants involving d."
  - Reading: every σ/2-ball in a cluster must hold about d log n points, so n
    grows like (2/σ)^d / v_d.
- **Balakrishnan, Narayanan, Rinaldo, Singh, Wasserman 2013** (NIPS 2013 [A];
  arXiv:1307.6515). [V ar5iv:1307.6515]
  - Thm 6 and Remark 1: n = O(d/(λε²v_dρ^d)·log(·)), ρ = C·min(σ, ετ/d, τ).
    "Our results only depend on the manifold dimension d and not the ambient
    dimension D."
  - Clutter noise (Thm 14, uniform background mixture): D enters through a
    condition on the level λ.
  - Additive noise (Thm 15): only bounded noise ‖η‖ ≤ θ with θ ≤ ρε/(24d).
  - General additive noise is not treated: recovery "via deconvolution" is
    possible "but we do not pursue this approach here". Nothing is proved for
    a manifold plus full-dimensional (e.g. Gaussian) noise of non-negligible
    size.
- **Genovese, Perone-Pacifico, Verdinelli, Wasserman 2012**, Ann. Stat.
  40:941–963, doi:10.1214/12-AOS994. [V ar5iv:1109.4540] Manifold estimation
  in Hausdorff loss is n^{-2/d} without noise; under additive Gaussian noise
  the lower bound is C/log n (Thm 8).
- **Jiang 2017**, ICML, PMLR 70:1684–1693. [V ar5iv:1703.03503] DBSCAN
  level-set Hausdorff rate Õ(n^{-1/(2β+D)}) in R^D and
  Õ(n^{-1/(2β+d·max{1,β})}) on a manifold; samples are assumed "supported on
  M" (no off-manifold noise model).
- **Wang, Lu, Rinaldo 2019**, JMLR 20(170):1–50. [V ar5iv:1706.03113]
  Cluster-tree separation rate (log n/n)^{α/(2α+d)}, minimax up to a log
  factor; Thm 2 requires n ≥ C/δ^{2+d/α}.
- **Mode estimation.** Dasgupta & Kpotufe 2014, NIPS 27:2555–2563 [A]: kNN
  mode error n^{-1/(4+d)} at the best k. Genovese et al. 2016
  [V ar5iv:1312.7567]: the theory needs n h^{d+4} → ∞; the largest example is
  10-D with n = 10 000.
- **Kim et al. 2016** [V ar5iv:1605.06416]: the confidence set is
  "dimension-free" only because the bandwidth is fixed and the target is the
  tree of the smoothed density.

**Net:** at fixed accuracy δ, n scales as δ^{-(2+d/α)}, with d the dimension
of the support. Noise coordinates raise that dimension unless the noise is
bounded at roughly ρε/d.

## 2. Distance concentration and hubness

- **Beyer et al. 1999**, ICDT, LNCS 1540:217–235 [CR]: farthest/nearest
  distance ratio → 1 when the relative variance of distances vanishes.
- **Radovanović et al. 2010**, JMLR 11:2487–2531 [V abstract]: hubness is "an
  inherent property of data distributions in high-dimensional vector space".
- **Schnitzer et al. 2012**, JMLR 13:2871–2902 [V abstract]: local scaling and
  mutual proximity; evaluated on classification and retrieval.
- **Zelnik-Manor & Perona**, NIPS 17:1601–1608 [A]: local scaling for spectral
  clustering.
- **Feldbauer & Flexer 2019**, KAIS 59:137–166 [V EPMC PMC7327987]: evaluation
  is kNN classification only; hubness "depends on a data set's intrinsic
  dimension rather than the embedding dimension"; one method family is
  "density gradient flattening".
- **Clustering.** Amblard et al. 2022, Bioinformatics 38:1045–1051 [A]:
  hubness reduction improves scRNA-seq clustering (algorithm not verified).
  No study was found that feeds hubness-reduced distances into DBSCAN,
  HDBSCAN, ToMATo or density peaks; the nearest existing thing is SNN density
  clustering. Methods that flatten density gradients remove the signal a
  density tree estimates (inference, not a cited result).
- **Software.** `scikit-hubness` is effectively unmaintained (PyPI 0.21.2 of
  2020, last commit 2022) [V].

## 3. Graph variants

- **Maier, Hein, von Luxburg 2009**, TCS 410:1749–1764 [V abstract]: mutual
  and symmetric kNN graphs differ mainly "when one attempts to detect the
  most significant cluster only"; k must be "rather of the order n than of
  the order log n".
- **Brito et al. 1997**, Stat. Prob. Lett. 35:33–42 [CR; content M]:
  mutual-kNN connectivity at k ~ log n.
- **Jarvis & Patrick 1973**, IEEE Trans. Comput. C-22:1025–1034, and
  **Ertöz, Steinbach, Kumar 2003**, SDM 47–58 [CR]: SNN graph and SNN density
  clustering. Both are in R: `dbscan::jpclust`, `dbscan::sNNclust` [V].
- **Houle et al. 2010**, SSDBM, LNCS 6187:482–500 [A]: rank-based SNN
  similarity is more stable than the primary distance in high dimension.
- **Single-cell SNN graphs**: Seurat `FindNeighbors` (k = 20, Jaccard, PCA
  dims 1:10) and `bluster::makeSNNGraph` [V]; both feed community detection,
  not a density tree.

## 4. Intrinsic-dimension-aware density

- **DPA** (d'Errico et al. 2021) [V ar5iv:1802.10549], verbatim: "due to the
  curse of dimensionality, the PAk algorithm does not work well when the
  intrinsic dimension of the data set is higher than 10-20, and therefore
  neither will DPA."
- **DADApy** (Glielmo et al. 2022) [V ar5iv:2205.03373]: designed "to work
  even when the intrinsic dimension of the data manifold is relatively high,
  of order ten or more"; high ambient dimension appears only with low
  intrinsic dimension (a 2-D sheet "embedded in a noisy 50D space").
- **TWO-NN** (Facco et al. 2017, Sci. Rep. 7:12140) [V abstract]: handles "a
  manifold perturbed by a high-dimensional noise" through scale analysis.
- **Software.** `scikit-dimension` 0.6.1 (maintained), R `intrinsicDimension`
  1.2.0 (2019), R `Rdimtools` 1.1.4 [V].
- None claims density clustering at high intrinsic dimension; ambient 50–4000
  is claimed only with intrinsic dimension of about 10 or less.

## 5. Dimension reduction before density clustering

- **Chang 1983**, Appl. Stat. 32:267–275 [V abstract]: "The components with
  the larger eigenvalues do not necessarily contain more information."
- **Yeung & Ruzzo 2001**, Bioinformatics 17:763–774 [V abstract]: clustering
  on principal components "does not necessarily improve, and often degrades,
  cluster quality".
- **Whitening**: scikit-learn's PCA page says it "will remove some
  information from the transformed signal (the relative variance scales of
  the components)" [V].
- **Milligan & Cooper 1988**, J. Classif. 5:181–204 [CR; result M]:
  standardisation by range beat z-scores.
- **Projection pursuit.** Friedman & Tukey 1974 [CR]; Peña & Prieto 2001,
  JASA 96:1433–1445 [A]: directions of extreme kurtosis for cluster
  identification.
- **ICS.** Tyler et al. 2009, JRSS B 71:549–592 [CR]; Alfons, Archimbaud,
  Nordhausen, Ruiz-Gazen (Econometrics and Statistics 40:126–152)
  [V abstract]: ICS tandem clustering "clearly outperforms the PCA-based
  approach". R `ICS` 1.4-2, `ICSClust` 0.1.1 [V].
- **SigClust** (Liu et al. 2008, JASA 103:1281–1293) [V manual]: single
  Gaussian null with estimated eigenvalues, 2-means cluster index. R
  `sigclust` 1.1.0.1 [V].
- **Gap statistic**: uniform reference on a box, PCA-aligned by default in
  `cluster::clusGap` [V].

## 6. UMAP or t-SNE before density clustering

- **UMAP documentation** [V umap-learn.readthedocs.io/en/latest/clustering.html]:
  "This is somewhat controversial, and should be attempted with care"; UMAP
  "does not completely preserve density"; it "can also create false tears in
  clusters". Suggested: n_neighbors = 30, min_dist = 0.0.
- **densMAP** (Narayan, Berger, Cho 2021, Nat. Biotechnol. 39:765–774)
  [V abstract]: t-SNE and UMAP "neglect the local density"; in umap-learn as
  `densmap=True`, in uwot as `dens_scale` [V].
- **BERTopic defaults** [V source]: `UMAP(n_neighbors=15, n_components=5,
  min_dist=0.0, metric="cosine")`, `HDBSCAN(min_cluster_size=10,
  metric="euclidean", cluster_selection_method="eom")`.
- **In favour**: Herrmann, Kazempour, Scheipl, Kröger, DMKD 38:840–887
  [V abstract]: UMAP before DBSCAN helps; the difficulty is separability, not
  nominal dimension.
- **Critiques.** Chari & Pachter 2023, PLoS Comput. Biol. 19:e1011288 [V]:
  reduction to 2-D "inevitably induces significant distortion"; Kobak &
  Linderman 2021 [A].
- **Single-cell practice.** Luecken & Theis 2019, Mol. Syst. Biol. 15:e8746
  [V]: "We recommend clustering by Louvain community detection on a
  single-cell KNN graph"; sc-best-practices.org: Leiden on 30 principal
  components (typical 10–50) [V].

## 7. R and Python reproducibility

- **PCA** is deterministic up to sign. `prcomp`: "The signs of the columns of
  the rotation matrix are arbitrary, and so may differ between different
  programs for PCA, and even between different builds of R" [V]. scikit-learn
  applies `svd_flip`; its `auto` solver may choose a randomised SVD [V].
- **UMAP**: identical embeddings across languages are not available. R `umap`
  vignette: "it will not be possible to produce exactly the same output from
  the two implementations" [V]. `uwot`: output can differ across machines and
  with more than one thread [V]. umap-learn: exact reproduction only with the
  same platform and dependency versions [V].
- **ICA**: both `fastICA` (R) and scikit-learn `FastICA` start from a random
  matrix and accept a supplied one; sign and order are indeterminate [V].

## 8. Checked while the report was written

- **Reference distributions.** Tibshirani, Walther & Hastie 2001, JRSS B
  63(2):411–423, doi:10.1111/1467-9868.00293 [V record]: the gap statistic
  compares a clustering criterion with its value under a null reference
  distribution. The reference floor of the study (largest prominence on
  samples of one Gaussian with the covariance of the data) is that idea with
  SigClust's null, applied to prominences.
- **Denoising a noisy sample of a manifold.** Hein & Maier, "Manifold
  Denoising", NIPS 2006 (Advances in NIPS 19:561–568) [V abstract]: a
  diffusion of the point sample generated by the graph Laplacian, with the
  graph recomputed after every step; reported to handle "non-trivial
  high-dimensional noise". van Dijk et al. 2018, Cell 174(3):716–729,
  doi:10.1016/j.cell.2018.05.061 [V record]: MAGIC, data diffusion over a
  cell graph for expression data. The local PCA projection and the kNN mean
  of experiment E are plain relatives of these, not new.
- **Mean shift.** Fukunaga & Hostetler 1975, IEEE Trans. Inf. Theory
  21(1):32–40, doi:10.1109/TIT.1975.1055330 [V record]. Replacing every row
  by the mean of its neighbours is one step of its blurring form: rows move
  towards denser places, so the density of the result is sharper than that
  of the data.
- **Distance to a measure.** Chazal, Cohen-Steiner & Mérigot 2011, Found.
  Comput. Math. 11:733–751, doi:10.1007/s10208-011-9098-0 [V record]; the
  empirical version is the root mean square distance to the k nearest
  neighbours (GUDHI's default density for ToMATo).

## Techniques that already exist and must not be presented as new

- Exponential-in-d sample complexity of cluster trees; dependence on
  intrinsic dimension; fragility to off-manifold noise.
- Fixed-bandwidth ("smoothed-density") trees as the dimension-free target.
- Hubness, local scaling, mutual proximity.
- Mutual-kNN and SNN graphs, and SNN-density clustering (already in R).
- Volumes in intrinsic dimension and adaptive k (PAk, DPA, DADApy), including
  the stated limit of intrinsic dimension 10–20.
- The warnings that leading principal components, standardisation or
  whitening can hide clusters.
- Kurtosis projection pursuit and ICS tandem clustering.
- Gaussian-null cluster significance (SigClust) and PCA-aligned uniform
  references (gap statistic).
- UMAP before HDBSCAN (UMAP docs, BERTopic) and its density caveat; densMAP.
- PCA followed by SNN or kNN graph and Leiden.
- A sign convention for PCA.
- Reference (null) distributions for a cluster criterion; diffusion or local-projection denoising before
  clustering; neighbour averaging (blurring mean shift).

## Not verified

Milligan & Cooper's result; contents of Beyer, Brito, Ertöz, SNN-DPC,
Tomašev and Peña–Prieto beyond their records; Amblard's clustering algorithm;
Dasgupta–Kpotufe beyond a search summary; the Kobak–Linderman text; Python
ICS or SigClust packages; Scanpy defaults.
