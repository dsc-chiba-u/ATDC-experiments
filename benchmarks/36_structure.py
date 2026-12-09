"""Software phase: the package next to existing methods, by kind of structure.

Data with a known generating process (n = 20 000).  The reference partition
is the basin partition of the TRUE density pruned at a prominence of 0.5 -
the density clusters - not the mixture components and not the result of any
method.  Agreement with the generating groups is recorded as a secondary
column (``ari_groups``).

Structures (section 8 of the development plan) -> data sets
  1 spherical, equal density   gauss3, gauss3_close
  2 non-convex                 moons, circles
  3 unequal density            density2, hetero
  4 unequal size               sizes3
  5 small group                rare05, rare1, rare2, rare5 (0.5 - 5 % of the rows)
  6 several peaks and passes   many16, gauss3_border
  7 hierarchy                  hier
  8 unimodal                   unimodal, banana
  9 noise only                 uniform
  10 signal + noise columns    gauss3 / hier in 10, 20, 50 columns (rotated; noise sd = cluster scale)

Methods (each through its own package, one thread)
  atdc            the Python package ATDC-py, all defaults (threshold = noise floor)
  atdc_ref        the same with threshold="reference"
  atdc_pca_*      structure 10 only: pca="parallel", "mle", "manual" (the true number, 2)
  tomato          GUDHI ToMATo on all rows: its logDTM density (k_DTM = 101), merge threshold =
                  the same noise floor; and a grid of thresholds
  hdbscan         package defaults; min_cluster_size = n / 100 with min_samples = 10 (a rule a
                  user could apply without knowing the answer); and a grid: min_cluster_size
                  n/400, n/100, n/25 x min_samples 10, 50 x single cluster allowed or not x
                  selection by excess of mass or by leaves.  (The leaf selection was added to
                  the grid after the development run, where the excess-of-mass selection kept
                  the two super-clusters of the hierarchical data in every grid member.)
  dbscan          min_samples = 10, eps = a quantile of the 10-th neighbour distance: 0.90 (rule)
                  and a grid of quantiles
  kmeans          the true number of clusters (knowledge the other methods do not have), and
                  the number chosen by the mean silhouette (2 .. 10; cannot answer 1)
For every method with a grid, the member closest to the reference is also
reported (setting = "best": hindsight, an upper bound that no user has).  For
atdc the same is done over the prominence threshold.

Columns: partition (n_est, ari, nmi, frac_noise, ari_nonnoise, ari_groups),
peaks and tree for the tree methods (fp, fn, f1, exact, triplet_recall,
depth_mae; metrics.evaluate), small group (jaccard_small, found_small),
reproducibility (ari_repeat: the same method with another seed, where it has
one), and the wall time under parallel load (orientation only; cost is
measured alone in 37_cost.py).

Seeds: development 1800-1802 (--tag dev), report 1900-1909 (--tag final).

usage: 36_structure.py [--seed0 1900] [--seeds 10] [--tag final] [--jobs 28]
"""
import argparse
import time
import warnings
from multiprocessing import Pool

from sw_common import (K_GRAPH, NOISE_DIMS, STRUCTURES, TAU_REF, PkgWorker, group_detected, label_scores,
                       make_2d, make_data, make_truth, score, vtree)

import numpy as np
from sklearn.metrics import adjusted_rand_score

from common import RAW, dump_json, env_info, save
from hd_common import spec_tag

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--seed0", type=int, default=1900)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--jobs", type=int, default=28)
ap.add_argument("--tag", default="final")
ap.add_argument("--only", default="", help="comma-separated data set names (for checks)")
args = ap.parse_args()
n = args.n
THRESHOLDS = [0.1, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0]
SMALL = {"rare05": 3, "rare1": 3, "rare2": 3, "rare5": 3, "sizes3": 2, "hetero": 3}   # the smallest group


def jobs_list():
    out = []
    for structure, names in STRUCTURES.items():
        out += [(structure, dict(name=name)) for name in names]
    out += [("10 signal + noise columns", spec) for spec in NOISE_DIMS]
    if args.only:
        keep = set(args.only.split(","))
        out = [j for j in out if j[1].get("name", j[1].get("core")) in keep]
    return out


def task(job):
    (structure, spec), seed = job
    if "name" in spec:
        data, groups = make_2d(spec["name"], n, seed)
        dataset = spec["name"]
    else:
        data = make_data(spec, n, seed)
        groups, dataset = None, f"{spec['core']}_D{spec['D']}"
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    X = data.X
    n_true = len(truth.modes(TAU_REF)[0])
    base = dict(structure=structure, dataset=dataset, spec=spec_tag(spec), D=X.shape[1], n=n, seed=seed,
                n_true=n_true)
    small = None if groups is None or dataset not in SMALL else groups == SMALL[dataset]
    rows = []

    def add(method, setting, labels, wall, default, **extra):
        r = dict(base, method=method, setting=setting, default=default, wall=wall, **label_scores(labels, L))
        if groups is not None:
            r["ari_groups"] = float(adjusted_rand_score(groups, labels))
        if small is not None:
            r["jaccard_small"], r["found_small"] = group_detected(labels, small)
        r.update(extra)
        rows.append(r)
        return r

    def best(method, candidates):
        """The grid member closest to the reference (hindsight): largest ARI; when the
        reference is one cluster the ARI is 0 for every partition into several parts, and
        the member with the fewest clusters and the least noise is taken."""
        if candidates:
            r = dict(max(candidates, key=lambda r: (r["ari"], -abs(r["n_est"] - n_true), -r["frac_noise"])))
            r.update(setting="best", default=0.0, best_of=r["setting"])
            rows.append(r)

    # ---- the package
    worker = PkgWorker()
    worker.set_data(X)
    variants = [("atdc", {}), ("atdc_ref", {"threshold": "reference"})]
    if structure.startswith("10"):
        variants += [("atdc_pca_parallel", {"pca": "parallel"}), ("atdc_pca_mle", {"pca": "mle"}),
                     ("atdc_pca_manual", {"pca": "manual", "n_components": data.Z.shape[1]})]
    for method, extra in variants:
        rec, arr = worker.fit(random_state=seed, **extra)
        if arr is None:                                   # a failed automatic selection is a result too
            rows.append(dict(base, method=method, setting="default", default=1.0, status=rec["status"],
                             reason=rec.get("reason", "")[:120], wall=rec.get("wall")))
            continue
        vt = vtree(arr)
        K = rec["n_neighbors"]
        tree_cols = score(vt, truth, L, K=K, tau0=rec["threshold"], data=data)
        r = add(method, "default", arr["labels"], rec["wall"], 1.0, status="ok", threshold=rec["threshold"],
                intrinsic_dim=rec["intrinsic_dim"], q=rec["q"], reference_floor=rec["reference_floor"],
                n_peaks=rec["n_peaks"], diagnostics=" ".join(rec["diagnostics"]),
                **{k: tree_cols[k] for k in ("fp", "fn", "f1", "exact", "triplet_recall", "depth_mae", "depth_bias",
                                             "sep_ratio", "separable") if k in tree_cols})
        assert abs(r["ari"] - tree_cols["ari"]) < 1e-9, (method, r["ari"], tree_cols["ari"])   # two tree codes agree
        rec2, arr2 = worker.fit(random_state=seed + 100000, **extra)                    # another seed
        if arr2 is not None:
            r["ari_repeat"] = float(adjusted_rand_score(arr["labels"], arr2["labels"]))
        if method in ("atdc", "atdc_pca_manual", "atdc_pca_mle"):                       # best threshold, hindsight
            b = dict(r)
            b.update(setting="best", default=0.0, ari=tree_cols["best_ari"], best_of=f"tau={tree_cols['best_ari_tau']}",
                     n_est=np.nan, nmi=np.nan)
            for k in ("fp", "fn", "f1", "exact", "triplet_recall", "depth_mae", "depth_bias", "ari_repeat",
                      "ari_groups", "jaccard_small", "found_small", "ari_nonnoise", "frac_noise"):
                b.pop(k, None)
            rows.append(b)
    floor, K = rec["noise_floor"], rec["n_neighbors"]
    worker.close()

    # ---- ToMATo on all rows (GUDHI)
    from gudhi.clustering.tomato import Tomato
    t0 = time.perf_counter()
    tm = Tomato(graph_type="knn", density_type="logDTM", k=K_GRAPH + 1, k_DTM=K + 1, merge_threshold=floor, n_jobs=1)
    tm.fit(X)
    add("tomato", "default", np.asarray(tm.labels_), time.perf_counter() - t0, 1.0, threshold=floor)
    cands = []
    for tau in THRESHOLDS:
        tm.merge_threshold_ = tau
        cands.append(add("tomato", f"tau={tau}", np.asarray(tm.labels_), np.nan, 0.0, threshold=tau))
    best("tomato", cands)

    # ---- HDBSCAN
    import hdbscan
    t0 = time.perf_counter()
    lab = hdbscan.HDBSCAN(core_dist_n_jobs=1).fit_predict(X)
    add("hdbscan", "default", lab, time.perf_counter() - t0, 1.0)
    cands = []
    for mcs in (n // 400, n // 100, n // 25):
        for ms in (10, 50):
            for single in (False, True):
                for select in ("eom", "leaf"):
                    t0 = time.perf_counter()
                    lab = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, allow_single_cluster=single,
                                          cluster_selection_method=select, core_dist_n_jobs=1).fit_predict(X)
                    rule = mcs == n // 100 and ms == 10 and not single and select == "eom"
                    cands.append(add("hdbscan", f"mcs={mcs},ms={ms},single={int(single)},{select}", lab,
                                     time.perf_counter() - t0, 0.5 if rule else 0.0))
    best("hdbscan", cands)

    # ---- DBSCAN
    from scipy.spatial import cKDTree
    from sklearn.cluster import DBSCAN
    d10 = cKDTree(X).query(X, 11)[0][:, -1] if X.shape[1] <= 10 else None
    if d10 is not None:
        cands = []
        for qt in (0.5, 0.75, 0.9, 0.95, 0.99):
            t0 = time.perf_counter()
            lab = DBSCAN(eps=float(np.quantile(d10, qt)), min_samples=10, n_jobs=1).fit_predict(X)
            cands.append(add("dbscan", f"eps_q={qt}", lab, time.perf_counter() - t0, 1.0 if qt == 0.9 else 0.0))
        best("dbscan", cands)

    # ---- k-means
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    t0 = time.perf_counter()
    km = KMeans(max(n_true, 1), n_init=10, random_state=0).fit(X)
    r = add("kmeans", "true_k", km.labels_, time.perf_counter() - t0, 0.5, k=n_true)
    r["ari_repeat"] = float(adjusted_rand_score(km.labels_, KMeans(max(n_true, 1), n_init=10,
                                                                   random_state=1).fit_predict(X)))
    t0 = time.perf_counter()
    sub = np.random.default_rng([seed, 0x51]).choice(n, 5000, replace=False)
    fits = {k: KMeans(k, n_init=10, random_state=0).fit(X) for k in range(2, 11)}
    sil = {k: silhouette_score(X[sub], f.labels_[sub]) for k, f in fits.items()}
    k_sil = max(sil, key=sil.get)
    add("kmeans", "silhouette_k", fits[k_sil].labels_, time.perf_counter() - t0, 1.0, k=k_sil)
    return rows


if __name__ == "__main__":
    jobs = [(j, seed) for j in jobs_list() for seed in range(args.seed0, args.seed0 + args.seeds)]
    jobs.sort(key=lambda j: -j[0][1].get("D", 2))
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if (i + 1) % 10 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    rows.sort(key=lambda r: (r["structure"], r["dataset"], r["seed"], r["method"], r["setting"]))
    save(rows, f"36_structure_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "thresholds": THRESHOLDS}, RAW / f"36_structure_{args.tag}.json")
