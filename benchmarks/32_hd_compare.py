"""High-dimension study: the candidate preparations next to existing tools,
on seeds that were not used for any choice (1200-1209).

Representations
  raw      the observed data
  pca      the rule ``pca_auto``: principal components above the Marchenko-Pastur edge of
           the bulk when the intrinsic-dimension estimate of the raw fit exceeds 5
  ica      the rule ``ica_auto``: FastICA directions less Gaussian than the same search
           finds on Gaussian reference samples
  lpca     local PCA projection (100 neighbours, 2 dimensions, 2 passes)
  umap     UMAP (5 components, 30 neighbours, min_dist 0)
  oracle   the signal coordinates (reference; not for type-3 data)
Where a rule leaves the data unchanged the rows of ``raw`` are repeated under its name
(column ``reduced`` = False).

Methods on every representation (each through its own package, one thread)
  atdc           subsample tree, m = 4 000, K = 100, threshold = noise floor
  atdc_ref       the same tree at the reference floor (27_hd_threshold.py)
  full           the same estimator with every row as a vertex (ToMATo with the
                 log-kNN density), threshold = noise floor
  tomato         GUDHI ToMATo with its logDTM density on all rows, same threshold
  hdbscan        package defaults, and a grid of min_cluster_size (n/400,
                 n/100, n/25) with and without a single cluster allowed
  kmeans         with the true number of clusters (a reference with knowledge
                 the other methods do not have)
  leiden         15-NN graph, resolution 1 (default) and 0.1, 0.3

For hdbscan and leiden the grid member closest to the truth is reported next
to the default ("best": hindsight, favours them).  The truth is the basin
partition of the true density pruned at 0.5: the target of the tree methods,
not of k-means or Leiden.

Accuracy only (cost: 30_hd_cost.py).

usage: 32_hd_compare.py [--seed0 1200] [--seeds 10] [--tag final] [--jobs 28]
"""
import argparse
import time
import warnings
from multiprocessing import Pool

from hd_common import (H, K_GRAPH, RAW, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, noise_floor, save,
                       score, spec_tag)

import numpy as np
from sklearn.metrics import adjusted_rand_score

from atdc.subsample import SubsampleTree

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1200)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--jobs", type=int, default=28)
ap.add_argument("--tag", default="final")
args = ap.parse_args()
n, K = args.n, 100

SPECS = ([dict(family="type1", core=c, D=d) for c in ("gauss3", "hier", "hetero", "moons") for d in (10, 20, 50)]
         + [dict(family="type1", core=c, D=20, sigma=4.0) for c in ("gauss3", "hier")]
         + [dict(family="type1", core=c, D=20, noise="factor") for c in ("gauss3", "hier")]
         + [dict(family="type2", core=c, J=5, eps=e) for c in ("gauss3", "hier") for e in (0.3, 1.0)]
         + [dict(family="type2", core=c, J=25, eps=0.3) for c in ("gauss3", "hier")]
         + [dict(family="type2", core=c, J=5, eps=0.3, omega=(0.5, 0.9)) for c in ("gauss3", "hier")]
         + [dict(family="cube", k=5), dict(family="blobs", D=20), dict(family="type1", core="unimodal", D=20)])


def leiden(X, res, seed):
    import igraph as ig
    import leidenalg
    ind = H.knn(X, X, 16)[1][:, 1:]
    e = np.unique(np.sort(np.stack([np.repeat(np.arange(len(X)), 15), ind.ravel()], 1), 1), axis=0)
    p = leidenalg.find_partition(ig.Graph(n=len(X), edges=e.tolist()), leidenalg.RBConfigurationVertexPartition,
                                 resolution_parameter=res, seed=int(seed))
    return np.asarray(p.membership)


def task(job):
    spec, seed = job
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    kc = len(truth.modes(TAU_REF)[0])
    X = data.X
    fit = H.pca_fit(X)
    q_mp = H.n_components_mp(fit[2], n)
    idx = H.draw_vertices(n, args.m, [seed, 0])
    d_hat_raw = Rep(X, idx, K_max=K, k_max=K_GRAPH, label=False).d_hat
    info = {}

    def f_pca():
        R, info["pca"] = H.pca_auto(X, d_hat_raw, fit=fit)
        return R

    def f_ica():
        R, info["ica"] = H.least_gaussian_auto(X, seed)
        return R

    def um():
        import umap
        return np.asarray(umap.UMAP(n_components=5, n_neighbors=30, min_dist=0.0, random_state=int(seed),
                                    n_jobs=1).fit_transform(X), float)
    reps = {"raw": lambda: X, "pca": f_pca, "ica": f_ica, "lpca": lambda: H.local_pca_denoise(X, 100, 2, iters=2),
            "umap": um}
    if data.kind != "III":
        reps["oracle"] = lambda: data.Z
    base = dict(spec=spec_tag(spec), family=spec["family"], kind=data.kind, dataset=data.name, D=X.shape[1], seed=seed,
                n=n, n_true=kc, q_mp=q_mp)
    rows = []
    floor = noise_floor(K)

    def add(rep, method, labels, **kw):
        labels = np.asarray(labels)
        keep = labels >= 0
        rows.append(dict(base, rep=rep, method=method, n_est=int(len(np.unique(labels[keep]))),
                         ari=float(adjusted_rand_score(L, labels)), frac_noise=float(np.mean(~keep)),
                         k_correct=float(len(np.unique(labels[keep])) == kc), **kw))

    for rep, fn in reps.items():
        t0 = time.perf_counter()
        try:
            R0 = fn()
            R = np.ascontiguousarray(R0)
        except Exception as e:
            rows.append(dict(base, rep=rep, method="-", error=repr(e)[:200]))
            continue
        t_rep = time.perf_counter() - t0
        if R0 is X and rep != "raw":                 # the rule left the data alone: the rows of ``raw`` apply
            rows.extend(dict(r, rep=rep, reduced=False) for r in list(rows) if r["rep"] == "raw")
            continue
        d = R.shape[1]
        be = H.backend_for(d)
        rp = Rep(R, idx, K_max=K, k_max=K_GRAPH)
        vt = rp.tree(K, "auto")
        s = score(vt, truth, L, K=K)
        add(rep, "atdc", vt.vertex_labels(floor)[0][rp.nearest], param="floor", default=1.0, exact=s["exact"],
            best_ari=s["best_ari"], d=d, d_hat=rp.d_hat, t_rep=t_rep)

        def fit_fn(X0, b):
            return SubsampleTree(X0, m=args.m, K=K, seed=[seed, 100 + b], dim=rp.d_hat, backend=be).tree.persistence
        tau_r = max(floor, float(H.reference_prominence(R, fit_fn, B=10, seed=[seed, K]).max()))
        add(rep, "atdc_ref", vt.vertex_labels(tau_r)[0][rp.nearest], param=f"tau={tau_r:.2f}", default=1.0,
            exact=score(vt, truth, L, K=K, tau0=tau_r)["exact"], tau=tau_r)
        if rep == "oracle":
            continue
        full = Rep(R, np.arange(n), K_max=K, k_max=K_GRAPH)
        ft = full.tree(K, "auto")
        add(rep, "full", ft.vertex_labels(floor)[0], param="floor", default=1.0)
        try:
            from gudhi.clustering.tomato import Tomato
            tm = Tomato(graph_type="knn", density_type="logDTM", k=11, k_DTM=K + 1, merge_threshold=floor, n_jobs=1)
            tm.fit(R)
            add(rep, "tomato", tm.labels_, param="logDTM, floor", default=1.0)
        except Exception as e:
            rows.append(dict(base, rep=rep, method="tomato", error=repr(e)[:200]))
        import hdbscan
        grid = [(None, False)] + [(mcs, single) for mcs in (max(n // 400, 5), max(n // 100, 10), max(n // 25, 20))
                                  for single in (False, True)]
        if d > 30:                                   # the package needs minutes per fit there: defaults and one setting
            grid = [(None, False), (max(n // 100, 10), False)]
        for mcs, single in grid:
            try:
                cl = (hdbscan.HDBSCAN(core_dist_n_jobs=1) if mcs is None else
                      hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=10, allow_single_cluster=single,
                                      core_dist_n_jobs=1)).fit(R)
                add(rep, "hdbscan", cl.labels_, param="defaults" if mcs is None else f"mcs={mcs},single={int(single)}",
                    default=float(mcs is None))
            except Exception as e:
                rows.append(dict(base, rep=rep, method="hdbscan", error=repr(e)[:200]))
        from sklearn.cluster import KMeans
        add(rep, "kmeans", KMeans(max(kc, 1), n_init=5, random_state=0).fit_predict(R), param=f"k={kc}", default=1.0)
        for res in (1.0, 0.3, 0.1):
            add(rep, "leiden", leiden(R, res, seed), param=f"res={res}", default=float(res == 1.0))
    return rows


if __name__ == "__main__":
    jobs = [(s, seed) for s in SPECS for seed in range(args.seed0, args.seed0 + args.seeds)]
    jobs.sort(key=lambda j: -(j[0].get("D") or 4 * j[0].get("J", 0) or j[0].get("k", 0)))
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if (i + 1) % 10 == 0:
                print(i + 1, "/", len(jobs), flush=True)
                save(rows, f"32_hd_compare_{args.tag}")
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["rep"], r["method"], str(r.get("param"))))
    save(rows, f"32_hd_compare_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS}, RAW / f"32_hd_compare_{args.tag}.json")
