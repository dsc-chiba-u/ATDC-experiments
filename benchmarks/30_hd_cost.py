"""High-dimension study: end-to-end wall time and peak memory of a
representation followed by the tree, one process per run, run alone.

Pipelines (the tree is the unchanged estimator: m = 4 000, K = 100,
dim = "auto", exact neighbours, labels for all rows):
  raw             no preparation
  pca             the rule pca_auto: the raw neighbours of the vertices for the dimension
                  estimate, a full SVD, the components above the Marchenko-Pastur edge
  ica             the rule ica_auto: FastICA on at most 50 components, on the data and on
                  three Gaussian reference samples
  lpca            local PCA projection, 100 neighbours, 2 dimensions, 2 passes
  umap            UMAP, 5 components, 30 neighbours, min_dist 0 (one thread)
  +ref            ten reference fits for the reference floor, added to a pipeline
Reference methods, each through its own package on the same input, raw and
after ``pca``: GUDHI ToMATo (all points), HDBSCAN (min_cluster_size n/100,
min_samples 10), k-means (number of annotated or true classes), Leiden (15-NN).

Columns: t_rep (preparation), t_estimator (the estimator incl. labels) and its stages
t_index_full, t_query, t_graph, t_tree, t_label, t_ref (reference fits), wall (everything),
cpu, rss_peak_mb, load_before.

usage: 30_hd_cost.py [--tag main] [--seeds 3]          # driver
       30_hd_cost.py --worker pipeline data n seed
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

from hd_common import H, RAW, ROOT, dump_json, env_info, make_data, noise_floor, save

import numpy as np

K, M = 100, 4000
REAL = {"pbmc68k": ("pbmc68k_pca50.npy", 11), "ng20": ("ng20_minilm384.npy", 20)}
SYN = {"type1_D50": (dict(family="type1", core="gauss3", D=50), 3),
       "type1_D20": (dict(family="type1", core="hier", D=20), 5),
       "sheet_D20": (dict(family="type2", core="hier", J=5, eps=0.3), 5)}


def load(data, n, seed):
    if data in REAL:
        return np.ascontiguousarray(np.load(ROOT / "data" / REAL[data][0]).astype(float)), REAL[data][1]
    return np.ascontiguousarray(make_data(SYN[data][0], n, seed).X), SYN[data][1]


def prepare(X, prep, seed):
    if prep == "raw":
        return X, {}
    if prep == "pca":                                # the rule pca_auto (it needs the raw neighbours once)
        from hd_common import K_GRAPH, Rep
        d_hat = Rep(X, H.draw_vertices(len(X), M, [seed, 0]), K_max=K, k_max=K_GRAPH, label=False).d_hat
        R, info = H.pca_auto(X, d_hat)
        return R, {"q": info["q"], "reduced": info["reduced"]}
    if prep == "ica":                                # the rule ica_auto (three reference fits)
        R, info = H.least_gaussian_auto(X, seed)
        return R, {"q": info["q"], "reduced": info["reduced"]}
    if prep == "lpca":
        return H.local_pca_denoise(X, 100, 2, iters=2), {"q": 2}
    if prep == "umap":
        import umap
        return np.asarray(umap.UMAP(n_components=5, n_neighbors=30, min_dist=0.0, random_state=int(seed),
                                    n_jobs=1).fit_transform(X), float), {"q": 5}
    raise KeyError(prep)


def worker(pipe, data, n, seed):
    from atdc.subsample import SubsampleTree
    X, kc = load(data, n, seed)
    n, d = X.shape
    out = {"pipeline": pipe, "data": data, "n": n, "d": d, "seed": seed}
    parts = pipe.split("+")
    method, prep = (parts[0].split(":") + ["raw"])[:2] if ":" in parts[0] else ("tree", parts[0])
    t0 = time.perf_counter(); c0 = time.process_time()
    R, info = prepare(X, prep, seed)
    R = np.ascontiguousarray(R)
    t1 = time.perf_counter()
    out.update(t_rep=t1 - t0, **info)
    be = H.backend_for(R.shape[1])
    if method == "tree":
        t = SubsampleTree(R, m=M, K=K, seed=seed, dim="auto", backend=be)
        est = t.estimate(noise_floor(K))
        t2 = time.perf_counter()
        out.update(t_estimator=t2 - t1, n_est=len(est.peak_idx), **{"t_" + k: v for k, v in est.times.items()})
        if "ref" in parts[1:]:
            def fit_fn(X0, b):
                return SubsampleTree(X0, m=M, K=K, seed=[seed, 100 + b], dim=t.d_hat, backend=be).tree.persistence
            ref = H.reference_prominence(R, fit_fn, B=10, seed=seed)
            out.update(t_ref=time.perf_counter() - t2, n_est_ref=t.n_clusters(max(noise_floor(K), float(ref.max()))))
    elif method == "tomato":
        from gudhi.clustering.tomato import Tomato
        tm = Tomato(graph_type="knn", density_type="logDTM", k=11, k_DTM=K + 1, merge_threshold=noise_floor(K), n_jobs=1)
        tm.fit(R)
        out.update(n_est=int(tm.n_clusters_))
    elif method == "hdbscan":
        import hdbscan
        cl = hdbscan.HDBSCAN(min_cluster_size=max(n // 100, 10), min_samples=10, core_dist_n_jobs=1).fit(R)
        out.update(n_est=int(cl.labels_.max() + 1), frac_noise=float(np.mean(cl.labels_ < 0)))
    elif method == "kmeans":
        from sklearn.cluster import KMeans
        KMeans(kc, n_init=5, random_state=0).fit(R)
        out.update(n_est=kc)
    elif method == "leiden":
        import igraph as ig
        import leidenalg
        ind = H.knn(R, R, 16)[1][:, 1:]
        e = np.unique(np.sort(np.stack([np.repeat(np.arange(n), 15), ind.ravel()], 1), 1), axis=0)
        p = leidenalg.find_partition(ig.Graph(n=n, edges=e.tolist()), leidenalg.RBConfigurationVertexPartition,
                                     resolution_parameter=1.0, seed=0)
        out.update(n_est=len(set(p.membership)))
    else:
        raise KeyError(method)
    out.update(wall=time.perf_counter() - t0, cpu=time.process_time() - c0,
               rss_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    print("RESULT " + json.dumps(out, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.worker:
        p, ds, n, seed = args.worker
        worker(p, ds, int(n), int(seed))
        sys.exit(0)
    trees = ["raw", "pca", "ica", "lpca", "umap", "raw+ref", "pca+ref"]
    others = [f"{m}:{p}" for m in ("tomato", "hdbscan", "kmeans", "leiden") for p in ("raw", "pca")]
    grid = []
    for data, n in (("type1_D50", 20_000), ("type1_D20", 20_000), ("sheet_D20", 20_000), ("ng20", 0), ("pbmc68k", 0)):
        grid += [(p, data, n) for p in trees + others]
    grid += [(p, "type1_D50", 200_000) for p in ("raw", "pca", "ica", "pca+ref", "tomato:pca", "hdbscan:pca",
                                                 "kmeans:raw", "kmeans:pca")]
    grid += [(p, "type1_D50", 1_000_000) for p in ("raw", "pca")]
    grid = [g for g in grid if args.only in g[0]]
    rows = []
    for pipe, data, n in grid:
        for seed in range(1400, 1400 + args.seeds):
            load_ = os.getloadavg()[0]
            try:
                p = subprocess.run([sys.executable, __file__, "--worker", pipe, data, str(n), str(seed)],
                                   capture_output=True, text=True, timeout=args.timeout)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                r = json.loads(line[0][7:]) if line else {"pipeline": pipe, "data": data, "n": n, "seed": seed,
                                                          "error": p.stderr[-300:]}
            except subprocess.TimeoutExpired:
                r = {"pipeline": pipe, "data": data, "n": n, "seed": seed, "error": f"timeout {args.timeout}s"}
            r["load_before"] = round(load_, 2)
            rows.append(r)
            print(pipe, data, n, seed, round(r.get("wall", float("nan")), 3), r.get("error", ""), flush=True)
            if "error" in r or r.get("wall", 0) > 60:
                break                                  # one run only for failures, time-outs and slow pipelines
        save(rows, f"30_hd_cost_{args.tag}")
    dump_json({"K": K, "m": M, "env": env_info()}, RAW / f"30_hd_cost_{args.tag}.json")
