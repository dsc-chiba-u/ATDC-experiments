"""Phase A (3.1, 3.2): wall time by stage and peak memory, one process per run.

What is varied
  data      synthetic (hier d=2, hier_noise8 d=10, hier_noise48 d=50) and real
            (pbmc68k PCA-50, ng20 MiniLM-384, ng20 mpnet-768; see data_prep.py)
  n         2e4, 2e5, 1e6 for the synthetic sets
  m         250 ... 8000 vertices
  backend   kdtree (exact), brute (exact, no index), hnsw, nndescent
            (approximate; index on all data)
Reference methods on the same data: the full-data tree of the same estimator
(``full``; exact neighbours), GUDHI ToMATo, AuToMATo, HDBSCAN, densityCut (R)
and DADApy's ADP, each through its own package with the settings of
15_competitors_A.py.

For the approximate back-ends the worker also reports, outside the timed part,
the recall of the K neighbours of the vertices, the largest change of a vertex
log-density and whether the retained peaks are the same as with exact search.

Stages: index_full (index on all data), query (K neighbours of the m vertices),
graph (kNN graph of the vertices), tree, label (nearest vertex of all points).

``main`` was run with the first version of the exact matrix search, whose work
arrays grew with m*K*d (7 GB for 4000 vertices in 768 dimensions).  The search
now works in blocks of fixed size; ``brute2`` repeats the affected rows
(``--only sub:brute``).  Neighbours, densities and trees are unchanged.

``automato`` holds AuToMATo (defaults, one process), added after ``main``:
n = 20 000 in 2 and 10 dimensions and n = 200 000 in 2, each stopped after
--timeout seconds (50 dimensions were left out: ten already take tens of
minutes).  That run could not be made on an idle machine: every row carries
``load_before`` (1-minute load average) and ``cpu`` (CPU seconds of the
process), and the rows are to be read as upper bounds.

usage: 16_cost.py [--tag main] [--seeds 3] [--only TEXT] [--data NAME] [--max_n N]     # driver, run alone
       16_cost.py --worker method data n seed
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

from common import D, RAW, ROOT, dump_json, env_info, save

K, TAU = 100, 0.5
REAL = {"pbmc68k": "pbmc68k_pca50.npy", "ng20_minilm": "ng20_minilm384.npy", "ng20_mpnet": "ng20_mpnet768.npy"}


def load(data, n, seed):
    if data in REAL:
        X = np.load(ROOT / "data" / REAL[data]).astype(float)
        return np.ascontiguousarray(X if n <= 0 or n >= len(X) else X[:n])
    return np.ascontiguousarray(D.make(data).sample(n, np.random.default_rng(1000 + seed)))


def worker(method, data, n, seed):
    from atdc.subsample import SubsampleTree
    X = load(data, n, seed)
    n, d = X.shape
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {"method": method, "data": data, "n": n, "d": d, "seed": seed}
    t0 = time.perf_counter()
    c0 = time.process_time()                      # CPU time of this process: less sensitive to other jobs than wall time
    if method.startswith("sub:"):
        _, backend, m = method.split(":")
        t = SubsampleTree(X, m=int(m), K=K, seed=seed, backend=backend)
        est = t.estimate(TAU)
        wall = time.perf_counter() - t0
        out.update(m=t.m, backend=backend, n_est=len(est.peak_idx), **{"t_" + k: v for k, v in est.times.items()})
    elif method == "full":
        from scipy.spatial import cKDTree
        from atdc.core import estimate_from_vertex_tree, knn_graph_edges
        from atdc.density import knn_log_density
        from atdc.mergetree import merge_tree
        from atdc.subsample import _brute_knn, _exact_radius
        if d <= 15:
            dist, ind = cKDTree(X).query(X, K + 1)
            r = dist[:, K]
        else:
            _, i = _brute_knn(X, X, K, exclude=np.arange(n))
            r = _exact_radius(X, X, i[:, -1:])[:, 0]
            ind = np.concatenate([np.arange(n)[:, None], i], axis=1)
        t1 = time.perf_counter()
        f = knn_log_density(r, K, n, d)
        est = estimate_from_vertex_tree("full", merge_tree(f, knn_graph_edges(ind, 10)), TAU, np.arange(n))
        wall = time.perf_counter() - t0
        out.update(m=n, backend="kdtree" if d <= 15 else "brute", n_est=len(est.peak_idx), t_query=t1 - t0,
                   t_tree=wall - (t1 - t0))
    elif method == "tomato_gudhi":
        from gudhi.clustering.tomato import Tomato
        tm = Tomato(graph_type="knn", density_type="logDTM", k=11, k_DTM=K + 1, merge_threshold=TAU, n_jobs=1)
        tm.fit(X)
        wall = time.perf_counter() - t0
        out.update(m=n, n_est=int(tm.n_clusters_))
    elif method == "automato":
        from automato import Automato
        au = Automato(random_state=seed, parallelize=1).fit(X)     # defaults: 1000 bootstrap fits of ToMATo
        wall = time.perf_counter() - t0
        out.update(m=n, n_est=int(au.n_clusters_))
    elif method.startswith("hdbscan"):
        import hdbscan
        cl = hdbscan.HDBSCAN(min_cluster_size=max(n // 100, 10), min_samples=10, core_dist_n_jobs=1).fit(X)
        wall = time.perf_counter() - t0
        out.update(m=n, n_est=int(cl.labels_.max() + 1), frac_noise=float(np.mean(cl.labels_ < 0)))
    elif method in ("densitycut", "adp"):
        # separate interpreter (R, or the numpy<2 environment): time measured
        # inside it, memory = peak RSS of that child process
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            if method == "densitycut":
                X.tofile(tmp / "X.bin")
                (tmp / "meta.json").write_text(json.dumps(dict(n=n, d=d, seed=seed)))
                rs = ROOT / ".conda-env-r" / "bin" / "Rscript"
                subprocess.run([str(rs), str(ROOT / "benchmarks" / "r" / "densitycut_run.R"), str(tmp)], check=True,
                               capture_output=True, env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                                         "PATH": f"{rs.parent}:/usr/bin:/bin"})
                o = json.loads((tmp / "out.json").read_text())
                wall, nest = o["wall"], o["n_clusters"]
            else:
                np.save(tmp / "X.npy", X)
                subprocess.run([str(ROOT / ".conda-env-dadapy" / "bin" / "python"),
                                str(ROOT / "benchmarks" / "dadapy_worker.py"), str(tmp / "X.npy"), str(tmp / "o.npz"),
                                str(K + 1), "1.65", "PAk"], check=True, capture_output=True)
                o = np.load(tmp / "o.npz")
                wall, nest = float(o["time"]), int(len(np.unique(o["labels"])))
        rc = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        out.update(m=n, n_est=nest, wall=wall, rss_added_mb=np.nan, rss_peak_mb=rc / 1024, rss_child=True)
        print("RESULT " + json.dumps(out, default=float))
        return
    else:
        raise KeyError(method)
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out.update(wall=wall, cpu=time.process_time() - c0, rss_added_mb=(rss1 - rss0) / 1024, rss_peak_mb=rss1 / 1024)
    if method.startswith("sub:") and backend in ("hnsw", "nndescent"):
        ex = SubsampleTree(X, m=int(m), K=K, seed=seed, backend="kdtree" if d <= 15 else "brute")
        out["recall"] = float(np.mean([len(np.intersect1d(a, b)) / K for a, b in zip(ex.nb_ind, t.nb_ind)]))
        out["max_abs_df"] = float(np.max(np.abs(ex.f - t.f)))
        out["mean_df"] = float(np.mean(t.f - ex.f))
        e2 = ex.estimate(TAU)
        out["same_peaks"] = bool(np.array_equal(np.sort(e2.peak_idx), np.sort(est.peak_idx)))
        out["n_est_exact"] = len(e2.peak_idx)
        from sklearn.metrics import adjusted_rand_score
        out["ari_vs_exact"] = float(adjusted_rand_score(e2.labels, est.labels))
    print("RESULT " + json.dumps(out, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--only", default="", help="run only the methods whose name contains this text")
    ap.add_argument("--data", default="", help="run only the data sets whose name is exactly this")
    ap.add_argument("--max_n", type=int, default=0, help="run only configurations with n up to this (0: all)")
    args = ap.parse_args()
    if args.worker:
        m, ds, n, seed = args.worker
        worker(m, ds, int(n), int(seed))
        sys.exit(0)
    grid = []
    for n in (20_000, 200_000, 1_000_000):
        for m in (250, 1000, 4000, 8000):
            grid.append((f"sub:kdtree:{m}", "hier", n))
        grid += [("full", "hier", n), ("tomato_gudhi", "hier", n)]
        if n <= 200_000:
            grid += [("hdbscan", "hier", n), ("densitycut", "hier", n), ("adp", "hier", n)]
    for data, backends in (("hier_noise8", ("kdtree", "brute", "hnsw", "nndescent")),
                           ("hier_noise48", ("brute", "hnsw", "nndescent"))):
        for n in (20_000, 200_000):
            for m in (1000, 4000):
                grid += [(f"sub:{be}:{m}", data, n) for be in backends]
        grid += [("full", data, 20_000), ("tomato_gudhi", data, 20_000), ("hdbscan", data, 20_000)]
        grid += [(f"sub:{be}:4000", data, 1_000_000) for be in backends[:2] if be != "hnsw"]
    for data in ("pbmc68k", "ng20_minilm", "ng20_mpnet"):
        if not (ROOT / "data" / REAL[data]).exists():
            continue
        for m in (1000, 4000):
            grid += [(f"sub:{be}:{m}", data, 0) for be in ("brute", "hnsw", "nndescent")]
        grid += [("full", data, 0), ("tomato_gudhi", data, 0)]
        grid.append(("densitycut", data, 0) if data == "pbmc68k" else ("hdbscan", data, 0))
    # added after ``main`` (run as: --tag automato --only automato)
    grid += [("automato", "hier", 20_000), ("automato", "hier_noise8", 20_000), ("automato", "hier", 200_000)]
    grid = [g for g in grid if args.only in g[0]]
    grid = [g for g in grid if (not args.data or g[1] == args.data) and (not args.max_n or g[2] <= args.max_n)]
    rows = []
    for method, data, n in grid:
        for seed in range(700, 700 + args.seeds):
            load = os.getloadavg()[0]                  # 1-minute load before the run: 0 on an idle machine
            try:
                p = subprocess.run([sys.executable, __file__, "--worker", method, data, str(n), str(seed)],
                                   capture_output=True, text=True, timeout=args.timeout)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                r = json.loads(line[0][7:]) if line else {"method": method, "data": data, "n": n, "seed": seed,
                                                          "error": p.stderr[-300:]}
            except subprocess.TimeoutExpired:
                r = {"method": method, "data": data, "n": n, "seed": seed, "error": f"timeout {args.timeout}s"}
            r["load_before"] = round(load, 2)
            rows.append(r)
            print(method, data, n, seed, round(r.get("wall", float("nan")), 3), r.get("error", ""), flush=True)
            if "error" in r or r.get("wall", 0) > 60:
                break                                  # one run only for failures, time-outs and slow methods
        save(rows, f"16_cost_{args.tag}")
    dump_json({"K": K, "tau": TAU, "env": env_info()}, RAW / f"16_cost_{args.tag}.json")
