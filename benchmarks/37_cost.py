"""Software phase: wall time and peak memory of the two packages, and of
existing methods for scale, by number of rows and columns.

Every fit runs in a fresh process, one at a time, single-threaded, on an
otherwise idle machine (the load before each run is recorded).  ``wall`` is
the fit alone (reading the data and starting the interpreter are not
counted; they are in ``process_wall``); ``cpu`` is the CPU time of the fit,
which equals the wall time on an idle machine for these single-threaded fits
and is the less distorted of the two when other jobs run.  ``rss_peak_mb`` is
the peak resident memory of the process, the data included.

Data: three Gaussians in 2 columns; for more columns, noise columns of the
same scale are added and all columns rotated.

Fits
  atdc_py, atdc_r         the packages, all defaults
  atdc_py_reference       threshold="reference" (10 more fits); up to 100 000 rows, and
                          1 000 000 rows in 2 columns
  atdc_py_pca_mle, atdc_py_pca_parallel, atdc_r_pca_mle    10 and 50 columns
  kmeans                  scikit-learn, k = 3, n_init = 10
  hdbscan                 hdbscan package, min_cluster_size = n / 100, min_samples = 10; up to 100 000 rows
  tomato                  GUDHI ToMATo on all rows (logDTM, k_DTM = 101, k = 11); up to 100 000 rows
A method that is not run at a size is recorded with the reason; a run that
exceeds the time limit is recorded as such.

Seeds 2000-2002.

Runs: ``main`` (packages 0.9.0 and the existing methods, 9 December 2026);
``v091`` (the packages alone after the change of their matrix search for
large tables, version 0.9.1: ``--only atdc``).  The package version is
recorded in every row.

usage: 37_cost.py [--tag main] [--reps 3] [--limit 3600] [--only TEXT]
       37_cost.py --worker METHOD data.bin n d out.json      (internal)
"""
import argparse
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--limit", type=int, default=3600)
ap.add_argument("--sizes", default="")
ap.add_argument("--only", default="", help="run only the methods whose name contains this text")
ap.add_argument("--worker", nargs=5, default=None)
args = ap.parse_args()

if args.worker:                                            # ---- one competitor fit in this process
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    import numpy as np

    method, path, n, d, out = args.worker
    n, d = int(n), int(d)
    X = np.ascontiguousarray(np.fromfile(path, dtype=np.float64).reshape((n, d), order="F"))
    t0, c0 = time.perf_counter(), time.process_time()
    if method == "kmeans":
        from sklearn.cluster import KMeans
        labels = KMeans(3, n_init=10, random_state=0).fit_predict(X)
    elif method == "hdbscan":
        import hdbscan
        labels = hdbscan.HDBSCAN(min_cluster_size=n // 100, min_samples=10, core_dist_n_jobs=1).fit_predict(X)
    elif method == "tomato":
        from gudhi.clustering.tomato import Tomato
        tm = Tomato(graph_type="knn", density_type="logDTM", k=11, k_DTM=101, merge_threshold=0.5, n_jobs=1)
        tm.fit(X)
        labels = np.asarray(tm.labels_)
    else:
        raise SystemExit(method)
    wall = time.perf_counter() - t0
    hwm = [line for line in open("/proc/self/status") if line.startswith("VmHWM")][0]
    json.dump({"status": "ok", "wall": wall, "cpu": time.process_time() - c0,
               "n_clusters": int(len(set(labels.tolist()) - {-1})),
               "rss_peak_mb": int("".join(c for c in hwm if c.isdigit())) / 1024.0}, open(out, "w"))
    sys.exit(0)

# ---------------------------------------------------------------------------- driver
import tempfile  # noqa: E402

from sw_common import ENV1, H, run_once  # noqa: E402, I001

import numpy as np  # noqa: E402

from common import D, RAW, dump_json, env_info, save  # noqa: E402

SIZES = [(10 ** 4, 2), (10 ** 4, 10), (10 ** 4, 50), (10 ** 5, 2), (10 ** 5, 10), (10 ** 5, 50),
         (10 ** 6, 2), (10 ** 6, 10), (10 ** 6, 50)]
if args.sizes:
    SIZES = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")]
PKG = {"atdc_py": ("python", {}), "atdc_r": ("r", {}),
       "atdc_py_reference": ("python", {"threshold": "reference"}),
       "atdc_py_pca_mle": ("python", {"pca": "mle"}), "atdc_py_pca_parallel": ("python", {"pca": "parallel"}),
       "atdc_r_pca_mle": ("r", {"pca": "mle"})}


def skip_reason(method, n, d):
    if "pca" in method and d < 10:
        return "principal components are not used for 2 columns"
    if method == "atdc_py_reference" and n > 10 ** 5 and d > 2:
        return "not run: ten reference fits of this size"
    if method in ("hdbscan", "tomato") and n > 10 ** 5:
        return "not run above 100 000 rows"
    return None


def make(n, d, seed):
    if d == 2:
        return D.make("gauss3").sample(n, np.random.default_rng(1000 + seed))
    return H.type1("gauss3", d, n, seed, rotate=True).X


rows = []
for n, d in SIZES:
    for rep in range(args.reps):
        seed = 2000 + rep
        X = make(n, d, seed)
        with tempfile.TemporaryDirectory(prefix="atdc_cost_") as wd:
            data_file = os.path.join(wd, "x.bin")
            np.asfortranarray(X, dtype=np.float64).T.tofile(data_file)
            for method in [*PKG, "kmeans", "hdbscan", "tomato"]:
                if args.only not in method:
                    continue
                base = dict(method=method, n=n, d=d, seed=seed, load_before=os.getloadavg()[0])
                reason = skip_reason(method, n, d)
                if reason:
                    rows.append(dict(base, status="not run", reason=reason))
                    continue
                if method in PKG:
                    language, extra = PKG[method]
                    rec, _ = run_once(language, X, dict(extra, seed=seed), timeout=args.limit, workdir=wd,
                                      data_file=data_file)
                    r = dict(base, **{k: rec.get(k) for k in ("status", "reason", "wall", "cpu", "process_wall",
                                                                "rss_peak_mb", "n_clusters", "intrinsic_dim", "q",
                                                                "pca_time", "reference_time", "t_read", "version")})
                    for k, v in (rec.get("timings") or {}).items():
                        r[f"t_{k}"] = v
                else:
                    out = os.path.join(wd, "c.json")
                    t0 = time.perf_counter()
                    try:
                        subprocess.run([sys.executable, __file__, "--worker", method, data_file, str(n), str(d), out],
                                       env=ENV1 | {"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
                                       timeout=args.limit, capture_output=True)
                        rec = json.load(open(out)) if os.path.exists(out) else {"status": "crashed"}
                    except subprocess.TimeoutExpired:
                        rec = {"status": "timeout", "reason": f"more than {args.limit} s"}
                    r = dict(base, process_wall=time.perf_counter() - t0, **rec)
                rows.append(r)
                print(n, d, seed, method, r.get("status"), None if r.get("wall") is None else round(r["wall"], 2),
                      flush=True)
        save(rows, f"37_cost_{args.tag}")                 # kept up to date: a long run can be read while it goes
dump_json({"args": {k: v for k, v in vars(args).items() if k != "worker"}, "env": env_info(), "sizes": SIZES},
          RAW / f"37_cost_{args.tag}.json")
