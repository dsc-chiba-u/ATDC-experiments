"""Phase A: what existing packages already give for the three diagnostics.

The plan names a prominence path, a merge tree and a stability path as main
functions.  This script does not compare accuracy (15_competitors_A.py) or
cost (16_cost.py).  It runs the existing packages on one data set and records
which of the three objects each of them returns, in how many lines of user
code, so that the feature table of the report rests on calls that were
executed and not on documentation alone.

Data: ``hier`` (five clusters on a two-level hierarchy), n = 20 000, seed 400
(a development seed; nothing is tuned or compared here).

Python: GUDHI Tomato (same log-kNN density supplied, and its default), hdbscan,
AuToMATo, and the Phase A reference (all points and m = 4 000).
R (benchmarks/r/existing_features.R): dbscan::hdbscan, TDA::clusterTree,
fpc::clusterboot around a density clustering, each only if installed.

Output: results/raw/22_existing_features.csv, one row per recorded fact
(tool, language, item, value).

usage: 22_existing_features.py [--tag main] [--no_r] [--no_automato]
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from common import D, RAW, ROOT, dump_json, env_info, save
from atdc.subsample import SubsampleTree

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main")
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--seed", type=int, default=400)
ap.add_argument("--no_r", action="store_true")
ap.add_argument("--no_automato", action="store_true")
args = ap.parse_args()

K, n, seed = 100, args.n, args.seed
TAUS = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
X = D.make("hier").sample(n, np.random.default_rng(1000 + seed))
rows = []


def rec(tool, language, item, value):
    rows.append(dict(tool=tool, language=language, item=item, value=value))
    print(f"{tool:22s} {item:44s} {value}", flush=True)


def path_str(counts):
    return " ".join(str(int(c)) for c in counts)


rec("data", "-", "thresholds of the paths below", " ".join(str(t) for t in TAUS))
rec("machine", "-", "1-minute load at start (0 = idle)", round(os.getloadavg()[0], 2))


class Clock:
    """Wall and CPU seconds since creation; CPU time is given because the machine may be shared."""

    def __init__(self):
        self.w, self.c = time.perf_counter(), time.process_time()

    def __str__(self):
        return f"{time.perf_counter() - self.w:.2f} / {time.process_time() - self.c:.2f}"


# --- Phase A reference -------------------------------------------------------
ck = Clock()
ref = SubsampleTree(X, m=n, K=K, vertex_idx=np.arange(n))          # every row a vertex
full_path = [ref.n_clusters(t) for t in TAUS]
rec("reference, all points", "Python", "wall / CPU [s]", str(ck))
rec("reference, all points", "Python", "clusters at each threshold", path_str(full_path))
f = ref.f
ck = Clock()
st = SubsampleTree(X, m=4000, K=K, seed=[seed, 22])
sub_path = [st.n_clusters(t) for t in TAUS]
st.estimate(0.5)                                    # labels for all rows
rec("reference, m = 4000", "Python", "wall / CPU [s]", str(ck))
rec("reference, m = 4000", "Python", "clusters at each threshold", path_str(sub_path))

# --- GUDHI Tomato ------------------------------------------------------------
from gudhi.clustering.tomato import Tomato

for name, kw, fit_kw in (("GUDHI Tomato, same density", dict(density_type="manual"), dict(weights=f)),
                         ("GUDHI Tomato, default density", dict(density_type="logDTM", k_DTM=K + 1), {})):
    ck = Clock()
    tm = Tomato(graph_type="knn", k=11, n_jobs=1, **kw).fit(X, **fit_kw)
    rec(name, "Python", "wall / CPU [s]" + (" (density supplied)" if fit_kw else ""), str(ck))
    # prominence path: two lines of user code on the fitted object
    prom = tm.diagram_[:, 0] - tm.diagram_[:, 1]
    path = [len(tm.max_weight_per_cc_) + int((prom >= t).sum()) for t in TAUS]
    rec(name, "Python", "clusters at each threshold (from diagram_)", path_str(path))
    t0 = time.perf_counter()
    setter = []
    for t in TAUS:                                  # labels at a threshold without refitting
        tm.merge_threshold_ = t
        setter.append(len(np.unique(tm.labels_)))
    rec(name, "Python", "labels at a new threshold, time [ms]", round(1e3 * (time.perf_counter() - t0) / len(TAUS), 3))
    rec(name, "Python", "labels agree with the path", bool(setter == path))
    rec(name, "Python", "merge tree: children_ (rows), leaves", f"{len(tm.children_)}, {tm.n_leaves_}")
    rec(name, "Python", "plot_diagram() runs", bool(tm.plot_diagram() is None))
    rec(name, "Python", "methods", " ".join(m for m in dir(tm) if not m.startswith("_") and callable(getattr(tm, m))))
    if kw["density_type"] == "manual":
        rec(name, "Python", "thresholds with the same count as the reference on all points",
            f"{sum(a == b for a, b in zip(path, full_path))} of {len(TAUS)}")

# --- hdbscan -----------------------------------------------------------------
import hdbscan

ck = Clock()
hd = hdbscan.HDBSCAN(min_cluster_size=max(n // 100, 10), min_samples=10, core_dist_n_jobs=1).fit(X)
rec("hdbscan", "Python", "wall / CPU [s]", str(ck))
rec("hdbscan", "Python", "clusters, share unlabelled", f"{int(hd.labels_.max() + 1)}, {np.mean(hd.labels_ < 0):.2f}")
ct = hd.condensed_tree_.to_pandas()
rec("hdbscan", "Python", "condensed_tree_ rows (tree as a table)", len(ct))
rec("hdbscan", "Python", "condensed_tree_.plot() runs", bool(hd.condensed_tree_.plot() is not None))
rec("hdbscan", "Python", "cluster_persistence_ (one score per cluster)", " ".join(f"{v:.3f}" for v in hd.cluster_persistence_))
cuts = np.quantile(hd.single_linkage_tree_.to_pandas()["distance"], [0.5, 0.8, 0.9, 0.95, 0.99])
t0 = time.perf_counter()
cnt = [int(hd.single_linkage_tree_.get_clusters(c, min_cluster_size=max(n // 100, 10)).max() + 1) for c in cuts]
rec("hdbscan", "Python", "clusters at five distance cuts (no refit)", path_str(cnt))
rec("hdbscan", "Python", "one cut, time [ms]", round(1e3 * (time.perf_counter() - t0) / len(cuts), 1))
rec("hdbscan", "Python", "resampling stability", "none in the package")

# --- AuToMATo ----------------------------------------------------------------
if not args.no_automato:
    from automato import Automato
    ck = Clock()
    au = Automato(random_state=seed, parallelize=1).fit(X)
    rec("AuToMATo", "Python", "wall / CPU [s] (1000 bootstrap fits)", str(ck))
    rec("AuToMATo", "Python", "clusters chosen, width of the confidence band", f"{int(au.n_clusters_)}, {au.width_conf_band_:.3f}")
    prom = au.diagram_[:, 0] - au.diagram_[:, 1]
    prom = prom[np.isfinite(prom)]
    rec("AuToMATo", "Python", "clusters at each threshold (from diagram_)",
        path_str([len(au.max_weight_per_cc_) + int((prom >= t).sum()) for t in TAUS]))
    out = []
    for a in (0.05, 0.35, 0.65, 0.95):
        au.alpha = a
        out.append(f"{a}:{int(au.n_clusters_)}")
    rec("AuToMATo", "Python", "clusters by confidence level alpha (no refit)", " ".join(out))
    rec("AuToMATo", "Python", "plot_diagram() runs", bool(au.plot_diagram() is not None))
    rec("AuToMATo", "Python", "merge tree: children_ (rows)", len(au.children_) if hasattr(au, "children_") else "absent")

# --- R -----------------------------------------------------------------------
if not args.no_r:
    rs = ROOT / ".conda-env-r" / "bin" / "Rscript"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.ascontiguousarray(X).tofile(tmp / "X.bin")
        (tmp / "meta.json").write_text(json.dumps(dict(n=n, d=X.shape[1], seed=seed, K=K)))
        p = subprocess.run([str(rs), str(ROOT / "benchmarks" / "r" / "existing_features.R"), str(tmp)],
                           capture_output=True, text=True,
                           env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PATH": f"{rs.parent}:/usr/bin:/bin"})
        if p.returncode:
            rec("R", "R", "error", p.stderr[-400:])
        else:
            for r in json.loads((tmp / "out.json").read_text()):
                rec(r["tool"], "R", r["item"], r["value"])

save(rows, f"22_existing_features_{args.tag}")
dump_json({"args": vars(args), "env": env_info()}, RAW / f"22_existing_features_{args.tag}.json")
