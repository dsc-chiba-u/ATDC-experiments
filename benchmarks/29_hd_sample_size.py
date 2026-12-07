"""High-dimension study: does more data repair the tree in the observed space?

Type-1 data (2-D structure + isotropic noise coordinates at the cluster
scale) in D = 10, 20, 50 with n = 5 000 ... 320 000 rows.  The graph of the
estimator lives on the m vertices, so n alone only sharpens the density
values; m is therefore varied as well (4 000, 16 000, and up to 64 000 or all
rows).  Vertex values: the kNN estimate (K = 100) and the true D-dimensional
log-density (what an estimator without error would deliver).

Per run: ARI at the noise floor, the best ARI over the thresholds (hindsight),
and the prominences of true and spurious peaks.

Accuracy only.  Seeds: 1300-1302 (not used for any choice).

usage: 29_hd_sample_size.py [--tag main] [--jobs 12]
"""
import argparse
import warnings
from multiprocessing import Pool

from hd_common import H, K_GRAPH, RAW, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, save, score, spec_tag

import numpy as np

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seed0", type=int, default=1300)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--ns", type=int, nargs="*", default=[5000, 20000, 80000, 320000])
ap.add_argument("--ms", type=int, nargs="*", default=[4000, 16000, 64000])
ap.add_argument("--Ds", type=int, nargs="*", default=[10, 20, 50])
ap.add_argument("--cores", nargs="*", default=["gauss3", "hier"])
ap.add_argument("--jobs", type=int, default=12)
ap.add_argument("--tag", default="main")
args = ap.parse_args()
K = 100


def task(job):
    core, Dm, n, seed = job
    spec = dict(family="type1", core=core, D=Dm)
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    rows = []
    for m in sorted({min(m, n) for m in args.ms}):
        idx = H.draw_vertices(n, m, [seed, 0]) if m < n else np.arange(n)
        rp = Rep(data.X, idx, K_max=K, k_max=K_GRAPH)
        g = H.graph_knn(rp.vind, K_GRAPH)
        for values, f in (("est_full", rp.f(K, "auto")), ("true_full", data.logp[idx])):
            r = dict(spec=spec_tag(spec), core=core, D=Dm, n=n, m=len(idx), seed=seed, values=values, d_hat=rp.d_hat,
                     r_K=float(np.median(rp.dist[:, K - 1])))
            r.update(score(H.VTree(f, g, idx, rp.nearest), truth, L, K=K))
            rows.append(r)
    return rows


if __name__ == "__main__":
    jobs = [(c, d, n, s) for c in args.cores for d in args.Ds for n in args.ns
            for s in range(args.seed0, args.seed0 + args.seeds)]
    jobs.sort(key=lambda j: -j[1] * j[2])
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            print(i + 1, "/", len(jobs), flush=True)
            save(sorted(rows, key=lambda q: (q["core"], q["D"], q["n"], q["m"], q["seed"], q["values"])),
                 f"29_hd_sample_size_{args.tag}")
    dump_json({"args": vars(args), "env": env_info()}, RAW / f"29_hd_sample_size_{args.tag}.json")
