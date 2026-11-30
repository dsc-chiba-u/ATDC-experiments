"""Phase A: does the resolution rule for small clusters hold beyond two dimensions?

12_subsample.py found, in 2-D, that a cluster is detected when about 12 or
more vertices fall into it.  The specification states that rule for every
result, so it is checked here in 5 and 10 dimensions: the ``rare`` data sets
(three unit Gaussians and one tight cluster holding 0.5, 1, 2 or 5 % of the
rows) with 0, 3 or 8 independent N(0,1) coordinates added -- the hard case
of 13_dimension.py, in which the added coordinates carry no structure.  The
truth is the tree of the 2-D density (truth.compute_truth).

Settings are the Phase A defaults, fixed before this run: K = 100,
k_graph = 10, dim = "auto", threshold = noise floor (0.50).  For every data
set and seed: the tree on all points, and m = 1000 ... 8000 with B vertex
draws.  Recorded: whether the small cluster was found (a retained peak lies in
its true basin), how many vertices fell into it, cluster count, ARI.

Seeds 820-829 (not used before).  Wall times are not reported.

usage: 23_rare_dimension.py [--tag main] [--seeds 10] [--jobs 10]
"""
import argparse
import warnings
from multiprocessing import Pool

import numpy as np
from sklearn.metrics import adjusted_rand_score

from common import D, RAW, compute_truth, dump_json, env_info, save
from atdc.diagnostics import noise_floor
from atdc.subsample import SubsampleTree

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--seed0", type=int, default=820)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--B", type=int, default=4)
ap.add_argument("--ms", type=int, nargs="*", default=[1000, 2000, 4000, 8000])
ap.add_argument("--noise", type=int, nargs="*", default=[0, 3, 8])
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--tag", default="main")
args = ap.parse_args()
n, K = args.n, args.K
tau = noise_floor(K)
DATASETS = [r if q == 0 else f"{r}_noise{q}" for q in args.noise for r in D.RARE]


def task(job):
    name, seed = job
    dist = D.make(name)
    X = dist.sample(n, np.random.default_rng(1000 + seed))
    truth = compute_truth(dist, X)
    L = truth.labels(tau)
    cnt = np.bincount(L)
    a = int(np.argmin(cnt))
    base = dict(dataset=name, d=X.shape[1], seed=seed, n=n, K=K, tau=tau, n_true=len(cnt), small_share=cnt[a] / n,
                small_rows=int(cnt[a]))
    rows = []

    def record(t, m, b):
        e = t.estimate(tau)
        rows.append(dict(base, m=m, b=b, n_est=len(e.peak_idx), small_found=float(np.any(L[e.peak_idx] == a)),
                         small_vertices=int(np.sum(L[t.idx] == a)), ari=adjusted_rand_score(L, e.labels),
                         d_hat=float(t.dim)))

    record(SubsampleTree(X, m=n, K=K, vertex_idx=np.arange(n), dim="auto"), n, 0)
    for m in args.ms:
        for b in range(args.B):
            record(SubsampleTree(X, m=m, K=K, seed=[seed, b], dim="auto"), m, b)
    return rows


if __name__ == "__main__":
    jobs = [(d, s) for d in DATASETS for s in range(args.seed0, args.seed0 + args.seeds)]
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if (i + 1) % 10 == 0:
                print(i + 1, "/", len(jobs), flush=True)
                save(rows, f"23_rare_dimension_{args.tag}")
    rows.sort(key=lambda r: (DATASETS.index(r["dataset"]), r["seed"], r["m"], r["b"]))
    save(rows, f"23_rare_dimension_{args.tag}")
    dump_json({"args": vars(args), "tau": tau, "env": env_info()}, RAW / f"23_rare_dimension_{args.tag}.json")
