"""High-dimension study, experiment E: local geometry before the tree.

Run after A-D had shown that (i) the tree is exact in the signal coordinates,
(ii) no graph or density variant in the observed space comes near that, and
(iii) a linear reduction cannot find the signal when it lies on a curved
sheet.  Two existing ideas that use local geometry, each followed by the
UNCHANGED estimator:

  lpca_kK_qQ_iI   every row projected onto the Q-dimensional affine space
                  spanned by the leading principal directions of its K
                  nearest neighbours, I times (tangent-space projection /
                  manifold denoising; atdc.highdim.local_pca_denoise)
  mean_kK_iI      every row replaced by the mean of its K nearest neighbours,
                  I times (kNN smoothing; it also moves rows along the
                  structure, so the density is changed)

against raw (the observed data) and oracle (the signal coordinates).

Both variants need all-pairs neighbours of ALL rows: they are not subsample
operations (cost in 30_hd_cost.py).  The local dimension Q is an input; the
runs show what a wrong Q does (cube5 and blobs20 have no 2-D signal).

Accuracy only.  Seeds: development 1100-1104, report 1200-1209.

usage: 31_hd_local.py [--seed0 1100] [--seeds 5] [--tag dev] [--jobs 24]
       31_hd_local.py --design final --seed0 1200 --seeds 10 --tag final
"""
import argparse
import time
import warnings
from multiprocessing import Pool

from hd_common import (H, K_GRAPH, RAW, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, save, score,
                       spec_tag)

import numpy as np

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1100)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--tag", default="dev")
ap.add_argument("--design", default="dev", choices=["dev", "final"])
args = ap.parse_args()
n, K = args.n, args.K

SPECS = ([dict(family="type2", core=c, J=j, eps=e) for c in ("gauss3", "hier") for j in (1, 5, 25)
          for e in (0.0, 0.3, 1.0)]
         + [dict(family="type1", core=c, D=d) for c in ("gauss3", "hier", "moons") for d in (10, 20, 50)]
         + [dict(family="cube", k=5), dict(family="blobs", D=20)])
CHAINS = [("lpca", 100, 2), ("lpca", 100, 3), ("lpca", 100, 5), ("lpca", 30, 2), ("mean", 15, 0), ("mean", 50, 0)]
PASSES = {"lpca": 3, "mean": 2}
if args.design == "final":
    # fixed after the development run: 100 neighbours (30 gave the same), local dimension 2 and 5 (a wrong guess),
    # up to three passes for the first (the third pass was not monotone), kNN mean with 15 neighbours; the tightly
    # rolled sheet added (where a linear reduction should have it hardest); 100 dimensions only at noise 0.3
    SPECS = ([dict(family="type2", core=c, J=5, eps=e) for c in ("gauss3", "hier") for e in (0.3, 1.0)]
             + [dict(family="type2", core=c, J=25, eps=0.3) for c in ("gauss3", "hier")]
             + [dict(family="type2", core=c, J=5, eps=e, omega=(0.5, 0.9)) for c in ("gauss3", "hier") for e in (0.1, 0.3)]
             + [dict(family="type2", core=c, J=25, eps=0.3, omega=(0.5, 0.9)) for c in ("gauss3", "hier")]
             + [dict(family="type1", core=c, D=d) for c in ("gauss3", "hier", "moons") for d in (20, 50)]
             + [dict(family="cube", k=5), dict(family="blobs", D=20)])
    CHAINS = [("lpca", 100, 2), ("lpca", 100, 5), ("mean", 15, 0)]


def task(job):
    spec, seed = job
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    Dm = data.X.shape[1]
    idx = H.draw_vertices(n, args.m, [seed, 0])
    has_core = data.kind != "III"
    ref = Rep(data.Z, idx, K_max=K, k_max=K_GRAPH, label=False) if has_core else None
    base = dict(spec=spec_tag(spec), family=spec["family"], kind=data.kind, dataset=data.name, D=Dm, seed=seed, n=n,
                K=K, n_true=len(truth.modes(TAU_REF)[0]),
                local_spectrum=" ".join(f"{v:.3f}" for v in H.local_spectrum(data.X, 100, seed=seed)[:8]))
    rows = []

    def add(name, R, t_rep, **kw):
        rp = Rep(R, idx, K_max=K, k_max=K_GRAPH)
        r = dict(base, rep=name, d_hat=rp.d_hat, t_rep=t_rep, t_fit=rp.time, **kw)
        r.update(score(rp.tree(K, "auto"), truth, L, K=K, data=data))
        if has_core:
            r.update(recall_graph=H.neighbour_recall(rp.vind, ref.vind, K_GRAPH),
                     # how far the rows moved along / off the signal coordinates is not observable in general;
                     # what is: the distance between a row and its nearest vertex in the signal coordinates
                     label_dist=float(np.median(np.linalg.norm(data.Z - data.Z[idx][rp.nearest], axis=1))))
        rows.append(r)

    add("raw", data.X, 0.0)
    if has_core:
        add("oracle", data.Z, 0.0)
    for kind, k, q in CHAINS:
        R, t = data.X, 0.0
        for it in range(1, (PASSES[kind] if not (args.design == "final" and q == 5) else 2) + 1):
            t0 = time.perf_counter()
            R = H.local_pca_denoise(R, k, q) if kind == "lpca" else H.knn_mean(R, k)
            t += time.perf_counter() - t0
            add(f"lpca_k{k}_q{q}_i{it}" if kind == "lpca" else f"mean_k{k}_i{it}", R, t, k_local=k, q_local=q, iters=it)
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
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["rep"]))
    save(rows, f"31_hd_local_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS, "chains": CHAINS}, RAW / f"31_hd_local_{args.tag}.json")
