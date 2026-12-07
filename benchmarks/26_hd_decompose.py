"""High-dimension study, experiment C: vertex values, graph and labelling apart.

For one vertex draw (m vertices, the same in every cell) of one data set with
known signal coordinates, the tree is built from every combination of

  vertex values   est_full   kNN log-density in the observed space (the estimator)
                  true_full  true log-density of the observed data (D dimensions)
                  est_core   kNN log-density in the signal coordinates
                  true_core  true log-density of the signal coordinates
  vertex graph    knn_full   10-NN graph in the observed space (the estimator)
                  knn_core   10-NN graph in the signal coordinates (reference
                             built with knowledge of the truth: diagnosis only)

(block C3; data rows are attached to their nearest vertex in the space of the
graph).  Blocks C1 and C2 change one ingredient of the estimator at a time:

  C1  graphs on the observed space with the estimated and with the true
      values: kNN with 5 / 10 / 20 / 40 neighbours, mutual kNN, shared nearest
      neighbours, local scaling, without the longest edges, with the midpoint
      check of the Phase A estimator
  C2  vertex values on the 10-NN graph of the observed space: kNN density with
      K = 20 ... 400, distance to measure, mean log distance, kNN density with
      a dimension per point (raw and averaged over neighbours), a Gaussian
      kernel with one bandwidth
  M   number of vertices of the estimator: 1 000, 4 000, all points

Every row carries the measurements of hd_common.score: at the default
threshold (noise floor; estimated values are scaled with the intrinsic
dimension estimate as the software does), the best threshold in hindsight (an
upper bound), and the prominences of true and spurious peaks (independent of
the threshold and, as a ratio, of the unit).

Accuracy only; run in parallel.  Seeds: development 1100-1104, report 1200-1209.

usage: 26_hd_decompose.py [--seed0 1100] [--seeds 5] [--tag dev] [--jobs 24] [--sets I II III]
"""
import argparse
import warnings
from multiprocessing import Pool

from hd_common import (H, K_GRAPH, RAW, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, noise_floor, save,
                       score, spec_tag)

import numpy as np


warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1100)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--sets", nargs="*", default=["I", "II", "III"])
ap.add_argument("--blocks", nargs="*", default=["C3", "C1", "C2", "M"])
ap.add_argument("--tag", default="dev")
args = ap.parse_args()
n, K = args.n, args.K

SPECS = []
if "I" in args.sets:
    SPECS += [dict(family="type1", core=c, D=d) for c in ("gauss3", "hier", "hetero", "moons")
              for d in (2, 5, 10, 20, 50, 100)]
if "II" in args.sets:
    SPECS += [dict(family="type2", core=c, J=j, eps=e) for c in ("gauss3", "hier") for j in (1, 5, 25)
              for e in (0.0, 0.3, 1.0)]
if "III" in args.sets:
    SPECS += [dict(family="cube", k=k) for k in (3, 5, 7)] + [dict(family="blobs", D=d) for d in (5, 10, 20, 50)]


def task(job):
    spec, seed = job
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    Dm = data.X.shape[1]
    idx = H.draw_vertices(n, args.m, [seed, 0])
    Lv = L[idx]
    RF = Rep(data.X, idx, K_max=400, k_max=50)
    has_core = data.kind != "III"
    RC = Rep(data.Z, idx, K_max=K, k_max=K_GRAPH) if has_core else None
    base = dict(spec=spec_tag(spec), family=spec["family"], kind=data.kind, dataset=data.name, D=Dm, seed=seed, n=n,
                m=len(idx), K=K, d_hat=RF.d_hat, n_true=len(truth.modes(TAU_REF)[0]),
                contrast=H.contrast(data.X, idx, RF.dist[:, K - 1], seed),
                hub_skew=H.in_degree_skew(RF.vind, K_GRAPH))
    if has_core:
        base.update(recall_graph=H.neighbour_recall(RF.vind, RC.vind, K_GRAPH),
                    recall_K=H.neighbour_recall(RF.ind, RC.ind, K))
    rows = []
    floor = noise_floor(K)
    amb = {"amb": floor * Dm / RF.d_hat}          # the floor applied to values scaled with the ambient dimension
    Zv = data.Z[idx] if has_core else None
    f_est = RF.f(K, "auto")
    f_true = data.logp[idx]
    g_full = H.graph_knn(RF.vind, K_GRAPH)

    def add(block, values, graph, vt, **kw):
        r = dict(base, block=block, values=values, graph=graph)
        r.update(score(vt, truth, L, K=kw.pop("K_floor", K), extra_taus=kw.pop("extra", None),
                       keep_path=kw.pop("keep_path", False)))
        r.update(H.graph_stats(len(idx), vt.edges, Lv, Zv))
        r.update(kw)
        rows.append(r)

    if "C3" in args.blocks:
        vals = {"est_full": f_est, "true_full": f_true}
        graphs = {"knn_full": (g_full, RF.nearest)}
        if has_core:
            vals.update(est_core=RC.f(K, None), true_core=data.core.logpdf(data.Z[idx]))
            graphs["knn_core"] = (H.graph_knn(RC.vind, K_GRAPH), RC.nearest)
        for vn, f in vals.items():
            for gn, (g, near) in graphs.items():
                add("C3", vn, gn, H.VTree(f, g, idx, near), extra=amb if vn == "est_full" else None,
                    keep_path=True, **H.density_agreement(f, f_true, data.core.logpdf(data.Z[idx]) if has_core else None))
        if has_core:                               # the estimator's tree, data rows attached in the signal coordinates
            add("C3", "est_full", "knn_full/label_core", H.VTree(f_est, g_full, idx, RC.nearest))
    if "C1" in args.blocks:
        gs = {"knn5": H.graph_knn(RF.vind, 5), "knn10": g_full, "knn20": H.graph_knn(RF.vind, 20),
              "knn40": H.graph_knn(RF.vind, 40), "mutual10": H.graph_mutual(RF.vind, 10),
              "mutual20": H.graph_mutual(RF.vind, 20), "mutual40": H.graph_mutual(RF.vind, 40),
              "snn30_10": H.graph_snn(RF.vind, 30, 10), "snn50_10": H.graph_snn(RF.vind, 50, 10),
              "locscale30_10": H.graph_local_scaling(RF.vdist, RF.vind, 30, 10),
              "cap90": H.graph_capped(RF.vdist, RF.vind, 10, 0.9)}
        for gn, g in gs.items():
            add("C1", "est_full", gn, H.VTree(f_est, g, idx, RF.nearest))
            add("C1", "true_full", gn, H.VTree(f_true, g, idx, RF.nearest))
        # midpoint check: an edge carries at most the estimated density at its midpoint
        mid = 0.5 * (data.X[idx][g_full[:, 0]] + data.X[idx][g_full[:, 1]])
        fm = H.knn_log_density(H.knn(mid, data.X, K)[0][:, -1], K, n, RF.d_hat)
        w = np.minimum(np.minimum(f_est[g_full[:, 0]], f_est[g_full[:, 1]]), fm)
        add("C1", "est_full", "knn10+midpoint", H.VTree(f_est, g_full, idx, RF.nearest, w=w),
            capped_edges=float(np.mean(fm < np.minimum(f_est[g_full[:, 0]], f_est[g_full[:, 1]]))))
    if "C2" in args.blocks:
        core_lp = data.core.logpdf(data.Z[idx]) if has_core else None
        dens = {f"knn{k}": (H.density_knn(RF.dist, k, n, RF.d_hat), k) for k in (20, 50, 100, 200, 400)}
        dens["dtm100"] = (H.density_dtm(RF.dist, K, n, RF.d_hat), K)
        dens["meanlog100"] = (H.density_meanlog(RF.dist, K, n, RF.d_hat), K)
        fl, d_i = H.density_local_dim(RF.dist, K, n)
        dens["localdim100"] = (fl, K)
        dens["localdim100_smooth"] = (H.density_local_dim(RF.dist, K, n, RF.vind[:, :K_GRAPH])[0], K)
        h = float(np.median(RF.dist[:, K - 1]) / np.sqrt(RF.d_hat))
        dens["kde"] = (H.density_kde(RF.dist, 400, n, RF.d_hat, h), K)
        for dn, (f, kf) in dens.items():
            add("C2", dn, "knn10", H.VTree(f, g_full, idx, RF.nearest), K_floor=kf,
                local_dim_sd=float(np.std(d_i)) if dn.startswith("localdim") else np.nan,
                **H.density_agreement(f, f_true, core_lp))
    if "M" in args.blocks:
        for m in (1000, n):
            ix = H.draw_vertices(n, m, [seed, 0]) if m < n else np.arange(n)
            R = Rep(data.X, ix, K_max=K, k_max=K_GRAPH)
            r = dict(base, block="M", values="est_full", graph="knn_full", m=len(ix), d_hat=R.d_hat)
            r.update(score(R.tree(K, "auto"), truth, L, K=K))
            rows.append(r)
        r = dict(rows[0], block="M") if "C3" in args.blocks else None
        if r is not None:
            rows.append(r)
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
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["block"], r["values"], r["graph"], r["m"]))
    save(rows, f"26_hd_decompose_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS}, RAW / f"26_hd_decompose_{args.tag}.json")
