"""High-dimension study, experiment D: the bandwidth K and the threshold.

For K = 20, 50, 100, 200, 400 (m = 4 000 vertices, dim = "auto") the tree is
pruned
  floor       at the noise floor of K (the default),
  path        on a fixed grid of thresholds (clusters and ARI per threshold),
  oracle      at the threshold with the best ARI (hindsight; an upper bound),
  (the next two for K = 50, 100, 200 only)
  stable      at the finest threshold >= floor whose partition has stability
              >= 0.8 over B = 10 row subsamples (the rule of the
              specification draft, atdc.diagnostics.recommend),
  reference   at max(floor, largest prominence found on 10 samples of one
              Gaussian with the mean and covariance of the data, same n, K, m
              and unit) - atdc.highdim.reference_prominence.

The reference rule was written for this study on the development seeds; the
report seeds were not looked at before it was fixed.

Recorded apart from the partitions: prominences of true and spurious peaks
(does ANY threshold separate them?), the stability and the ARI at every
threshold of the stability grid (is a stable threshold a correct one?).

Accuracy only.  Seeds: development 1100-1104, report 1200-1209.

usage: 27_hd_threshold.py [--seed0 1100] [--seeds 5] [--tag dev] [--jobs 24]
"""
import argparse
import warnings
from multiprocessing import Pool

from hd_common import (H, K_GRAPH, RAW, TAU_REF, TAUS, Rep, dump_json, env_info, make_data, make_truth, noise_floor,
                       save, score, spec_tag)

import numpy as np
from sklearn.metrics import adjusted_rand_score

from atdc.diagnostics import recommend, stability_path, vertex_labels
from atdc.subsample import SubsampleTree, intrinsic_dim_mle

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1100)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--Ks", type=int, nargs="*", default=[20, 50, 100, 200, 400])
ap.add_argument("--Ks_rules", type=int, nargs="*", default=[50, 100, 200],
                help="K for which the two data-driven rules are run (they cost 20 fits each)")
ap.add_argument("--B", type=int, default=10)
ap.add_argument("--B_ref", type=int, default=10)
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--tag", default="dev")
args = ap.parse_args()
n = args.n

SPECS = ([dict(family="type1", core=c, D=d) for c in ("gauss3", "hier", "hetero", "moons", "unimodal")
          for d in (2, 5, 10, 20, 50)]
         + [dict(family="type2", core=c, J=5, eps=e) for c in ("gauss3", "hier") for e in (0.0, 0.3, 1.0)]
         + [dict(family="cube", k=k) for k in (5, 7)] + [dict(family="blobs", D=d) for d in (10, 20, 50)])


def task(job):
    spec, seed = job
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    X = data.X
    Dm = X.shape[1]
    be = H.backend_for(Dm)
    idx = H.draw_vertices(n, args.m, [seed, 0])
    RF = Rep(X, idx, K_max=max(args.Ks), k_max=K_GRAPH)
    g = H.graph_knn(RF.vind, K_GRAPH)
    base = dict(spec=spec_tag(spec), family=spec["family"], kind=data.kind, dataset=data.name, D=Dm, seed=seed, n=n,
                n_true=len(truth.modes(TAU_REF)[0]))
    rows = []
    for K in args.Ks:
        d_hat = intrinsic_dim_mle(RF.dist[:, :K])
        vt = H.VTree(H.density_knn(RF.dist, K, n, d_hat), g, idx, RF.nearest)
        floor = noise_floor(K)
        r = dict(base, K=K, d_hat=d_hat, floor=floor)
        r.update(score(vt, truth, L, K=K, keep_path=True))

        if K not in args.Ks_rules:
            rows.append(r)
            continue
        # reference rule: one Gaussian with the covariance of the data, same n, K, m, same unit
        def fit_fn(X0, b):
            t = SubsampleTree(X0, m=args.m, K=K, seed=[seed, 100 + b], dim=d_hat, backend=be)
            return t.tree.persistence
        ref = H.reference_prominence(X, fit_fn, B=args.B_ref, seed=[seed, K])
        tau_ref = max(floor, float(ref.max()))
        vl, pk = vt.vertex_labels(tau_ref)
        r.update(ref_max=float(ref.max()), ref_median=float(np.median(ref)), tau_reference=tau_ref,
                 n_est_reference=len(pk), ari_reference=float(adjusted_rand_score(L, vl[RF.nearest])),
                 exact_reference=float(score(vt, truth, L, K=K, tau0=tau_ref)["exact"]))
        # stability rule of the specification draft
        fit, tab = stability_path(X, K=K, m=args.m, B=args.B, seed=[seed, 0], backend=be)
        near = fit.nearest()
        aris = [float(adjusted_rand_score(L, vertex_labels(fit.tree, q["tau"])[near])) for q in tab]
        rec = recommend(tab, K)
        if rec:
            j = [q["tau"] for q in tab].index(rec[0]["tau"])
            r.update(tau_stable=rec[0]["tau"], n_est_stable=rec[0]["n_clusters"], ari_stable=aris[j],
                     stability_stable=rec[0]["stability"])
        else:                                   # no stable partition into several clusters: one cluster
            r.update(tau_stable=np.nan, n_est_stable=1, ari_stable=float(adjusted_rand_score(L, np.zeros(n, int))),
                     stability_stable=np.nan)
        r.update(stab_tau=" ".join(f"{q['tau']:.3f}" for q in tab),
                 stab_stability=" ".join(f"{q['stability']:.3f}" for q in tab),
                 stab_n=" ".join(str(q["n_clusters"]) for q in tab), stab_ari=" ".join(f"{a:.3f}" for a in aris),
                 stability_at_floor=min(tab, key=lambda q: abs(q["tau"] - floor))["stability"])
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
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["K"]))
    save(rows, f"27_hd_threshold_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS, "taus": TAUS}, RAW / f"27_hd_threshold_{args.tag}.json")
