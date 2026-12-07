"""High-dimension study, experiment A: is the information there?  Signal
subspace against the observed space and against practical reductions.

Data with known signal coordinates (atdc.highdim):
  type1   2-D structure + noise coordinates: isotropic at 0.5 / 1 / 2 / 4
          times the cluster scale, with three strong correlated factors, and
          rotated (signal spread over all observed columns)
  type2   the same structure on a rolled-up sheet in 4 / 20 / 100 dimensions,
          with noise normal to the sheet; and rolled twice as tightly ("IIc")
  cube, blobs   structure that fills the dimensions (no smaller signal space)

Representations, every one followed by the unchanged estimator (m = 4 000,
K = 100, dim = "auto", threshold = noise floor):
  raw        the observed data
  oracle     the signal coordinates (reference: what could be reached, not a method)
  std        every column divided by its standard deviation
  pcaQ       first Q principal components (Q = 2, 3, 5, 10, 20)
  pca_mp     as many as have an eigenvalue above the Marchenko-Pastur edge of the bulk
  pcawQ, pcaw_mp   the same scores divided by sqrt(eigenvalue + 0.1 mean eigenvalue)
  white      all components, whitened in the same way
  pca_auto   pca_mp, applied only when the intrinsic-dimension estimate of the raw fit
             exceeds 5 and at least one eigenvalue stands above the bulk
  rpQ        random orthogonal projection (Q = 2, 5, 10)
  icaQ       least-Gaussian directions of FastICA (Q = 2, 5)
  ica_auto   the FastICA directions whose |kurtosis| exceeds what the same search finds on
             Gaussian reference samples (the first version, 5 standard errors, was replaced
             after the development run dev_auto: it let noise directions in from D = 20)
  umapQ      UMAP (n_neighbors 15, min_dist 0; Q = 2, 5) - type2, and type1 at D = 20 and 50

Two vertex draws per data set, shared by all representations; "stability" is
the ARI between the two partitions.  Recall: share of the neighbours in the
signal coordinates that are neighbours in the representation.

Accuracy only (the column t_rep is for orientation; cost is measured in 30).
Seeds: development 1100-1104, report 1200-1209.

usage: 25_hd_subspace.py [--seed0 1100] [--seeds 5] [--tag dev] [--jobs 24]
"""
import argparse
import time
import warnings
from multiprocessing import Pool

from hd_common import (H, K_GRAPH, RAW, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, noise_floor, save,
                       score, spec_tag)

import numpy as np
from sklearn.metrics import adjusted_rand_score


warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1100)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--sets", nargs="*", default=["main", "scale", "factor", "rot", "II", "III", "IIc"])
ap.add_argument("--no_umap", action="store_true")
ap.add_argument("--reps", default="", help="regular expression: only these representations")
ap.add_argument("--skip", default="", help="regular expression: not these representations")
ap.add_argument("--tag", default="dev")
args = ap.parse_args()
n, K = args.n, args.K

SPECS = []
if "main" in args.sets:
    SPECS += [dict(family="type1", core=c, D=d) for c in ("gauss3", "hier", "hetero", "moons")
              for d in (2, 5, 10, 20, 50, 100)]
if "scale" in args.sets:
    SPECS += [dict(family="type1", core=c, D=d, sigma=s) for c in ("gauss3", "hier") for d in (10, 20, 50)
              for s in (0.5, 2.0, 4.0)]
if "factor" in args.sets:
    SPECS += [dict(family="type1", core=c, D=d, noise="factor") for c in ("gauss3", "hier") for d in (10, 20, 50)]
if "rot" in args.sets:
    SPECS += [dict(family="type1", core=c, D=20, rotate=True) for c in ("gauss3", "hier")]
if "II" in args.sets:
    SPECS += [dict(family="type2", core=c, J=j, eps=e) for c in ("gauss3", "hier") for j in (1, 5, 25)
              for e in (0.0, 0.3, 1.0)]
if "III" in args.sets:
    SPECS += [dict(family="cube", k=k) for k in (3, 5, 7)] + [dict(family="blobs", D=d) for d in (10, 20, 50)]
if "IIc" in args.sets:      # the sheet rolled more tightly (radius of curvature about 1.4 cluster scales instead of 2.8)
    SPECS += [dict(family="type2", core=c, J=j, eps=e, omega=(0.5, 0.9)) for c in ("gauss3", "hier") for j in (5, 25)
              for e in (0.0, 0.1, 0.3)]


def representations(data, spec, seed):
    """name -> (function returning the array, number of dimensions kept)."""
    X = data.X
    Dm = X.shape[1]
    fit = H.pca_fit(X)
    q_mp = max(H.n_components_mp(fit[2], len(X)), 1)
    reps = {"raw": lambda: X}
    if data.kind != "III":
        reps["oracle"] = lambda: data.Z
    if Dm > 2:
        reps["std"] = lambda: H.standardize(X)
        reps["white"] = lambda: H.pca(X, Dm, whiten=True, reg=0.1, fit=fit)
        for q in (2, 3, 5, 10, 20):
            if q < Dm:
                reps[f"pca{q}"] = lambda q=q: H.pca(X, q, fit=fit)
        for q in (2, 5, 10, 20):
            if q < Dm:
                reps[f"pcaw{q}"] = lambda q=q: H.pca(X, q, whiten=True, reg=0.1, fit=fit)
        if q_mp < Dm:
            reps["pca_mp"] = lambda: H.pca(X, q_mp, fit=fit)
            reps["pcaw_mp"] = lambda: H.pca(X, q_mp, whiten=True, reg=0.1, fit=fit)
        for q in (2, 5, 10):
            if q < Dm:
                reps[f"rp{q}"] = lambda q=q: H.random_projection(X, q, seed)
        if Dm >= 5:
            for q in (2, 5):
                reps[f"ica{q}"] = lambda q=q: H.least_gaussian(X, q, seed)
        want_umap = spec["family"] == "type2" or (spec["family"] == "type1" and Dm in (20, 50)
                                                 and spec.get("sigma", 1.0) == 1.0 and "noise" not in spec
                                                 and not spec.get("rotate"))
        if want_umap and not args.no_umap:
            def um(q):
                import umap
                return np.asarray(umap.UMAP(n_components=q, n_neighbors=15, min_dist=0.0, random_state=int(seed),
                                            n_jobs=1).fit_transform(X), float)
            for q in (2, 5):
                reps[f"umap{q}"] = lambda q=q: um(q)
    # the two rules with the number of dimensions decided by the data (fixed on the development seeds)
    info = {}

    def auto_pca():
        d_hat = Rep(X, H.draw_vertices(len(X), args.m, [seed, 0]), K_max=K, k_max=K_GRAPH, label=False).d_hat
        R, i = H.pca_auto(X, d_hat, fit=fit)
        info["pca_auto"] = i
        return R

    def auto_ica():
        R, i = H.least_gaussian_auto(X, seed)
        info["ica_auto"] = i
        return R
    if Dm > 2:
        reps["pca_auto"] = auto_pca
        reps["ica_auto"] = auto_ica
    import re
    if args.reps:
        reps = {k: v for k, v in reps.items() if re.fullmatch(args.reps, k)}
    if args.skip:
        reps = {k: v for k, v in reps.items() if not re.fullmatch(args.skip, k)}
    return reps, q_mp, fit[2], info


def task(job):
    spec, seed = job
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    Dm = data.X.shape[1]
    draws = [H.draw_vertices(n, args.m, [seed, b]) for b in range(2)]
    has_core = data.kind != "III"
    ref = [Rep(data.Z, ix, K_max=K, k_max=K_GRAPH, label=False) for ix in draws] if has_core else None
    reps, q_mp, ev, rep_info = representations(data, spec, seed)
    base = dict(spec=spec_tag(spec), family=spec["family"], kind=data.kind, dataset=data.name, D=Dm, seed=seed, n=n,
                K=K, n_true=len(truth.modes(TAU_REF)[0]), q_mp=q_mp,
                eig_top=" ".join(f"{v:.2f}" for v in ev[:6]), eig_median=float(np.median(ev)))
    for k in ("core", "sigma", "noise", "rotate", "J", "eps", "k", "omega"):
        if k in spec:
            base[k] = spec[k]
    rows = []
    for name, fn in reps.items():
        t0 = time.perf_counter()
        try:
            R = fn()
        except Exception as e:                     # recorded, never dropped
            rows.append(dict(base, rep=name, error=repr(e)[:200]))
            continue
        t_rep = time.perf_counter() - t0
        labs = []
        for b, ix in enumerate(draws):
            rp = Rep(R, ix, K_max=K, k_max=K_GRAPH)
            vt = rp.tree(K, "auto")
            r = dict(base, rep=name, b=b, q=R.shape[1], d_hat=rp.d_hat, t_rep=t_rep, t_fit=rp.time)
            r.update({k: v for k, v in rep_info.get(name, {}).items() if k in ("reduced", "kurt_top", "kurt_null")})
            r.update(score(vt, truth, L, K=K, data=data))
            if has_core:
                r.update(recall_graph=H.neighbour_recall(rp.vind, ref[b].vind, K_GRAPH),
                         recall_K=H.neighbour_recall(rp.ind, ref[b].ind, K))
            labs.append(vt.vertex_labels(noise_floor(K))[0][rp.nearest])
            rows.append(r)
        st = float(adjusted_rand_score(labs[0], labs[1]))
        for r in rows[-2:]:
            r["stability"] = st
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
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["rep"], r.get("b", 0)))
    save(rows, f"25_hd_subspace_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS}, RAW / f"25_hd_subspace_{args.tag}.json")
