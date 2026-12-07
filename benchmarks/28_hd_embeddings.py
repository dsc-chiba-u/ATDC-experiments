"""High-dimension study, experiment B: distance and reduction on the two real
data sets of Phase A (see data_prep.py).

  ng20      18 221 documents, 384-d sentence embeddings (unit length), 20 newsgroups
  pbmc68k   68 579 cells, 50 principal components, 11 annotated cell types

Representations, each followed by the unchanged estimator (m = 4 000, K = 100,
dim = "auto"; three vertex draws):
  raw                      Euclidean distance on the data as given
  l2                       rows scaled to unit length (pbmc68k; the embeddings
                           have unit length already, and for unit vectors the
                           Euclidean and the cosine distance order the
                           neighbours identically, so "cosine" is not a
                           separate row - checked in the metadata)
  pcaQ, pca_mp             principal components
  pcawQ, pcaw_mp, white    the same, whitened (regularisation 0.1)
  icaQ                     least-Gaussian directions (FastICA on 50 components)
  umap_cQ_nN_dM_sS         UMAP with Q components, N neighbours, min_dist M, seed S

Four things are measured apart, because they are different claims:
  neighbours   recall of the 15 nearest neighbours of the data as given
               (2 000 query rows): is the original neighbourhood kept?
  labels       ARI / NMI with the annotation (and with coarse classes), purity:
               agreement with an external label, which is not the density
               structure
  stability    ARI between the partitions of different vertex draws; for UMAP
               also between two seeds of the embedding (computed in 33)
  structure    clusters at the noise floor, at the reference floor and at the
               finest stable threshold; share of triples (two clusters of one
               coarse class, one of another) that the tree merges in that order

A tree of a UMAP embedding describes the embedding: UMAP does not preserve
density, and a better ARI there is not a better estimate of the density tree
of the data.

The data sets were looked at while representations were chosen: they are
development data for any recommendation derived from them.

Accuracy only (cost: 30_hd_cost.py).  Vertex draws: seeds 910-912.

usage: 28_hd_embeddings.py [--tag main] [--jobs 24] [--data ng20 pbmc68k]
"""
import argparse
import time
import warnings
from itertools import combinations
from multiprocessing import Pool

from hd_common import H, K_GRAPH, RAW, ROOT, Rep, dump_json, env_info, noise_floor, save

import numpy as np
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI

from atdc.diagnostics import recommend, stability_path, vertex_labels
from atdc.subsample import SubsampleTree

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main")
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--data", nargs="*", default=["ng20", "pbmc68k"])
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--R", type=int, default=3)
ap.add_argument("--B", type=int, default=10)
ap.add_argument("--only", default="")
args = ap.parse_args()
K = 100
FILES = {"ng20": ("ng20_minilm384.npy", "ng20_labels.npy"), "pbmc68k": ("pbmc68k_pca50.npy", "pbmc68k_labels.npy"),
         "ng20_mpnet": ("ng20_mpnet768.npy", "ng20_labels.npy")}
# coarse classes (index of the fine label -> class)
NG = ["religion", "comp", "comp", "comp", "comp", "comp", "forsale", "rec", "rec", "rec", "rec", "sci", "sci", "sci",
      "sci", "religion", "politics", "politics", "politics", "religion"]
PB = ["myeloid", "B", "progenitor", "T", "T", "T", "T", "NK", "T", "T", "myeloid"]
COARSE = {"ng20": NG, "pbmc68k": PB, "ng20_mpnet": NG}


def load(data):
    fx, fy = FILES[data]
    X = np.load(ROOT / "data" / fx).astype(float)
    y = np.load(ROOT / "data" / fy)
    names = sorted(set(COARSE[data]))
    yc = np.array([names.index(COARSE[data][v]) for v in y])
    return X, y, yc


def rep_list(data, d):
    reps = ["raw"] + (["l2"] if data == "pbmc68k" else [])
    reps += [f"pca{q}" for q in (2, 3, 5, 10, 15, 20, 30, 50) if q < d] + ["pca_mp"]
    reps += [f"pcaw{q}" for q in (5, 10, 20, 50) if q < d] + ["pcaw_mp", "white", "ica5", "ica10"]
    reps += [f"umap_c{c}_n{nn}_d{md}_s{s}" for c in (2, 5, 10) for nn in (15, 30, 100) for md in (0.0, 0.1)
             for s in (0, 1)]
    return reps


def make_rep(X, name):
    if name == "raw":
        return X
    if name == "l2":
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    if name.startswith("umap"):
        import umap
        _, c, nn, md, s = name.split("_")
        return np.asarray(umap.UMAP(n_components=int(c[1:]), n_neighbors=int(nn[1:]), min_dist=float(md[1:]),
                                    random_state=int(s[1:]), n_jobs=1).fit_transform(X), float)
    if name.startswith("ica"):
        return H.least_gaussian(X, int(name[3:]), 0)
    fit = H.pca_fit(X)
    q_mp = max(H.n_components_mp(fit[2], len(X)), 1)
    if name == "white":
        return H.pca(X, X.shape[1], whiten=True, reg=0.1, fit=fit)
    w = name.startswith("pcaw")
    q = q_mp if name.endswith("_mp") else int(name[4 if w else 3:])
    return H.pca(X, q, whiten=w, reg=0.1, fit=fit)


def purity(y, lab):
    tot = 0
    for c in np.unique(lab):
        tot += np.bincount(y[lab == c]).max()
    return tot / len(y)


def triple_order(vt, tau, yc, near):
    """Among triples of clusters with two of one coarse class and one of
    another: share in which the two merge with each other first (chance: 1/3)."""
    vlab, peaks = vt.vertex_labels(tau)
    lab = vlab[near]
    cls = np.array([np.bincount(yc[lab == c]).argmax() if np.any(lab == c) else -1 for c in range(len(peaks))])
    M = vt.tree.merge_heights(peaks)
    if len(peaks) > 60:                                   # too many clusters: the largest 60
        keep = np.argsort(-np.bincount(lab, minlength=len(peaks)))[:60]
    else:
        keep = np.arange(len(peaks))
    good = tot = 0
    for a, b, c in combinations(keep.tolist(), 3):
        for i, j, k in ((a, b, c), (a, c, b), (b, c, a)):
            if cls[i] == cls[j] != cls[k] and cls[i] >= 0 and cls[k] >= 0:
                tot += 1
                good += int(M[i, j] > max(M[i, k], M[j, k]))
    return (good / tot if tot else np.nan), tot


def task(job):
    data, name = job
    X, y, yc = load(data)
    n = len(X)
    t0 = time.perf_counter()
    try:
        R = np.ascontiguousarray(make_rep(X, name))
    except Exception as e:
        return [dict(data=data, rep=name, error=repr(e)[:300])], None
    t_rep = time.perf_counter() - t0
    d = R.shape[1]
    be = "kdtree" if d <= 15 else "brute"
    # neighbours of the data as given, for 2 000 query rows
    q = np.random.default_rng(909).choice(n, 2000, replace=False)
    ref = H.knn(X[q], X, 15, exclude=q)[1]
    rec = H.neighbour_recall(H.knn(R[q], R, 15, exclude=q)[1], ref, 15)
    floor = noise_floor(K)
    rows, labs = [], []
    for r in range(args.R):
        idx = H.draw_vertices(n, args.m, [910, r])
        rp = Rep(R, idx, K_max=K, k_max=K_GRAPH)
        vt = rp.tree(K, "auto")
        vl, pk = vt.vertex_labels(floor)
        lab = vl[rp.nearest]
        labs.append(lab)
        path = [(tau, vt.vertex_labels(tau)[0][rp.nearest]) for tau in np.geomspace(floor / 2, 16.0, 16)]
        best = max(path, key=lambda p: ARI(y, p[1]))
        to, nt = triple_order(vt, floor, yc, rp.nearest)
        row = dict(data=data, rep=name, draw=r, n=n, d=d, d_hat=rp.d_hat, t_rep=t_rep, t_fit=rp.time, recall15=rec,
                   k=len(pk), ari=ARI(y, lab), nmi=NMI(y, lab), ari_coarse=ARI(yc, lab), purity=purity(y, lab),
                   purity_coarse=purity(yc, lab), triple_order=to, n_triples=nt,
                   best_ari=ARI(y, best[1]), best_tau=float(best[0]), best_k=int(best[1].max() + 1),
                   top_prom=" ".join(f"{v:.2f}" for v in np.sort(vt.tree.persistence)[::-1][:25]))
        if r == 0:
            def fit_fn(X0, b):
                return SubsampleTree(X0, m=args.m, K=K, seed=[910, 100 + b], dim=rp.d_hat, backend=be).tree.persistence
            refp = H.reference_prominence(R, fit_fn, B=10, seed=[910, 7])
            tau_r = max(floor, float(refp.max()))
            vlr, pkr = vt.vertex_labels(tau_r)
            tor, _ = triple_order(vt, tau_r, yc, rp.nearest)
            row.update(tau_reference=tau_r, k_reference=len(pkr), ari_reference=ARI(y, vlr[rp.nearest]),
                       ari_coarse_reference=ARI(yc, vlr[rp.nearest]), triple_order_reference=tor)
            fit, tab = stability_path(R, K=K, m=args.m, B=args.B, seed=[910, 0], backend=be)
            near = fit.nearest()
            st0 = min(tab, key=lambda t: abs(t["tau"] - floor))["stability"]
            rc = recommend(tab, K)
            row.update(stability_at_floor=st0)
            if rc:
                ls = vertex_labels(fit.tree, rc[0]["tau"])[near]
                row.update(tau_stable=rc[0]["tau"], k_stable=rc[0]["n_clusters"], ari_stable=ARI(y, ls),
                           ari_coarse_stable=ARI(yc, ls), stability_stable=rc[0]["stability"])
            else:
                row.update(tau_stable=np.nan, k_stable=1, ari_stable=0.0, ari_coarse_stable=0.0)
            row.update(stab_tau=" ".join(f"{t['tau']:.3f}" for t in tab),
                       stab_stability=" ".join(f"{t['stability']:.3f}" for t in tab),
                       stab_n=" ".join(str(t["n_clusters"]) for t in tab))
        rows.append(row)
    st = float(np.mean([ARI(a, b) for a, b in combinations(labs, 2)]))
    for row in rows:
        row["stability_draws"] = st
    return rows, (f"{data}|{name}", labs[0].astype(np.int32))


if __name__ == "__main__":
    jobs = []
    for data in args.data:
        d = np.load(ROOT / "data" / FILES[data][0], mmap_mode="r").shape[1]
        jobs += [(data, r) for r in rep_list(data, d) if args.only in r]
    jobs.sort(key=lambda j: (not j[1].startswith("umap"), j[0] != "pbmc68k"))       # the slow ones first
    rows, labels = [], {}
    with Pool(args.jobs) as pool:
        for i, (r, lab) in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if lab is not None:
                labels[lab[0]] = lab[1]
            print(i + 1, "/", len(jobs), r[0]["data"], r[0]["rep"], flush=True)
            save(sorted(rows, key=lambda q: (q["data"], q["rep"], q.get("draw", 0))), f"28_hd_embeddings_{args.tag}")
    np.savez_compressed(RAW / f"28_hd_embeddings_{args.tag}_labels.npz", **labels)
    # cosine and Euclidean neighbours of unit vectors: the same order (stated in the docstring)
    X = load("ng20")[0][:3000]
    eu = H.knn(X[:200], X, 16)[1]
    co = np.argsort(-(X[:200] @ X.T), axis=1)[:, :16]
    dump_json({"args": vars(args), "env": env_info(), "K": K,
               "cosine_equals_euclid_on_unit_vectors": bool(np.mean(eu == co) > 0.999)},
              RAW / f"28_hd_embeddings_{args.tag}.json")
