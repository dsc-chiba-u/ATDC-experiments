"""Helpers of the high-dimension study (benchmarks 25-33)."""
from __future__ import annotations

import time

# common sets the thread limits (one thread per process); it has to come before numpy
from common import D, RAW, ROOT, compute_truth, dump_json, env_info, save  # noqa: F401, I001

import numpy as np
from atdc import highdim as H
from atdc.diagnostics import noise_floor
from atdc.metrics import evaluate, evaluate_plus
from atdc.subsample import intrinsic_dim_mle, nearest_vertex
from atdc.truth_gmm import TruthGMM

TAU_REF = 0.5                       # the true partition: true tree pruned at 0.5 (as in Phase A)
TAUS = [0.1, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.7, 8.0, 11.3, 16.0]
K_GRAPH = 10


def make_data(spec, n, seed):
    """spec: dict with ``family`` in type1 / type2 / cube / blobs and its arguments."""
    s = dict(spec)
    fam = s.pop("family")
    if fam == "type1":
        return H.type1(s.pop("core"), s.pop("D"), n, seed, **s)
    if fam == "type2":
        if "omega" in s:
            s["omega"] = tuple(s["omega"])
        return H.type2(s.pop("core"), s.pop("J"), n, seed, **s)
    if fam == "cube":
        return H.cube(s.pop("k"), n, seed, **s)
    if fam == "blobs":                # Phase A: five Gaussians of unequal scale filling D dimensions
        dist = D.make(f"blobs5_d{s['D']}")
        X = dist.sample(n, np.random.default_rng(1000 + int(seed)))
        return H.HDData(dist.name, "III", X, X, dist, dist.logpdf(X), dict(D=s["D"], unit=1.0))
    raise ValueError(fam)


def make_truth(data):
    if data.kind == "III":
        return TruthGMM(data.core, data.Z)
    return compute_truth(data.core, data.Z)


def spec_tag(spec):
    return "|".join(f"{k}={v}" for k, v in spec.items())


class Rep:
    """Neighbour arrays of one representation R for one vertex draw: distances
    from the vertices to their K_max nearest data rows, the k_max nearest
    vertices of every vertex, and the nearest vertex of every data row."""

    def __init__(self, R, idx, K_max=100, k_max=10, label=True):
        t0 = time.perf_counter()
        self.R = np.ascontiguousarray(R, dtype=float)
        self.n, self.d = self.R.shape
        self.idx = idx
        self.dist, self.ind = H.knn(self.R[idx], self.R, K_max, exclude=idx)
        self.vdist, self.vind = H.vertex_knn(self.R[idx], k_max)
        self.d_hat = intrinsic_dim_mle(self.dist[:, :min(K_max, 100)])
        self.nearest = nearest_vertex(self.R, self.R[idx], H.backend_for(self.d)) if label else None
        self.time = time.perf_counter() - t0

    def f(self, K=100, dim="auto"):
        dd = self.d_hat if dim == "auto" else (self.d if dim is None else dim)
        return H.density_knn(self.dist, K, self.n, dd)

    def tree(self, K=100, dim="auto", k_graph=K_GRAPH):
        return H.VTree(self.f(K, dim), H.graph_knn(self.vind, k_graph), self.idx, self.nearest)


def score(vt, truth, L, K=100, taus=TAUS, tau0=None, extra_taus=None, prefix="", keep_path=False, data=None):
    """The measurements used throughout.

    At ``tau0`` (default: the noise floor of K): the Phase A metrics, the
    vertex-level ARI (no map from data rows to vertices involved) and the
    error of the saddle depths.  ``extra_taus`` (name -> threshold) adds the
    number of clusters and the ARI at other thresholds.  Over the path: the
    best ARI in hindsight (an upper bound, never a result of the method).
    Independent of any threshold: the prominence split.  With ``data``: the
    distance of the estimated peaks from the true modes in the signal
    coordinates and the true log-density lost there (metrics.evaluate_plus).
    """
    tau0 = noise_floor(K) if tau0 is None else tau0
    Lv = L[vt.idx]
    est = vt.estimate(tau0)
    out = {"tau0": tau0}
    if vt.nearest is not None:
        ev = evaluate(est, truth, TAU_REF) if data is None else evaluate_plus(est, truth, TAU_REF, data.core, data.Z)
        for k in ("n_true", "n_est", "fp", "fn", "f1", "exact", "ari", "nmi", "triplet_recall", "loc_err",
                  "top_deficit"):
            if k in ev:
                out[k] = ev[k]
    else:
        out["n_est"] = len(est.peak_idx)
    vlab, _ = vt.vertex_labels(tau0)
    out["ari_vertex"] = float(H.adjusted_rand_score(Lv, vlab))
    for name, tau in (extra_taus or {}).items():
        vl, pk = vt.vertex_labels(tau)
        out[f"n_est_{name}"] = len(pk)
        out[f"ari_vertex_{name}"] = float(H.adjusted_rand_score(Lv, vl))
        if vt.nearest is not None:
            out[f"ari_{name}"] = float(H.adjusted_rand_score(L, vl[vt.nearest]))
    path = H.path_scores(vt, Lv, taus, L)
    best = max(path, key=lambda r: r["ari_vertex"])
    out.update(best_tau=best["tau"], best_ari_vertex=best["ari_vertex"], best_n_est=best["n_est"])
    if "ari" in best:
        b2 = max(path, key=lambda r: r["ari"])
        out.update(best_ari=b2["ari"], best_ari_tau=b2["tau"])
    if keep_path:
        out["path_n_est"] = " ".join(str(r["n_est"]) for r in path)
        out["path_ari_vertex"] = " ".join(f"{r['ari_vertex']:.3f}" for r in path)
    out.update(H.prominence_split(vt, Lv))
    de = H.depth_errors(est, truth, TAU_REF)
    out.update(depth_bias=float(np.mean(de)) if de.size else np.nan,
               depth_mae=float(np.mean(np.abs(de))) if de.size else np.nan)
    return {prefix + k: v for k, v in out.items()}
