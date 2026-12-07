"""High-dimension study (after Phase A): what fails first, and what repairs it.

Study code, not package code.  It provides

* data whose signal coordinates are known:
    type1   a 2-D density plus noise coordinates that are independent of it
            (isotropic or with a few strong correlated factors, optionally
            rotated so that no observed column is a signal column);
    type2   the same 2-D density on a flat sheet that is rolled up
            isometrically in D dimensions, plus noise normal to the sheet;
    cube    2^k unit Gaussians on the corners of a k-cube: the structure
            itself fills k dimensions;
* representations (PCA, regularised whitening, column standardisation, random
  projection, least-Gaussian directions);
* the tree with its three ingredients exchangeable: vertex values, vertex
  graph, and the map from data points to vertices;
* measurements that do not depend on the unit of the vertex values.

Nothing here is a new method: the graph and density variants are the ones of
the literature named next to them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from . import datasets as D
from .core import TreeEstimate, knn_graph_edges
from .density import knn_log_density, log_unit_ball_volume
from .mergetree import merge_tree, unique_undirected_edges
from .subsample import _BLOCK, _brute_knn, _exact_radius, intrinsic_dim_mle, nearest_vertex

# Scale of one cluster in the signal coordinates (standard deviation across
# the thin direction); noise levels are given in this unit.
UNIT = {"gauss3": 1.0, "hier": 1.0, "hetero": 1.0, "moons": 0.12, "circles": 0.07, "gauss3_close": 1.0,
        "unimodal": 1.0}


# ----------------------------------------------------------------------- data

@dataclass
class HDData:
    name: str
    kind: str                 # "I", "II", "III"
    X: np.ndarray             # observed, (n, D)
    Z: np.ndarray             # signal coordinates, (n, c); the oracle representation
    core: object              # density of Z; the truth is its tree
    logp: np.ndarray | None   # true log-density of X in D dimensions, up to a constant
    info: dict = field(default_factory=dict)


def _factor_loadings(N, sds, rng):
    """N x len(sds) matrix with orthogonal columns of length sds."""
    q, _ = np.linalg.qr(rng.normal(size=(N, len(sds))))
    return q * np.asarray(sds, float)[None, :]


def type1(core_name, D_total, n, seed, sigma=1.0, noise="iso", rotate=False, factors=(4.0, 3.0, 2.0)):
    """2-D ``core_name`` plus D_total - 2 noise coordinates independent of it.

    noise = "iso":     N(0, (sigma * unit)^2) in every noise coordinate;
    noise = "factor":  the same plus len(factors) common factors with standard
                       deviations factors * unit spread over all noise
                       coordinates (a few strong directions that carry no
                       cluster structure);
    rotate:            multiply by a random orthogonal matrix, so that the
                       signal is spread over all observed columns.
    The density of X is core(z) * noise(e): the tree of the D-dimensional
    density is the tree of the core density, with the same prominences.
    """
    core = D.make(core_name)
    u = UNIT[core_name]
    rng = np.random.default_rng([int(seed), 0x41, D_total])
    Z = core.sample(n, np.random.default_rng(1000 + int(seed)))     # as the Phase A scripts
    c = Z.shape[1]
    N = D_total - c
    info = dict(core=core_name, D=D_total, sigma=sigma, noise=noise, rotate=bool(rotate), unit=u)
    if N <= 0:
        return HDData(f"{core_name}_D{D_total}", "I", Z.copy(), Z, core, core.logpdf(Z), info)
    E = rng.normal(size=(n, N)) * (sigma * u)
    cov = np.eye(N) * (sigma * u) ** 2
    if noise == "factor":
        nf = min(len(factors), N)
        B = _factor_loadings(N, np.asarray(factors[:nf]) * u, rng)
        E = E + rng.normal(size=(n, nf)) @ B.T
        cov = cov + B @ B.T
    elif noise != "iso":
        raise ValueError(noise)
    L = np.linalg.cholesky(cov)
    y = np.linalg.solve(L, E.T)
    logp = core.logpdf(Z) - 0.5 * np.einsum("ij,ij->j", y, y)       # constant dropped
    X = np.concatenate([Z, E], axis=1)
    P = np.eye(D_total)[:, :c]
    if rotate:
        Q, _ = np.linalg.qr(rng.normal(size=(D_total, D_total)))
        X = X @ Q
        P = Q[:c, :].T                                             # X @ P = Z
    info.update(P=P, noise_eigs=np.sort(np.linalg.eigvalsh(cov))[::-1][:5].tolist())
    tag = f"{core_name}_D{D_total}_{noise}{sigma:g}" + ("_rot" if rotate else "")
    return HDData(tag, "I", X, Z, core, logp, info)


def _unit_speed_curve(t, omegas):
    """Unit-speed curve in 2 * len(omegas) dimensions and its derivative.

    gamma(t) = (a / w_j) (cos w_j t, sin w_j t) in plane j, a = 1 / sqrt(J):
    |gamma'| = 1 everywhere, curvature sqrt(mean w_j^2).
    """
    w = np.asarray(omegas, float)
    a = 1.0 / np.sqrt(len(w))
    ph = t[:, None] * w[None, :]
    g = np.concatenate([a / w * np.cos(ph), a / w * np.sin(ph)], axis=1)
    dg = np.concatenate([-a * np.sin(ph), a * np.cos(ph)], axis=1)
    return g, dg


def type2(core_name, J, n, seed, eps=0.0, omega=(0.25, 0.45)):
    """``core_name`` (2-D) on a flat sheet rolled up isometrically in 4 J dims.

    phi(z) = (gamma_1(z_1), gamma_2(z_2)) with unit-speed curves that wind
    through J planes each (frequencies spread over ``omega`` per unit, radius
    of curvature about 1 / rms(omega) units): the map preserves lengths along
    the sheet, so the density of the data with respect to the area of the
    sheet is the core density.  ``eps`` adds N(0, (eps * unit)^2) noise in the
    D - 2 directions normal to the sheet.
    """
    core = D.make(core_name)
    u = UNIT[core_name]
    rng = np.random.default_rng([int(seed), 0x42, J])
    Z = core.sample(n, np.random.default_rng(1000 + int(seed)))
    lo, hi = omega
    w1 = np.linspace(lo, hi, J) / u if J > 1 else np.array([0.5 * (lo + hi) / u])
    w2 = (np.linspace(lo, hi, J)[::-1] * 1.07) / u if J > 1 else np.array([0.5 * (lo + hi) * 1.07 / u])
    zc = Z - Z.mean(0)
    g1, d1 = _unit_speed_curve(zc[:, 0], w1)
    g2, d2 = _unit_speed_curve(zc[:, 1], w2)
    X = np.concatenate([g1, g2], axis=1)
    Dt = X.shape[1]
    logp = core.logpdf(Z)
    if eps > 0:
        xi = rng.normal(size=(n, Dt)) * (eps * u)
        t1 = np.einsum("ij,ij->i", xi[:, :2 * J], d1)              # tangent components
        t2 = np.einsum("ij,ij->i", xi[:, 2 * J:], d2)
        xi[:, :2 * J] -= t1[:, None] * d1
        xi[:, 2 * J:] -= t2[:, None] * d2
        X = X + xi
        logp = logp - 0.5 * np.einsum("ij,ij->i", xi, xi) / (eps * u) ** 2
    info = dict(core=core_name, D=Dt, J=J, eps=eps, unit=u,
                curvature_radius=float(1.0 / np.sqrt(np.mean(w1 ** 2))))
    tight = "" if tuple(omega) == (0.25, 0.45) else f"_w{omega[0]:g}-{omega[1]:g}"
    return HDData(f"{core_name}_sheet{Dt}_eps{eps:g}{tight}", "II", X, Z, core, logp, info)


def cube(k, n, seed, sep=5.0, extra=0):
    """2^k unit Gaussians on the corners of a cube of side ``sep`` (plus
    ``extra`` pure noise coordinates): every one of the k coordinates carries
    structure.  Truth: ``truth_gmm.TruthGMM(data.core, data.Z)``."""
    corners = ((np.arange(2 ** k)[:, None] >> np.arange(k)[None, :]) & 1) * sep
    core = D.GMM(corners, 1.0, np.ones(2 ** k), name=f"cube{k}")
    Z = core.sample(n, np.random.default_rng(1000 + int(seed)))
    X, logp = Z, core.logpdf(Z)
    if extra:
        E = np.random.default_rng([int(seed), 0x43, extra]).normal(size=(n, extra))
        X = np.concatenate([Z, E], axis=1)
        logp = logp - 0.5 * np.einsum("ij,ij->i", E, E)
    return HDData(f"cube{k}" + (f"_noise{extra}" if extra else ""), "III", X, Z, core, logp,
                  dict(k=k, sep=sep, D=X.shape[1], unit=1.0))


# -------------------------------------------------------------- representations

def pca_fit(X):
    """Centre, singular value decomposition; returns (mean, components, eigenvalues)."""
    mu = X.mean(0)
    _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, vt, s ** 2 / (len(X) - 1)


def pca(X, q, whiten=False, reg=0.0, fit=None):
    """First q principal component scores.  whiten: every score is divided by
    sqrt(eigenvalue + reg * mean of the retained eigenvalues)."""
    mu, vt, ev = fit if fit is not None else pca_fit(X)
    S = (X - mu) @ vt[:q].T
    if whiten:
        S = S / np.sqrt(ev[:q] + reg * ev[:q].mean())[None, :]
    return S


def n_components_mp(ev, n, factor=1.0):
    """Number of eigenvalues above the Marchenko-Pastur edge of the bulk: the
    noise variance is taken as the median eigenvalue (assumes that most
    directions are noise of one common variance)."""
    ev = np.asarray(ev, float)
    edge = np.median(ev) * (1.0 + np.sqrt(len(ev) / n)) ** 2 * factor
    return int(np.sum(ev > edge))


def pca_auto(X, d_hat, d_max=5.0, fit=None):
    """The reduction rule evaluated in the study: leave the data alone when
    the intrinsic-dimension estimate of the raw fit is at most ``d_max`` (the
    tree is reliable there, Phase A section 2) or when no eigenvalue stands
    above the bulk; otherwise keep the components above the Marchenko-Pastur
    edge.  Returns (array, info)."""
    fit = fit if fit is not None else pca_fit(X)
    q = n_components_mp(fit[2], len(X))
    if d_hat <= d_max or q == 0 or q >= X.shape[1]:
        return X, dict(q=X.shape[1], q_mp=q, reduced=False)
    return pca(X, q, fit=fit), dict(q=q, q_mp=q, reduced=True)


def standardize(X):
    s = X.std(0)
    return (X - X.mean(0)) / np.where(s > 0, s, 1.0)


def random_projection(X, q, seed):
    R = np.random.default_rng([int(seed), 0x52]).normal(size=(X.shape[1], q))
    Q, _ = np.linalg.qr(R)
    return X @ Q


def least_gaussian(X, q, seed=0, max_dim=50):
    """FastICA on the whitened data (at most ``max_dim`` leading components),
    then the q components whose kurtosis is furthest from the Gaussian value:
    the classical projection-pursuit idea that cluster structure shows as
    non-Gaussian directions (Friedman & Tukey 1974; Pena & Prieto 2001)."""
    from scipy.stats import kurtosis
    from sklearn.decomposition import FastICA
    d = min(X.shape[1], max_dim)
    ica = FastICA(n_components=d, whiten="unit-variance", random_state=int(seed), max_iter=500, tol=1e-3)
    S = ica.fit_transform(X)
    k = kurtosis(S, axis=0)
    keep = np.argsort(-np.abs(k))[:q]
    return S[:, keep]


def _ica_kurtosis(X, seed, max_dim):
    from scipy.stats import kurtosis
    from sklearn.decomposition import FastICA
    d = min(X.shape[1], max_dim)
    S = FastICA(n_components=d, whiten="unit-variance", random_state=int(seed), max_iter=500, tol=1e-3).fit_transform(X)
    return S, kurtosis(S, axis=0)


def least_gaussian_auto(X, seed=0, B=3, max_dim=50):
    """As ``least_gaussian`` with the number of directions decided by the
    data: the components whose |excess kurtosis| exceeds the largest value
    that the same search finds on B samples of ONE Gaussian with the
    covariance of X (same n).  The search over directions inflates the
    kurtosis of pure noise, and more so in higher dimension; a fixed number of
    standard errors (5 sqrt(24 / n), the first version of this rule) let
    noise directions in from D = 20 on the development seeds.  No component
    above the reference, or all of them: the data are returned unchanged.
    Returns (array, info)."""
    S, k = _ica_kurtosis(X, seed, max_dim)
    n, d = X.shape
    w, v = np.linalg.eigh(np.cov(X, rowvar=False).reshape(d, d))
    A = v * np.sqrt(np.maximum(w, 0.0))[None, :]
    null = 0.0
    for b in range(B):
        rng = np.random.default_rng([int(seed), 0x4B55, b])
        null = max(null, float(np.abs(_ica_kurtosis(rng.normal(size=(n, d)) @ A.T, seed, max_dim)[1]).max()))
    keep = np.flatnonzero(np.abs(k) > null)
    info = dict(q=len(keep), kurt_null=null, kurt_top=" ".join(f"{u:.2f}" for u in k[np.argsort(-np.abs(k))[:6]]))
    if len(keep) == 0 or len(keep) == X.shape[1]:
        return X, dict(info, reduced=False)
    return S[:, keep[np.argsort(-np.abs(k[keep]))]], dict(info, reduced=True)


# ------------------------------------------------------------------ neighbours

KD_MAX_DIM = 6        # kd-tree up to here, matrix search above (same neighbours; the tree is slower from d = 8)


def backend_for(d):
    return "kdtree" if d <= KD_MAX_DIM else "brute"


def knn(Q, X, k, exclude=None):
    """Exact (dist, ind) of the k nearest rows of X for the rows of Q."""
    if X.shape[1] <= KD_MAX_DIM:
        if exclude is None:
            return cKDTree(X).query(Q, k)
        d, i = cKDTree(X).query(Q, k + 1)
        keep = i != np.asarray(exclude)[:, None]     # drop the query's own row
        keep[keep.all(axis=1), -1] = False           # (not returned among duplicates: drop the last)
        return d[keep].reshape(len(Q), k), i[keep].reshape(len(Q), k)
    d, i = _brute_knn(Q, X, k, exclude=exclude)
    return _exact_radius(X, np.asarray(Q), i), i


def vertex_knn(V, k):
    """(dist, ind) among the vertices themselves, self excluded, sorted."""
    return knn(V, V, k, exclude=np.arange(len(V)))


# ---------------------------------------------------------------------- graphs

def graph_knn(ind, k):
    """Undirected kNN graph (an edge when either end lists the other): the
    graph of the reference estimator."""
    m = len(ind)
    return unique_undirected_edges(np.repeat(np.arange(m), k), ind[:, :k].ravel())


def graph_mutual(ind, k):
    """Mutual kNN graph: an edge only when each end lists the other
    (Brito et al. 1997; Maier, Hein & von Luxburg 2009)."""
    m = len(ind)
    src = np.repeat(np.arange(m), k); dst = ind[:, :k].ravel()
    key = src * m + dst
    both = np.isin(key, dst * m + src)
    return unique_undirected_edges(src[both], dst[both])


def graph_snn(ind, k, k_keep):
    """Shared-nearest-neighbour graph (Jarvis & Patrick 1973; Ertoz, Steinbach
    & Kumar 2003): candidate edges are the kNN pairs, their similarity is the
    number of common entries in the two k-neighbour lists (each list including
    its owner), and every vertex keeps its ``k_keep`` most similar candidates
    (ties by distance rank)."""
    m = len(ind)
    full = np.concatenate([np.arange(m)[:, None], ind[:, :k]], axis=1)
    member = np.zeros((m, m), dtype=bool) if m <= 20000 else None
    if member is None:
        raise ValueError("graph_snn: too many vertices")
    member[np.repeat(np.arange(m), k + 1), full.ravel()] = True
    src = np.repeat(np.arange(m), k); dst = ind[:, :k].ravel()
    shared = np.empty(len(src), dtype=np.int32)
    step = 200_000
    for s in range(0, len(src), step):
        shared[s:s + step] = np.sum(member[src[s:s + step]] & member[dst[s:s + step]], axis=1)
    shared = shared.reshape(m, k).astype(float) - 1e-6 * np.arange(k)[None, :]
    top = np.argsort(-shared, axis=1)[:, :k_keep]
    return unique_undirected_edges(np.repeat(np.arange(m), k_keep), np.take_along_axis(ind[:, :k], top, axis=1).ravel())


def graph_local_scaling(dist, ind, k, k_keep, k_scale=7):
    """kNN graph under the locally scaled distance d(u, v)^2 / (s_u s_v), s =
    distance to the k_scale-th neighbour (Zelnik-Manor & Perona 2004; used
    against hubs by Schnitzer et al. 2012): candidates are the k nearest
    neighbours, every vertex keeps the k_keep closest under the scaled distance."""
    m = len(ind)
    s = dist[:, k_scale - 1]
    scaled = dist[:, :k] ** 2 / (s[:, None] * s[ind[:, :k]])
    top = np.argsort(scaled, axis=1)[:, :k_keep]
    return unique_undirected_edges(np.repeat(np.arange(m), k_keep), np.take_along_axis(ind[:, :k], top, axis=1).ravel())


def graph_capped(dist, ind, k, quantile=0.9):
    """kNN graph without its longest edges (longer than the given quantile of
    the k-th neighbour distances)."""
    m = len(ind)
    cap = np.quantile(dist[:, k - 1], quantile)
    keep = (dist[:, :k] <= cap).ravel()
    return unique_undirected_edges(np.repeat(np.arange(m), k)[keep], ind[:, :k].ravel()[keep])


def n_components(m, edges):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(m, m))
    nc, lab = connected_components(a, directed=False)
    return nc, int(np.bincount(lab).max())


def graph_stats(m, edges, true_vlab=None, Zv=None, ind_ref=None, ind=None):
    """Size, connectivity and hubness of a vertex graph; with the true vertex
    labels the share of edges that join two true clusters; with signal
    coordinates the length of the edges there."""
    deg = np.bincount(edges.ravel(), minlength=m)
    nc, giant = n_components(m, edges)
    out = dict(n_edges=len(edges), mean_degree=float(deg.mean()), max_degree=int(deg.max()),
               isolated=int(np.sum(deg == 0)), n_components=nc, giant=giant / m)
    if true_vlab is not None:
        out["cross_edges"] = float(np.mean(true_vlab[edges[:, 0]] != true_vlab[edges[:, 1]]))
    if Zv is not None:
        out["edge_len_signal"] = float(np.median(np.linalg.norm(Zv[edges[:, 0]] - Zv[edges[:, 1]], axis=1)))
    return out


def in_degree_skew(ind, k):
    """Skewness of the number of times a vertex appears in the k-neighbour
    lists of the others (the hubness measure of Radovanovic et al. 2010)."""
    from scipy.stats import skew
    return float(skew(np.bincount(ind[:, :k].ravel(), minlength=len(ind))))


def neighbour_recall(ind_a, ind_b, k):
    """Mean share of the k nearest neighbours under b that are among the k
    nearest under a (rows aligned)."""
    hit = 0
    for a, b in zip(ind_a[:, :k], ind_b[:, :k]):
        hit += len(np.intersect1d(a, b, assume_unique=True))
    return hit / (len(ind_a) * k)


# ------------------------------------------------------------------- densities

def density_knn(dist, K, n, dim):
    """log p = psi(K) - log n - log V_dim - dim log r_K   (the reference)."""
    return knn_log_density(dist[:, K - 1], K, n, dim)


def density_dtm(dist, K, n, dim):
    """Distance to measure: the root mean square of the K neighbour distances
    in place of the K-th (Chazal et al. 2011; GUDHI's default for ToMATo).
    The constant is that of the kNN estimate; only differences matter."""
    r = np.sqrt(np.mean(dist[:, :K] ** 2, axis=1))
    return knn_log_density(r, K, n, dim)


def density_meanlog(dist, K, n, dim):
    """Uses all K distances: -dim * mean_j log r_j (geometric mean radius)."""
    with np.errstate(divide="ignore"):
        lr = np.log(dist[:, :K])
    return digamma(K) - np.log(n) - log_unit_ball_volume(dim) - dim * np.mean(lr, axis=1)


def local_dim(dist, K):
    """Levina-Bickel estimate per point from its own K distances."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(dist[:, K - 1:K] / dist[:, :K - 1])
    s = np.where(np.isfinite(lr), lr, 0.0).sum(axis=1) / (K - 2)   # unbiased version (MacKay & Ghahramani)
    return 1.0 / np.maximum(s, 1e-12)


def density_local_dim(dist, K, n, smooth_ind=None):
    """kNN log-density with the dimension estimated at every point.  Values at
    points with different dimension are densities with respect to different
    measures and are NOT comparable; the function exists to measure what
    happens when they are compared anyway."""
    d_i = local_dim(dist, K)
    if smooth_ind is not None:                       # average over the graph neighbours
        d_i = np.mean(np.concatenate([d_i[:, None], d_i[smooth_ind]], axis=1), axis=1)
    lv = 0.5 * d_i * np.log(np.pi) - gammaln(0.5 * d_i + 1.0)
    return digamma(K) - np.log(n) - lv - d_i * np.log(dist[:, K - 1]), d_i


def density_kde(dist, K, n, dim, h):
    """Gaussian kernel estimate with one bandwidth h, summed over the K
    nearest neighbours (the kernel beyond them is neglected)."""
    from scipy.special import logsumexp
    return logsumexp(-0.5 * (dist[:, :K] / h) ** 2, axis=1) - np.log(n) - 0.5 * dim * np.log(2 * np.pi * h * h)


# ------------------------------------------------------------------------ tree

class VTree:
    """Merge tree of vertex values on a vertex graph, with the map from data
    rows to vertices kept separate (so that each of the three can be replaced)."""

    def __init__(self, f, edges, idx, nearest=None, w=None):
        self.f = np.asarray(f, float)
        self.edges = edges
        self.idx = np.asarray(idx, dtype=np.int64)
        self.nearest = nearest                       # data row -> vertex position, or None
        self.tree = merge_tree(self.f, edges, w)

    def vertex_labels(self, tau):
        peaks = self.tree.peaks(tau)
        pos = -np.ones(self.tree.n, dtype=np.int64)
        pos[peaks] = np.arange(len(peaks))
        return pos[self.tree.labels(tau)], peaks

    def n_clusters(self, tau):
        return int(np.sum(self.tree.persistence >= tau)) + len(self.tree.roots)

    def estimate(self, tau, method="vtree") -> TreeEstimate:
        """Labels are those of the vertices' data rows when no map to the data
        is given (``labels`` then has one entry per vertex)."""
        vlab, peaks = self.vertex_labels(tau)
        death = self.tree.death_level()
        labels = vlab if self.nearest is None else vlab[self.nearest]
        return TreeEstimate(method=method, peak_idx=self.idx[peaks], peak_h=self.f[peaks],
                            peak_pers=self.f[peaks] - death[peaks], M=self.tree.merge_heights(peaks), labels=labels)


def prominence_split(vt: VTree, true_vlab):
    """Prominences of the tree split by the truth, independent of any threshold.

    The representative of a true cluster is the highest vertex inside it.  A
    threshold recovers exactly the true clusters when every representative
    that is not a root has prominence above it and every other peak below it.
    Returned (in the unit of the vertex values):
      prom_true_min   smallest prominence among the representatives
                      (inf when every representative is a root of its own
                      graph component)
      prom_spur_max   largest finite prominence among all other peaks
      n_roots         graph components (each one is a cluster at any threshold)
      roots_spur      roots that are not a representative (they cannot be
                      removed by a threshold)
      separable       prom_true_min > prom_spur_max and roots_spur == 0 and
                      every true cluster has a peak
    """
    t = vt.tree
    f = vt.f
    reps = []
    for a in np.unique(true_vlab[true_vlab >= 0]):
        members = np.flatnonzero(true_vlab == a)
        reps.append(int(members[np.argmax(f[members])]))
    reps = np.array(reps, dtype=np.int64)
    pers = np.full(t.n, np.nan)                      # nan: not a peak of the unpruned tree
    pers[t.dying] = t.persistence
    pers[t.roots] = np.inf
    # a vertex that never appears as dying or root is not a local maximum of
    # the field: merge_tree lists every vertex as a component, so vertices that
    # die at their own level have persistence 0
    rep_p = pers[reps]
    other = np.ones(t.n, dtype=bool); other[reps] = False
    op = pers[other]
    roots_spur = int(np.sum(np.isinf(op)))
    fin = op[np.isfinite(op)]
    spur_max = float(fin.max()) if fin.size else 0.0
    true_min = float(np.min(rep_p)) if len(rep_p) else np.nan
    return dict(prom_true_min=true_min, prom_spur_max=spur_max, n_roots=len(t.roots), roots_spur=roots_spur,
                separable=float(true_min > spur_max and roots_spur == 0),
                prom_true=" ".join(f"{v:.3f}" for v in np.sort(rep_p)[::-1]),
                prom_spur_top=" ".join(f"{v:.3f}" for v in np.sort(fin)[::-1][:8]))


def path_scores(vt: VTree, true_vlab, taus, true_lab=None):
    """Per threshold: clusters, vertex-level ARI and (with a map to the data)
    data-level ARI against the true partition."""
    rows = []
    for tau in taus:
        vlab, peaks = vt.vertex_labels(tau)
        r = dict(tau=float(tau), n_est=len(peaks), ari_vertex=float(adjusted_rand_score(true_vlab, vlab)))
        if true_lab is not None and vt.nearest is not None:
            r["ari"] = float(adjusted_rand_score(true_lab, vlab[vt.nearest]))
        rows.append(r)
    return rows


def depth_errors(est: TreeEstimate, truth, tau_ref, scale=1.0):
    """Error of the saddle DEPTH below the lower of two matched peaks,
    estimate minus truth, for all pairs of true clusters that are both found
    (no additive constant involved).  ``scale`` converts the estimate's unit."""
    p_true, h_true, _ = truth.modes(tau_ref)
    L = truth.labels(tau_ref)
    M_true = truth.merge_matrix(tau_ref)
    where = L[est.peak_idx]
    match = {}
    for a in range(len(p_true)):
        c = np.flatnonzero(where == a)
        if c.size:
            match[a] = int(c[np.argmax(est.peak_h[c])])
    errs = []
    det = sorted(match)
    for i, a in enumerate(det):
        for b in det[i + 1:]:
            if not np.isfinite(M_true[a, b]):
                continue
            dt = min(h_true[a], h_true[b]) - M_true[a, b]
            de = (min(est.peak_h[match[a]], est.peak_h[match[b]]) - est.M[match[a], match[b]]) * scale
            if np.isfinite(de):
                errs.append(de - dt)
    return np.array(errs)


def density_agreement(f, logp, core_logp=None, groups=None):
    """Spearman correlation of vertex values with the true log-density (and
    with the log-density of the signal coordinates); slope of the least-squares
    line of f on the truth (1 = same dynamic range)."""
    ok = np.isfinite(f) & np.isfinite(logp)
    out = dict(rho_full=float(spearmanr(f[ok], logp[ok])[0]),
               slope_full=float(np.polyfit(logp[ok], f[ok], 1)[0]),
               resid_sd=float(np.std(f[ok] - np.polyval(np.polyfit(logp[ok], f[ok], 1), logp[ok]))))
    if core_logp is not None:
        out["rho_core"] = float(spearmanr(f[ok], core_logp[ok])[0])
    return out


def contrast(X, idx, r_K, seed=0, n_ref=2000):
    """Distance concentration: median distance from a vertex to a random data
    point divided by its K-th neighbour distance (large in low dimension,
    towards 1 when distances concentrate)."""
    rng = np.random.default_rng([int(seed), 0x44])
    j = rng.choice(len(X), size=min(n_ref, len(X)), replace=False)
    V = X[idx[:500]]
    d2 = np.einsum("ij,ij->i", V, V)[:, None] - 2 * V @ X[j].T + np.einsum("ij,ij->i", X[j], X[j])[None, :]
    med = np.sqrt(np.maximum(np.median(d2, axis=1), 0))
    return float(np.median(med / r_K[:500]))


def draw_vertices(n, m, seed):
    rng = np.random.default_rng([*np.atleast_1d(seed).astype(int).tolist(), 0x1217])   # as SubsampleTree
    return rng.choice(n, size=min(m, n), replace=False)


# ------------------------------------------------------------ reference floor

def reference_prominence(X, fit_fn, B=10, seed=0):
    """Largest finite prominence of the same estimator on B samples from ONE
    Gaussian with the mean and covariance of X (same n).  A threshold below
    this value keeps peaks that a population without any cluster structure
    produces at this n and dimension.  The idea is that of a reference
    distribution (gap statistic, Tibshirani et al. 2001) with the Gaussian
    null of SigClust (Liu et al. 2008); nothing here is new.

    ``fit_fn(X0, b)`` must return the array of finite prominences of the fit
    on X0 (the caller fixes K, m, the unit and the seed).
    """
    X = np.asarray(X, float)
    n, d = X.shape
    mu = X.mean(0)
    w, v = np.linalg.eigh(np.cov(X, rowvar=False).reshape(d, d))
    A = v * np.sqrt(np.maximum(w, 0.0))[None, :]
    out = []
    for b in range(B):
        rng = np.random.default_rng([*np.atleast_1d(seed).astype(int).tolist(), 0x4E55, b])
        p = fit_fn(mu + rng.normal(size=(n, d)) @ A.T, b)
        p = p[np.isfinite(p)]
        out.append(float(p.max()) if p.size else 0.0)
    return np.array(out)


# ------------------------------------------------------------ local denoising

def local_spectrum(X, k=100, n_probe=500, seed=0):
    """Mean eigenvalues of the covariance of the k nearest neighbours of
    n_probe random rows (decreasing): the local picture of signal and noise."""
    rng = np.random.default_rng([int(seed), 0x4C])
    q = rng.choice(len(X), size=min(n_probe, len(X)), replace=False)
    _, ind = knn(X[q], X, k)
    N = X[ind]
    C = N - N.mean(1, keepdims=True)
    s = np.linalg.svd(C, compute_uv=False)
    ev = np.zeros((len(q), X.shape[1]))
    ev[:, :s.shape[1]] = s ** 2 / (k - 1)
    return ev.mean(0)


def local_pca_denoise(X, k=100, q=2, iters=1, block=2000, return_knn=False):
    """Every row is replaced by its projection onto the q-dimensional affine
    space through the mean of its k nearest neighbours spanned by their
    leading principal directions (local PCA / tangent-space projection; the
    idea of manifold denoising, e.g. Hein & Maier 2006).  The position of the
    row along the local directions is kept, what is removed is its component
    normal to them.  Costs a k-neighbour search and one small eigenproblem for
    EVERY row: this is not a subsample operation.
    """
    X = np.ascontiguousarray(X, dtype=float)
    n, d = X.shape
    q = min(q, d)
    for _ in range(iters):
        _, ind = knn(X, X, k)                          # the row itself is among its neighbours
        out = np.empty_like(X)
        for s in range(0, n, block):
            N = X[ind[s:s + block]]
            mu = N.mean(1)
            C = N - mu[:, None, :]
            if d <= k:
                _, v = np.linalg.eigh(np.einsum("bkd,bke->bde", C, C))
                V = v[:, :, -q:]
            else:
                w, u = np.linalg.eigh(np.einsum("bkd,bjd->bkj", C, C))
                V = np.einsum("bkd,bkq->bdq", C, u[:, :, -q:]) / np.sqrt(np.maximum(w[:, None, -q:], 1e-300))
            y = X[s:s + block] - mu
            out[s:s + block] = mu + np.einsum("bdq,bq->bd", V, np.einsum("bdq,bd->bq", V, y))
        X = out
    return X


def knn_mean(X, k=15, iters=1):
    """Every row is replaced by the mean of its k nearest neighbours (itself
    included).  This also moves rows ALONG the structure towards denser
    places (blurring mean shift, Fukunaga & Hostetler 1975; kNN smoothing as
    used for expression data), so the density of the result is not the
    density of the data."""
    X = np.ascontiguousarray(X, dtype=float)
    for _ in range(iters):
        _, ind = knn(X, X, k)
        X = X[ind].mean(1)
    return X
