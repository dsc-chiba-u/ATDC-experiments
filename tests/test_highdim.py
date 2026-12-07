"""Checks of the high-dimension study utilities (src/atdc/highdim.py)."""
import numpy as np
import pytest
from scipy.spatial.distance import pdist

from atdc import highdim as H
from atdc.core import knn_graph_edges
from atdc.density import knn_log_density
from atdc.subsample import SubsampleTree
from atdc.truth_gmm import TruthGMM


def test_type1_signal_coordinates_and_density():
    d = H.type1("gauss3", 12, 500, seed=3)
    assert d.X.shape == (500, 12)
    assert np.allclose(d.X @ d.info["P"], d.Z)
    e = d.X[:, 2:]
    assert np.allclose(d.logp, d.core.logpdf(d.Z) - 0.5 * np.sum(e ** 2, axis=1))      # N(0, 1) noise, constant dropped


def test_type1_rotation_keeps_distances_and_signal():
    a = H.type1("hier", 8, 300, seed=5)
    b = H.type1("hier", 8, 300, seed=5, rotate=True)
    assert np.allclose(pdist(a.X), pdist(b.X))
    assert np.allclose(b.X @ b.info["P"], b.Z)
    assert np.allclose(a.Z, b.Z) and np.allclose(a.logp, b.logp)
    assert np.abs(b.X[:, 2:]).std() > 0 and not np.allclose(b.X[:, :2], b.Z)           # no column is a signal column


def test_type1_factor_noise_density():
    d = H.type1("gauss3", 7, 400, seed=2, noise="factor")
    e = d.X[:, 2:]
    # covariance of the noise: identity plus three orthogonal factors of sd 4, 3, 2
    assert np.allclose(d.info["noise_eigs"][:3], [17.0, 10.0, 5.0])
    rng = np.random.default_rng([2, 0x41, 7])
    rng.normal(size=(400, 5))
    q, _ = np.linalg.qr(rng.normal(size=(5, 3)))
    cov = np.eye(5) + (q * [4.0, 3.0, 2.0]) @ (q * [4.0, 3.0, 2.0]).T
    quad = np.einsum("ij,jk,ik->i", e, np.linalg.inv(cov), e)
    assert np.allclose(d.logp, d.core.logpdf(d.Z) - 0.5 * quad)


def test_unit_speed_curve():
    t = np.linspace(-6, 6, 4001)
    g, dg = H._unit_speed_curve(t, [0.25, 0.35, 0.45])
    assert np.allclose(np.linalg.norm(dg, axis=1), 1.0)
    num = np.gradient(g, t, axis=0)
    assert np.allclose(num[5:-5], dg[5:-5], atol=1e-4)


@pytest.mark.parametrize("J", [1, 5])
def test_type2_is_isometric_and_noise_is_normal(J):
    d0 = H.type2("gauss3", J, 2000, seed=7)
    assert d0.X.shape == (2000, 4 * J)
    # lengths along the sheet are preserved: chord <= latent distance, equal in the limit
    i, j = np.triu_indices(300, 1)
    lat = np.linalg.norm(d0.Z[i] - d0.Z[j], axis=1)
    emb = np.linalg.norm(d0.X[i] - d0.X[j], axis=1)
    assert np.all(emb <= lat + 1e-9)
    close = lat < 0.2
    assert close.sum() > 20 and np.all(emb[close] / lat[close] > 0.999)
    assert np.allclose(d0.logp, d0.core.logpdf(d0.Z))
    d1 = H.type2("gauss3", J, 2000, seed=7, eps=0.5)
    xi = d1.X - d0.X
    zc = d0.Z - d0.Z.mean(0)
    w1 = np.linspace(0.25, 0.45, J) if J > 1 else np.array([0.35])
    w2 = np.linspace(0.25, 0.45, J)[::-1] * 1.07 if J > 1 else np.array([0.35 * 1.07])
    _, t1 = H._unit_speed_curve(zc[:, 0], w1)
    _, t2 = H._unit_speed_curve(zc[:, 1], w2)
    assert np.allclose(np.einsum("ij,ij->i", xi[:, :2 * J], t1), 0, atol=1e-10)        # no tangent component
    assert np.allclose(np.einsum("ij,ij->i", xi[:, 2 * J:], t2), 0, atol=1e-10)
    assert np.allclose(d1.logp, d1.core.logpdf(d1.Z) - 0.5 * np.sum(xi ** 2, axis=1) / 0.25)


def test_cube_has_all_its_modes():
    d = H.cube(3, 2000, seed=1)
    t = TruthGMM(d.core, d.Z)
    assert len(t.modes(0.5)[0]) == 8
    assert len(np.unique(t.labels(0.5))) == 8


def test_pca_and_whitening():
    d = H.type1("gauss3", 20, 5000, seed=4)
    fit = H.pca_fit(d.X)
    assert np.all(np.diff(fit[2]) <= 1e-12)
    S = H.pca(d.X, 5, fit=fit)
    assert np.allclose(S.var(0, ddof=1), fit[2][:5])
    W = H.pca(d.X, 5, whiten=True, reg=0.0, fit=fit)
    assert np.allclose(W.var(0, ddof=1), 1.0)
    assert H.n_components_mp(fit[2], len(d.X)) == 2          # the two signal directions stand above the noise
    # the two leading components span the signal coordinates
    assert np.abs(np.linalg.svd(fit[1][:2] @ d.info["P"], compute_uv=False)).min() > 0.99
    assert np.allclose(H.standardize(d.X).std(0), 1.0)
    R = H.random_projection(d.X, 4, 0)
    assert R.shape == (5000, 4)


def test_knn_excludes_the_query_row():
    rng = np.random.default_rng(0)
    for dim in (3, 20):                                      # kd-tree and matrix search
        X = rng.normal(size=(400, dim))
        idx = np.arange(0, 400, 7)
        dist, ind = H.knn(X[idx], X, 5, exclude=idx)
        assert not np.any(ind == idx[:, None])
        full = np.linalg.norm(X[idx][:, None, :] - X[None, :, :], axis=2)
        full[np.arange(len(idx)), idx] = np.inf
        assert np.allclose(dist, np.sort(full, axis=1)[:, :5])


def test_graph_variants():
    rng = np.random.default_rng(1)
    V = rng.normal(size=(300, 3))
    dist, ind = H.vertex_knn(V, 30)
    g = H.graph_knn(ind, 10)
    assert np.array_equal(g, knn_graph_edges(np.concatenate([np.arange(300)[:, None], ind], axis=1), 10))
    gm = H.graph_mutual(ind, 10)
    key = lambda e: set(map(tuple, e.tolist()))              # noqa: E731
    assert key(gm) <= key(g) and len(gm) < len(g)
    lists = [set(r[:10].tolist()) for r in ind]
    assert all(v in lists[u] and u in lists[v] for u, v in gm.tolist())
    cand = key(H.graph_knn(ind, 30))
    assert key(H.graph_snn(ind, 30, 10)) <= cand
    assert key(H.graph_local_scaling(dist, ind, 30, 10)) <= cand
    assert key(H.graph_capped(dist, ind, 10, 0.9)) <= key(g)
    # two far groups: two components
    V2 = np.concatenate([V[:150], V[150:] + 100.0])
    nc, giant = H.n_components(300, H.graph_knn(H.vertex_knn(V2, 10)[1], 10))
    assert nc == 2 and giant == 150


def test_densities_agree_on_the_reference():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 4))
    idx = np.arange(200)
    dist, _ = H.knn(X[idx], X, 60, exclude=idx)
    assert np.allclose(H.density_knn(dist, 60, 3000, 4), knn_log_density(dist[:, 59], 60, 3000, 4))
    for f in (H.density_dtm(dist, 60, 3000, 4), H.density_meanlog(dist, 60, 3000, 4)):
        assert np.corrcoef(f, H.density_knn(dist, 60, 3000, 4))[0, 1] > 0.9
    fl, d_i = H.density_local_dim(dist, 60, 3000)
    assert fl.shape == (200,) and 3.0 < np.median(d_i) < 5.0


def test_vtree_matches_the_reference_estimator():
    d = H.type1("gauss3", 6, 3000, seed=9)
    st = SubsampleTree(d.X, m=600, K=50, seed=[9, 0], dim="auto")
    idx = H.draw_vertices(3000, 600, [9, 0])
    assert np.array_equal(idx, st.idx)
    dist, _ = H.knn(d.X[idx], d.X, 50, exclude=idx)
    vt = H.VTree(H.density_knn(dist, 50, 3000, st.d_hat), H.graph_knn(H.vertex_knn(d.X[idx], 10)[1], 10), idx,
                 st.nearest())
    assert np.allclose(vt.f, st.f) and np.array_equal(vt.edges, st.edges)
    assert np.array_equal(vt.estimate(0.5).labels, st.estimate(0.5).labels)


def test_prominence_split_on_a_path():
    # two bumps of height 5 and 4 with a valley at 1, and a ripple of height 0.3 on the first slope
    f = np.array([0.0, 2.0, 2.3, 2.1, 5.0, 3.0, 1.0, 3.0, 4.0, 2.0])
    edges = np.stack([np.arange(9), np.arange(1, 10)], axis=1)
    vt = H.VTree(f, edges, np.arange(10))
    true = np.array([0] * 7 + [1] * 3)
    s = H.prominence_split(vt, true)
    assert s["prom_true_min"] == pytest.approx(3.0)          # the lower bump: 4 - 1
    assert s["prom_spur_max"] == pytest.approx(0.2)          # the ripple: 2.3 - 2.1
    assert s["separable"] == 1.0 and s["n_roots"] == 1 and s["roots_spur"] == 0
    path = H.path_scores(vt, true, [0.1, 1.0, 4.0])
    assert [r["n_est"] for r in path] == [3, 2, 1]
    assert path[1]["ari_vertex"] > path[0]["ari_vertex"] and path[1]["ari_vertex"] > path[2]["ari_vertex"]


def test_reference_prominence_runs_and_is_reproducible():
    d = H.type1("unimodal", 5, 2000, seed=11)

    def fit_fn(X0, b):
        return SubsampleTree(X0, m=500, K=50, seed=[11, b], dim=5.0).tree.persistence
    a = H.reference_prominence(d.X, fit_fn, B=3, seed=11)
    b = H.reference_prominence(d.X, fit_fn, B=3, seed=11)
    assert a.shape == (3,) and np.array_equal(a, b) and np.all(a >= 0)
    # the data are a single Gaussian: their own largest prominence is of the size of the reference
    own = SubsampleTree(d.X, m=500, K=50, seed=[11, 9], dim=5.0).tree.persistence.max()
    assert own < 3 * a.max() + 0.5


def test_pca_auto_reduces_only_when_it_should():
    d = H.type1("gauss3", 20, 5000, seed=4)
    R, info = H.pca_auto(d.X, d_hat=14.0)
    assert info["reduced"] and R.shape[1] == 2
    R, info = H.pca_auto(d.X, d_hat=4.0)                      # the raw tree is reliable there: untouched
    assert not info["reduced"] and R is d.X
    c = H.cube(5, 5000, seed=4)                               # every direction carries structure: no bulk to cut
    R, info = H.pca_auto(c.X, d_hat=9.0)
    assert not info["reduced"] and info["q_mp"] == 0 and R is c.X


def test_least_gaussian_finds_a_quiet_signal():
    d = H.type1("gauss3", 12, 6000, seed=6, sigma=4.0)        # noise variance 16, signal variance about 5
    fit = H.pca_fit(d.X)
    lead = np.abs(np.linalg.svd(fit[1][:2] @ d.info["P"], compute_uv=False)).min()
    assert lead < 0.5                                         # the leading components are not the signal
    S = H.least_gaussian(d.X, 2, seed=0)
    Zc = d.Z - d.Z.mean(0)
    coef, *_ = np.linalg.lstsq(S - S.mean(0), Zc, rcond=None)
    resid = Zc - (S - S.mean(0)) @ coef
    assert resid.var() / Zc.var() < 0.05                      # the two directions span the signal coordinates
    R, info = H.least_gaussian_auto(d.X, seed=0)
    # the rule keeps the two signal directions first; a noise direction may pass the reference by chance
    assert info["reduced"] and 2 <= R.shape[1] <= 4
    coef, *_ = np.linalg.lstsq(R[:, :2] - R[:, :2].mean(0), Zc, rcond=None)
    assert (Zc - (R[:, :2] - R[:, :2].mean(0)) @ coef).var() / Zc.var() < 0.05
    g = np.random.default_rng(0).normal(size=(6000, 8))       # nothing but Gaussian noise: (next to) nothing selected
    R, info = H.least_gaussian_auto(g, seed=0)
    assert info["q"] <= 1 and info["kurt_null"] > 0


def test_local_pca_denoise_removes_the_normal_noise():
    clean = H.type2("gauss3", 3, 3000, seed=8)
    noisy = H.type2("gauss3", 3, 3000, seed=8, eps=0.2)
    before = np.linalg.norm(noisy.X - clean.X, axis=1).mean()
    Y = H.local_pca_denoise(noisy.X, k=60, q=2, iters=2)
    after = np.linalg.norm(Y - clean.X, axis=1).mean()
    assert Y.shape == noisy.X.shape and after < 0.6 * before
    # points already on a plane stay where they are
    P = np.zeros((500, 6)); P[:, :2] = np.random.default_rng(1).normal(size=(500, 2))
    assert np.allclose(H.local_pca_denoise(P, k=30, q=2), P, atol=1e-9)
    for dim in (6, 40):                                       # both eigenproblem branches (d <= k and d > k)
        Q = np.random.default_rng(2).normal(size=(300, dim))
        assert H.local_pca_denoise(Q, k=20, q=3).shape == Q.shape


def test_knn_mean_and_local_spectrum():
    d = H.type1("gauss3", 6, 2000, seed=3)
    M = H.knn_mean(d.X, k=10)
    assert M.shape == d.X.shape and M.var() < d.X.var()
    ev = H.local_spectrum(d.X, k=50, n_probe=100)
    assert ev.shape == (6,) and np.all(np.diff(ev) <= 1e-12)
