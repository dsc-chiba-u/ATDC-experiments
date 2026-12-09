"""Development run for the specification: how should ``pca="parallel"`` and
``pca="mle"`` be defined?

The directive of December 2026 fixes the four modes of the PCA step (none,
parallel, mle, manual) and asks that the parallel analysis be defined
precisely (null data, comparison, retention rule).  This script measures the
candidate definitions on development seeds so that the choice written into
the specification is a measured one.  It is NOT the comparison of the
methods for the paper (that one uses the packages and unseen seeds).

Rules (each returns a number of components q; q = 0 means "nothing retained"):

  none        no reduction
  oracle      q = dimension of the signal coordinates (kinds I and II)
  mp          eigenvalues above the Marchenko-Pastur edge of the bulk (the rule of the
              high-dimension study; for reference only, it is not one of the four modes)
  pa_perm     parallel analysis, null = every column permuted independently (Buja &
              Eyuboglu 1992), eigenvalues of the covariance matrix, 95 % quantile of the
              null eigenvalue of the same rank (Glorfeld 1995), sequential retention
  pa_mean     the same, mean of the null instead of the quantile (Horn 1965)
  pa_norm     null = independent normal columns with the variances of the observed
              columns (Horn's random data on the covariance scale), 95 % quantile
  pa_iso      null = independent normal columns of ONE common variance (the mean
              variance), 95 % quantile: a different noise model (isotropic noise)
  pa_corr     pa_perm on standardised columns (correlation matrix); the tree is then
              fitted to the components of the standardised data
  mle         Minka (2000), Laplace approximation of the evidence of probabilistic PCA

For every rule: q, the time of the selection, and the tree on the first q
principal components (noise floor; one vertex draw).  B = 20 null draws.

Seeds: development 1600-1602 (a new design; report seeds 1700-1709 are not touched).

usage: 35_pca_selection_dev.py [--seeds 3] [--jobs 24] [--tag dev]
"""
import argparse
import time
import warnings
from multiprocessing import Pool

from hd_common import (H, K_GRAPH, RAW, ROOT, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, noise_floor,
                       save, score, spec_tag)

import numpy as np
from scipy.special import gammaln

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1600)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--B", type=int, default=20)
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--tag", default="dev")
args = ap.parse_args()
n, K, B = args.n, args.K, args.B

SPECS = []
for rot in (False, True):
    SPECS += [dict(family="type1", core=c, D=d, rotate=rot) for c in ("gauss3", "hier") for d in (10, 20, 50, 100)]
    SPECS += [dict(family="type1", core=c, D=d, sigma=s, rotate=rot) for c in ("gauss3", "hier") for d in (20, 50)
              for s in (0.5, 2.0, 4.0)]
    SPECS += [dict(family="type1", core=c, D=d, noise="factor", rotate=rot) for c in ("gauss3", "hier")
              for d in (20, 50)]
SPECS += [dict(family="type1", core="moons", D=20, rotate=True)]
SPECS += [dict(family="type2", core=c, J=j, eps=e) for c in ("gauss3", "hier") for j in (5, 25) for e in (0.0, 0.3)]
SPECS += [dict(family="type2", core="hier", J=j, eps=0.3, omega=(0.5, 0.9)) for j in (5, 25)]
SPECS += [dict(family="cube", k=5), dict(family="blobs", D=20), dict(family="blobs", D=50)]
SPECS += [dict(family="gauss1", D=d) for d in (5, 20, 50)]


# ------------------------------------------------------------------ selection rules

def spectrum(X, standardize=False):
    """Mean, scale, eigenvalues (decreasing) and eigenvectors of the covariance."""
    mu = X.mean(0)
    sd = X.std(0, ddof=1) if standardize else np.ones(X.shape[1])
    Xc = (X - mu) / sd
    ev, vec = np.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    return mu, sd, ev[::-1].copy(), vec[:, ::-1].copy()


def null_eigenvalues(Xc, kind, rng):
    nn, d = Xc.shape
    if kind == "perm":
        Y = rng.permuted(Xc, axis=0)
    elif kind == "norm":
        Y = rng.standard_normal((nn, d)) * Xc.std(0, ddof=1)
    elif kind == "iso":
        Y = rng.standard_normal((nn, d)) * np.sqrt(Xc.var(0, ddof=1).mean())
    else:
        raise ValueError(kind)
    Y = Y - Y.mean(0)
    return np.linalg.eigvalsh(Y.T @ Y / (nn - 1))[::-1]


def parallel(ev, Xc, kind, rng, stat="q95"):
    null = np.array([null_eigenvalues(Xc, kind, rng) for _ in range(B)])
    thr = np.quantile(null, 0.95, axis=0) if stat == "q95" else null.mean(0)
    above = ev > thr
    return int(len(ev) if above.all() else np.argmin(above)), thr


def minka_loglik(ev, nn):
    """Log evidence of probabilistic PCA with k components, k = 1 .. d - 1
    (Minka 2000, eq. 30, as in scikit-learn's ``_assess_dimension``), O(d^2)."""
    ev = np.asarray(ev, float)
    d = len(ev)
    ks = np.arange(1, d)
    i = np.arange(1, d + 1)
    pu = -ks * np.log(2.0) + np.cumsum(gammaln((d - i + 1) / 2.0) - np.log(np.pi) * (d - i + 1) / 2.0)[:-1]
    pl = -0.5 * nn * np.cumsum(np.log(ev))[:-1]
    tail = (np.cumsum(ev[::-1])[::-1])[1:]                 # sum of ev[k:], k = 1 .. d - 1
    v = tail / (d - ks)
    pv = -0.5 * nn * (d - ks) * np.log(v)
    mm = d * ks - ks * (ks + 1) / 2.0
    pp = np.log(2.0 * np.pi) * (mm + ks) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        Ld = np.log(ev[:, None] - ev[None, :])             # log(l_i - l_j), j > i
        Li = np.log(1.0 / ev[None, :] - 1.0 / ev[:, None])  # log(1/l_j - 1/l_i), j > i
    iu = np.triu(np.ones((d, d), bool), 1)
    Ld[~iu] = 0.0
    Li[~iu] = 0.0
    a1 = np.cumsum(Ld.sum(1))[:-1]                          # sum_{i<k} sum_{j>i} log(l_i - l_j)
    a2 = np.cumsum(Li.sum(0))[:-1]                          # sum_{i<j<k}: column sums up to j = k - 1
    a3 = np.array([(d - k) * np.sum(np.log(1.0 / v[k - 1] - 1.0 / ev[:k])) for k in ks])
    npairs = ks * d - ks * (ks + 1) / 2.0                   # number of pairs (i < k, j > i)
    pa = a1 + a2 + a3 + npairs * np.log(nn)
    return pu + pl + pv + pp - pa / 2.0 - ks * np.log(nn) / 2.0


def minka(ev, nn):
    ll = minka_loglik(ev, nn)
    return int(np.argmax(ll)) + 1, ll


def select_all(X, seed, q_true):
    """rule -> dict(q, t, standardize)."""
    nn = len(X)
    out = {}
    t0 = time.perf_counter()
    mu, sd, ev, vec = spectrum(X)
    t_pca = time.perf_counter() - t0
    Xc = X - mu
    out["none"] = dict(q=X.shape[1], t=0.0, reduce=False)
    if q_true is not None:
        out["oracle"] = dict(q=q_true, t=t_pca)
    out["mp"] = dict(q=H.n_components_mp(ev, nn), t=t_pca)
    for name, kind, stat in (("pa_perm", "perm", "q95"), ("pa_mean", "perm", "mean"), ("pa_norm", "norm", "q95"),
                             ("pa_iso", "iso", "q95")):
        t0 = time.perf_counter()
        q, thr = parallel(ev, Xc, kind, np.random.default_rng([seed, 0x9A, len(name)]), stat)
        out[name] = dict(q=q, t=t_pca + time.perf_counter() - t0, ratio1=float(ev[0] / thr[0]))
    t0 = time.perf_counter()
    mu2, sd2, ev2, vec2 = spectrum(X, standardize=True)
    q, thr = parallel(ev2, (X - mu2) / sd2, "perm", np.random.default_rng([seed, 0x9A, 99]))
    out["pa_corr"] = dict(q=q, t=time.perf_counter() - t0, standardize=True, ratio1=float(ev2[0] / thr[0]))
    t0 = time.perf_counter()
    try:
        q, ll = minka(ev, nn)
        out["mle"] = dict(q=q, t=t_pca + time.perf_counter() - t0, ll_gap=float(np.sort(ll)[-1] - np.sort(ll)[-2]))
    except Exception as e:                                  # recorded, never dropped
        out["mle"] = dict(q=-1, t=0.0, error=repr(e)[:100])
    return out, (mu, sd, ev, vec), (mu2, sd2, ev2, vec2)


def task(job):
    spec, seed = job
    if spec["family"] == "gauss1":                          # one Gaussian: every cluster beyond one is false
        X = np.random.default_rng([seed, 0x61, spec["D"]]).standard_normal((n, spec["D"]))
        data = truth = L = None
        q_true, kind, name = None, "one", f"gauss1_d{spec['D']}"
    else:
        data = make_data(spec, n, seed)
        truth = make_truth(data)
        L = truth.labels(TAU_REF)
        X, kind, name = data.X, data.kind, data.name
        q_true = data.Z.shape[1] if kind != "III" else None
    Dm = X.shape[1]
    idx = H.draw_vertices(n, args.m, [seed, 0])
    sel, fit, fit_std = select_all(X, seed, q_true)
    base = dict(spec=spec_tag(spec), family=spec["family"], kind=kind, dataset=name, D=Dm, seed=seed, n=n, K=K,
                q_true=q_true, eig_top=" ".join(f"{v:.2f}" for v in fit[2][:6]),
                eig_median=float(np.median(fit[2])))
    for k in ("core", "sigma", "noise", "rotate", "J", "eps", "k", "omega"):
        if k in spec:
            base[k] = spec[k]
    cache = {}
    rows = []
    for rule, s in sel.items():
        r = dict(base, rule=rule, q=s["q"], t_select=s["t"], **{k: v for k, v in s.items() if k in ("ratio1", "ll_gap",
                                                                                                "error")})
        q, std = s["q"], bool(s.get("standardize"))
        if q <= 0:                                          # nothing retained: no tree (the package raises an error)
            rows.append(dict(r, status="nothing retained"))
            continue
        key = (q, std, s.get("reduce", True))
        if key not in cache:
            if not s.get("reduce", True):
                R = X
            else:
                mu, sd, ev, vec = fit_std if std else fit
                R = ((X - mu) / sd) @ vec[:, :q]
            rp = Rep(R, idx, K_max=K, k_max=K_GRAPH)
            vt = rp.tree(K, "auto")
            c = dict(d_hat=rp.d_hat, t_fit=rp.time)
            if truth is not None:
                c.update(score(vt, truth, L, K=K, data=data))
            else:
                c.update(n_est=len(vt.vertex_labels(noise_floor(K))[1]), n_true=1)
            cache[key] = c
        rows.append(dict(r, status="ok", **cache[key]))
    return rows


def real_spectra():
    """Selections on the two real data sets of the high-dimension study (q only)."""
    rows = []
    for name, fx in (("ng20_minilm384", "ng20_minilm384.npy"), ("pbmc68k_pca50", "pbmc68k_pca50.npy")):
        X = np.load(ROOT / "data" / fx).astype(float)
        sel, fit, _ = select_all(X, 1600, None)
        for rule, s in sel.items():
            rows.append(dict(spec=name, family="real", kind="real", dataset=name, D=X.shape[1], seed=1600, n=len(X),
                             rule=rule, q=s["q"], t_select=s["t"], status="selection only",
                             eig_top=" ".join(f"{v:.3g}" for v in fit[2][:6]), eig_median=float(np.median(fit[2])),
                             **{k: v for k, v in s.items() if k in ("ratio1", "ll_gap", "error")}))
    return rows


if __name__ == "__main__":
    jobs = [(s, seed) for s in SPECS for seed in range(args.seed0, args.seed0 + args.seeds)]
    jobs.sort(key=lambda j: -(j[0].get("D") or 4 * j[0].get("J", 0) or j[0].get("k", 0)))
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if (i + 1) % 20 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    rows += real_spectra()
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["rule"]))
    save(rows, f"35_pca_selection_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS}, RAW / f"35_pca_selection_{args.tag}.json")
