"""High-dimension study: can the candidate preparations be had in R and in
Python with the same result?  (benchmarks/r/hd_cross_language.R)

Per configuration the same data and the same vertices go to both languages.

  pca        principal components above the Marchenko-Pastur edge: number of
             components, scores up to the sign of a column, then the tree on
             the scores (vertex densities up to a constant, labels)
  reference  largest prominence on Gaussian reference samples: the same
             samples in both languages (must agree), and each language's own
             random numbers (agree only in distribution)
  lpca       local PCA projection: coordinates and labels
  ica        FastICA from the same start matrix (scikit-learn / R fastICA):
             the plane of the two least-Gaussian directions (largest
             principal angle) and labels

R is driven from Python here only to share the inputs; the R code itself has
no Python dependency.

usage: 34_hd_cross_language.py [--tag main]
"""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from hd_common import H, K_GRAPH, RAW, ROOT, Rep, dump_json, env_info, make_data, noise_floor, save

import numpy as np
from scipy.linalg import subspace_angles
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from sklearn.metrics import adjusted_rand_score

from atdc.subsample import SubsampleTree

RSCRIPT = ROOT / ".conda-env-r" / "bin" / "Rscript"
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main")
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--B_ref", type=int, default=5)
args = ap.parse_args()
n, K, seed = args.n, 100, 1500
tau = noise_floor(K)
CONFIGS = [("pca", dict(family="type1", core="hier", D=20)), ("pca", dict(family="type1", core="gauss3", D=50)),
           ("ica", dict(family="type1", core="gauss3", D=20, sigma=4.0)),
           ("lpca", dict(family="type2", core="hier", J=5, eps=0.3))]


def labels_of(R, idx):
    rp = Rep(R, idx, K_max=K, k_max=K_GRAPH)
    vt = rp.tree(K, "auto")
    vl, pk = vt.vertex_labels(tau)
    return idx[pk][vl][rp.nearest], vt, rp          # label = data row of the peak, as the R prototype


rows = []
for what, spec in CONFIGS:
    data = make_data(spec, n, seed)
    X = np.ascontiguousarray(data.X)
    d = X.shape[1]
    idx = H.draw_vertices(n, args.m, [seed, 0])
    meta = dict(n=n, d=d, K=K, k_graph=K_GRAPH, tau=tau, idx=idx.tolist(), seed=seed, B_ref=args.B_ref)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        X.tofile(tmp / "X.bin")
        # Python side
        t0 = time.perf_counter()
        fit = H.pca_fit(X)
        q_mp = H.n_components_mp(fit[2], n)             # 0: no eigenvalue above the bulk
        q = max(q_mp, 1)
        S = H.pca(X, q, fit=fit)
        t_pca = time.perf_counter() - t0
        lab_pca, vt, rp = labels_of(S, idx)
        mu = S.mean(0)
        w, v = np.linalg.eigh(np.cov(S, rowvar=False).reshape(q, q))
        A = v * np.sqrt(np.maximum(w, 0.0))[None, :]
        ref_py = []
        for b in range(args.B_ref):
            R0 = mu + np.random.default_rng([seed, 0x4E55, b]).normal(size=(n, q)) @ A.T
            np.ascontiguousarray(R0).tofile(tmp / f"ref_{b}.bin")
            t = SubsampleTree(R0, m=args.m, K=K, vertex_idx=idx, dim=rp.d_hat, backend=H.backend_for(q))
            ref_py.append(float(t.tree.persistence.max()))
        if what == "lpca":
            meta.update(k_local=100, q_local=2, iters=2)
            t0 = time.perf_counter()
            Y = H.local_pca_denoise(X, 100, 2, iters=2)
            t_lp = time.perf_counter() - t0
            lab_lp = labels_of(Y, idx)[0]
        if what == "ica":
            dd = min(d, 50)
            W0 = np.random.default_rng([seed, 0x1CA]).normal(size=(dd, dd))
            W0.tofile(tmp / "W0.bin")
            meta.update(ica_d=dd, ica_q=2)
            t0 = time.perf_counter()
            Sx = FastICA(n_components=dd, whiten="unit-variance", w_init=W0, max_iter=500, tol=1e-3,
                         algorithm="parallel", fun="logcosh").fit_transform(X)
            kk = kurtosis(Sx, axis=0)
            keep = np.argsort(-np.abs(kk))[:2]
            t_ica = time.perf_counter() - t0
            lab_ica = labels_of(Sx[:, keep], idx)[0]
        (tmp / "meta.json").write_text(json.dumps(meta))
        t0 = time.perf_counter()
        p = subprocess.run([str(RSCRIPT), str(ROOT / "benchmarks" / "r" / "hd_cross_language.R"), str(tmp)],
                           capture_output=True, text=True,
                           env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PATH": f"{RSCRIPT.parent}:/usr/bin:/bin"})
        if p.returncode != 0:
            rows.append(dict(config=data.name, what=what, error=p.stderr[-500:]))
            print(data.name, "R failed:", p.stderr[-500:])
            save(rows, f"34_hd_cross_language_{args.tag}")
            continue
        out = json.loads((tmp / "r_out.json").read_text())
        rd = lambda f, dt=np.float64: np.fromfile(tmp / f, dtype=dt)           # noqa: E731
        S_r = rd("pca_r.bin").reshape(n, -1)
        base = dict(config=data.name, n=n, d=d, m=args.m, K=K, R=out["R"])
        sign = np.sign(np.sum(S * S_r[:, :q], axis=0)) if S_r.shape[1] == q else None
        f_r = rd("f_pca_r.bin")
        lab_r = rd("labels_pca_r.bin", np.int32)
        rows.append(dict(base, step="pca", q_py=q_mp, q_r=int(out["pca"]["q"]),
                         max_abs_score_diff=float(np.max(np.abs(S - S_r * sign))) if sign is not None else np.nan,
                         columns_with_flipped_sign=int(np.sum(sign < 0)) if sign is not None else -1,
                         max_abs_df=float(np.max(np.abs((f_r - vt.f) - np.mean(f_r - vt.f)))),
                         d_hat_py=rp.d_hat, d_hat_r=out["pca"]["d_hat"], labels_identical=bool(np.array_equal(lab_pca, lab_r)),
                         ari_py_r=float(adjusted_rand_score(lab_pca, lab_r)), n_clusters_py=len(np.unique(lab_pca)),
                         n_clusters_r=int(out["pca"]["n_clusters"]), t_py=t_pca, t_r=out["pca"]["time"]))
        sh, own = np.atleast_1d(out["reference"]["shared"]), np.atleast_1d(out["reference"]["own"])
        own_py = []
        for b in range(args.B_ref):
            R0 = mu + np.random.default_rng([seed, 0xABC, b]).normal(size=(n, q)) @ A.T
            own_py.append(float(SubsampleTree(R0, m=args.m, K=K, vertex_idx=idx, dim=rp.d_hat,
                                              backend=H.backend_for(q)).tree.persistence.max()))
        rows.append(dict(base, step="reference", max_abs_diff_shared_samples=float(np.max(np.abs(sh - np.array(ref_py)))),
                         shared_py=" ".join(f"{v:.4f}" for v in ref_py), shared_r=" ".join(f"{v:.4f}" for v in sh),
                         own_py_mean=float(np.mean(own_py)), own_py_max=float(np.max(own_py)),
                         own_r_mean=float(own.mean()), own_r_max=float(own.max()), t_r=out["reference"]["time"]))
        if what == "lpca":
            Y_r = rd("lpca_r.bin").reshape(n, d)
            lr = rd("labels_lpca_r.bin", np.int32)
            rows.append(dict(base, step="lpca", max_abs_coord_diff=float(np.max(np.abs(Y - Y_r))),
                             labels_identical=bool(np.array_equal(lab_lp, lr)), ari_py_r=float(adjusted_rand_score(lab_lp, lr)),
                             n_clusters_py=len(np.unique(lab_lp)), n_clusters_r=int(out["lpca"]["n_clusters"]),
                             t_py=t_lp, t_r=out["lpca"]["time"]))
        if what == "ica":
            if "error" in out["ica"]:
                rows.append(dict(base, step="ica", error=out["ica"]["error"]))
            else:
                S_ri = rd("ica_r.bin").reshape(n, 2)
                li = rd("labels_ica_r.bin", np.int32)
                ang = float(np.degrees(subspace_angles(Sx[:, keep] - Sx[:, keep].mean(0), S_ri - S_ri.mean(0)).max()))
                rows.append(dict(base, step="ica", largest_principal_angle_deg=ang, kurt_py=" ".join(f"{v:.3f}" for v in kk[keep]),
                                 kurt_r=" ".join(f"{v:.3f}" for v in np.atleast_1d(out["ica"]["kurt"])),
                                 labels_identical=bool(np.array_equal(lab_ica, li)),
                                 ari_py_r=float(adjusted_rand_score(lab_ica, li)), n_clusters_py=len(np.unique(lab_ica)),
                                 n_clusters_r=int(out["ica"]["n_clusters"]), t_py=t_ica, t_r=out["ica"]["time"],
                                 fastICA=out["ica"]["version"]))
    for r in rows[-3:]:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ("R",)}, flush=True)
    save(rows, f"34_hd_cross_language_{args.tag}")
dump_json({"args": vars(args), "env": env_info(), "tau": tau, "seed": seed}, RAW / f"34_hd_cross_language_{args.tag}.json")
