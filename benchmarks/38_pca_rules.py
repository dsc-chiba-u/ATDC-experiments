"""Software phase: how the two automatic PCA modes of the package behave
(section 9 of the development plan).

Not a study of a new selection rule.  Parallel analysis and Minka's evidence
are existing methods that the package offers; this run records what they
select and what the tree of the selected components looks like, so that the
documentation can state where each works and where neither does.

Modes (Python package ATDC-py, all other settings at their defaults)
  none          pca="none"
  parallel      pca="parallel"  (permutation form on the covariance matrix)
  parallel_std  pca="parallel", standardize=True  (the classical form on the correlation matrix)
  mle           pca="mle"       (evidence of probabilistic PCA)
  manual        pca="manual", n_components = number of signal coordinates (an oracle;
                kinds I and II only)

Conditions (n = 20 000)
  signal in 2 of D columns, isotropic noise, noise sd = s x cluster scale:
      s = 0.5 (large variance gap), 1, 2 (small gap), 4 (the structure has the SMALLER variance)
      D = 10, 20, 50, 100 (s = 1); 20, 50 (other s); rotated and axis-aligned
  three strong noise factors without structure (D = 20, 50)
  a curved sheet in D = 20, 100 with noise 0.3 around it
  structure in every coordinate (cube, 5 columns; five Gaussians filling 20 and 50 columns)
  one Gaussian (5, 20, 50 columns): nothing to find

Columns: q (None when the selection failed), q_true, status, ARI and the tree
metrics at the noise floor, the time of the PCA step and of the whole fit.

Seeds: report 1700-1709.  (The definition of the modes was chosen on seeds
1600-1602 with research code: 35_pca_selection_dev.py.)

usage: 38_pca_rules.py [--seed0 1700] [--seeds 10] [--tag final] [--jobs 28]
"""
import argparse
import warnings
from multiprocessing import Pool

from sw_common import TAU_REF, PkgWorker, label_scores, make_data, make_truth, score, vtree

import numpy as np

from common import RAW, dump_json, env_info, save
from hd_common import spec_tag

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--seed0", type=int, default=1700)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--jobs", type=int, default=28)
ap.add_argument("--tag", default="final")
args = ap.parse_args()
n = args.n

SPECS = []
for rot in (True, False):
    SPECS += [("gap 1", dict(family="type1", core=c, D=d, rotate=rot)) for c in ("gauss3", "hier")
              for d in (10, 20, 50, 100)]
    SPECS += [(f"gap {s}", dict(family="type1", core=c, D=d, sigma=s, rotate=rot)) for c in ("gauss3", "hier")
              for d in (20, 50) for s in (0.5, 2.0, 4.0)]
SPECS += [("noise factors", dict(family="type1", core=c, D=d, noise="factor", rotate=True))
          for c in ("gauss3", "hier") for d in (20, 50)]
SPECS += [("curved sheet", dict(family="type2", core=c, J=j, eps=0.3)) for c in ("gauss3", "hier") for j in (5, 25)]
SPECS += [("structure in every column", s) for s in (dict(family="cube", k=5), dict(family="blobs", D=20),
                                                     dict(family="blobs", D=50))]
SPECS += [("one Gaussian", dict(family="gauss1", D=d)) for d in (5, 20, 50)]
MODES = {"none": {}, "parallel": {"pca": "parallel"}, "parallel_std": {"pca": "parallel", "standardize": True},
         "mle": {"pca": "mle"}}


def task(job):
    (condition, spec), seed = job
    if spec["family"] == "gauss1":
        X = np.random.default_rng([seed, 0x61, spec["D"]]).standard_normal((n, spec["D"]))
        data = truth = L = None
        q_true, kind, name = None, "one", f"gauss1_d{spec['D']}"
    else:
        data = make_data(spec, n, seed)
        truth = make_truth(data)
        L = truth.labels(TAU_REF)
        X, kind, name = data.X, data.kind, data.name
        q_true = data.Z.shape[1] if kind != "III" else None
    base = dict(condition=condition, spec=spec_tag(spec), dataset=name, kind=kind, D=X.shape[1], n=n, seed=seed,
                q_true=q_true, n_true=1 if truth is None else len(truth.modes(TAU_REF)[0]),
                rotate=spec.get("rotate"), sigma=spec.get("sigma", 1.0 if spec["family"] == "type1" else None))
    modes = dict(MODES)
    if q_true is not None:
        modes["manual"] = {"pca": "manual", "n_components": q_true}
    worker = PkgWorker()
    worker.set_data(X)
    rows = []
    for mode, extra in modes.items():
        rec, arr = worker.fit(random_state=seed, **extra)
        r = dict(base, mode=mode, status=rec["status"], wall=rec.get("wall"))
        if arr is None:
            r["reason"] = rec.get("reason", "")[:160]
            rows.append(r)
            continue
        r.update(q=rec["q"] if rec["q"] is not None else X.shape[1], reduced=rec["q"] is not None,
                 pca_time=rec["pca_time"], intrinsic_dim=rec["intrinsic_dim"], n_est=rec["n_clusters"],
                 diagnostics=" ".join(rec["diagnostics"]))
        if truth is not None:
            s = score(vtree(arr), truth, L, K=rec["n_neighbors"], tau0=rec["threshold"], data=data)
            r.update({k: s[k] for k in ("ari", "nmi", "f1", "exact", "fp", "fn", "triplet_recall", "depth_mae",
                                        "best_ari") if k in s})
            # the package's own partition against the partition that the research tree code derives from
            # the package's vertex densities and graph (two implementations of the same specification)
            r["ari_package_labels"] = label_scores(arr["labels"], L)["ari"]
            r["tree_codes_agree"] = bool(np.array_equal(
                arr["labels"], vtree(arr).vertex_labels(rec["threshold"])[0][arr["nearest"]])) or float(
                __import__("sklearn.metrics").metrics.adjusted_rand_score(
                    arr["labels"], vtree(arr).vertex_labels(rec["threshold"])[0][arr["nearest"]])) == 1.0
        rows.append(r)
    worker.close()
    return rows


if __name__ == "__main__":
    jobs = [(s, seed) for s in SPECS for seed in range(args.seed0, args.seed0 + args.seeds)]
    jobs.sort(key=lambda j: -(j[0][1].get("D") or 4 * j[0][1].get("J", 0) or j[0][1].get("k", 0)))
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if (i + 1) % 20 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    rows.sort(key=lambda r: (r["condition"], r["spec"], r["seed"], r["mode"]))
    save(rows, f"38_pca_rules_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS}, RAW / f"38_pca_rules_{args.tag}.json")
