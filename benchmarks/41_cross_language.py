"""Software phase: do the two packages agree on real runs?

For every data set the Python package (ATDC-py) and the R package (ATDC-r)
are run in processes of their own.

  same vertices     Python draws the vertices; R is given the same rows.  Expected by the
                    specification: identical labels, densities equal to 1e-9.
  own seeds         each language draws its vertices with its own generator (same seed
                    value, different generators).  Expected: agreement between the
                    languages within the spread between two seeds of one language.
  options           the same with threshold="reference", pca="mle", pca="parallel",
                    pca="manual" (2 components) on the data with noise columns: the selected
                    number of components, the reference floor, the number of clusters.

Seed 2100 for the data, 2100-2104 for the fits.

usage: 41_cross_language.py [--tag main] [--jobs 8]
"""
import argparse
import warnings
from multiprocessing import Pool

from sw_common import make_2d, make_data, run_once

import numpy as np
from sklearn.metrics import adjusted_rand_score

from common import RAW, dump_json, env_info, save

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--tag", default="main")
args = ap.parse_args()
n = args.n
TWO_D = ["gauss3", "gauss3_close", "moons", "circles", "density2", "hetero", "sizes3", "rare1", "many16", "hier",
         "unimodal", "banana", "uniform"]
NOISY = [dict(family="type1", core=c, D=d, rotate=True) for c in ("gauss3", "hier") for d in (10, 20, 50)]
OPTIONS = {"default": {}, "reference": {"threshold": "reference"}, "pca_mle": {"pca": "mle"},
           "pca_parallel": {"pca": "parallel"}, "pca_manual": {"pca": "manual", "n_components": 2}}


def task(job):
    kind, spec, option, seed = job
    if kind == "2d":
        X, dataset = make_2d(spec, n, 2100)[0].X, spec
    elif kind == "example":
        import pandas as pd
        from sw_common import ROOT
        X = pd.read_csv(ROOT.parent / "ATDC-py" / "src" / "atdc" / "data" / f"example_{spec}.csv").to_numpy()
        dataset = f"example_{spec}"
    else:
        X, dataset = make_data(spec, n, 2100).X, f"{spec['core']}_D{spec['D']}"
    extra = OPTIONS[option]
    base = dict(dataset=dataset, D=X.shape[1], n=len(X), option=option, seed=seed)
    py, a = run_once("python", X, dict(extra, seed=seed), save=True)
    if a is None:
        r_rec, _ = run_once("r", X, dict(extra, seed=seed), save=True)
        return [dict(base, comparison="own seeds", py_status=py["status"], r_status=r_rec["status"])]
    rows = []
    # R with the vertices of the Python fit
    rs, b = run_once("r", X, dict(extra, vertices=a["vertices"].tolist(), seed=seed), save=True)
    if b is not None:
        k = min(len(py["prominence"]), len(rs["prominence"]), 10)
        prom = [abs((p or 0) - (q or 0)) for p, q in zip(py["prominence"][1:k], rs["prominence"][1:k])
                if p is not None and q is not None and not isinstance(q, str)]
        rows.append(dict(base, comparison="same vertices", py_status="ok", r_status="ok",
                         labels_identical=bool(np.array_equal(a["labels"], b["labels"])),
                         ari=float(adjusted_rand_score(a["labels"], b["labels"])),
                         max_density_diff=float(np.max(np.abs(a["density"] - b["density"]))),
                         max_prominence_diff=float(max(prom)) if prom else 0.0,
                         py_clusters=py["n_clusters"], r_clusters=rs["n_clusters"], py_q=py["q"], r_q=rs["q"],
                         py_intrinsic_dim=py["intrinsic_dim"], r_intrinsic_dim=rs["intrinsic_dim"],
                         py_threshold=py["threshold"], r_threshold=rs["threshold"],
                         py_reference=py["reference_floor"], r_reference=rs["reference_floor"],
                         py_wall=py["wall"], r_wall=rs["wall"], py_rss=py["rss_peak_mb"], r_rss=rs["rss_peak_mb"]))
    else:
        rows.append(dict(base, comparison="same vertices", py_status="ok", r_status=rs["status"]))
    # each language with its own generator, and a second seed of each for the spread within a language
    ro, c = run_once("r", X, dict(extra, seed=seed), save=True)
    py2, a2 = run_once("python", X, dict(extra, seed=seed + 1000), save=True)
    ro2, c2 = run_once("r", X, dict(extra, seed=seed + 1000), save=True)
    if c is not None and a2 is not None and c2 is not None:
        rows.append(dict(base, comparison="own seeds", py_status="ok", r_status="ok",
                         ari=float(adjusted_rand_score(a["labels"], c["labels"])),
                         ari_within_py=float(adjusted_rand_score(a["labels"], a2["labels"])),
                         ari_within_r=float(adjusted_rand_score(c["labels"], c2["labels"])),
                         py_clusters=py["n_clusters"], r_clusters=ro["n_clusters"], py_q=py["q"], r_q=ro["q"],
                         py_reference=py["reference_floor"], r_reference=ro["reference_floor"],
                         py_threshold=py["threshold"], r_threshold=ro["threshold"],
                         py_wall=py["wall"], r_wall=ro["wall"]))
    else:
        rows.append(dict(base, comparison="own seeds", py_status=py2["status"], r_status=ro["status"]))
    return rows


if __name__ == "__main__":
    jobs = [("2d", name, "default", 2100) for name in TWO_D]
    jobs += [("2d", name, "reference", 2100) for name in ("gauss3", "hier", "unimodal")]
    jobs += [("example", name, option, 2100) for name in ("hierarchy", "noisy") for option in OPTIONS
             if name == "noisy" or option in ("default", "reference")]
    jobs += [("noisy", spec, option, seed) for spec in NOISY for option in OPTIONS for seed in (2100, 2101)]
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            if (i + 1) % 10 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    rows.sort(key=lambda r: (r["dataset"], r["option"], r["seed"], r["comparison"]))
    save(rows, f"41_cross_language_{args.tag}")
    dump_json({"args": vars(args), "env": env_info()}, RAW / f"41_cross_language_{args.tag}.json")
