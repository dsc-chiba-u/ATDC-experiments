"""High-dimension study, experiment C2 with an existing package: the vertex
values of DADApy (PAk: point-adaptive neighbourhood size with the TWO-NN
intrinsic dimension, Rodriguez et al. 2018; and its k*NN variant) on the
10-NN graph of the estimator, next to the kNN estimate (K = 100) and the
exact density on the same graph and vertices.

The densities are computed by DADApy for all rows (its own neighbour search,
up to 100 neighbours); only the values at the vertices enter the tree.  The
unit of PAk is that of DADApy; the comparison uses the measurements that do
not depend on the unit (best threshold in hindsight, separability, rank
correlation with the true density).

Seeds 1200-1204 (the design is that of 26_hd_decompose.py).

usage: 26b_hd_pak.py [--tag final] [--jobs 12]
"""
import argparse
import subprocess
import tempfile
import warnings
from multiprocessing import Pool
from pathlib import Path

from hd_common import (H, K_GRAPH, RAW, ROOT, TAU_REF, Rep, dump_json, env_info, make_data, make_truth, save, score,
                       spec_tag)

import numpy as np

warnings.filterwarnings("ignore")
DADAPY_PY = ROOT / ".conda-env-dadapy" / "bin" / "python"
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--m", type=int, default=4000)
ap.add_argument("--seed0", type=int, default=1200)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--jobs", type=int, default=12)
ap.add_argument("--tag", default="final")
args = ap.parse_args()
n, K = args.n, 100
SPECS = ([dict(family="type1", core=c, D=d) for c in ("gauss3", "hier") for d in (2, 10, 20, 50)]
         + [dict(family="type2", core=c, J=5, eps=0.3) for c in ("gauss3", "hier")] + [dict(family="blobs", D=20)])


def task(job):
    spec, seed = job
    data = make_data(spec, n, seed)
    truth = make_truth(data)
    L = truth.labels(TAU_REF)
    idx = H.draw_vertices(n, args.m, [seed, 0])
    rp = Rep(data.X, idx, K_max=K, k_max=K_GRAPH)
    g = H.graph_knn(rp.vind, K_GRAPH)
    base = dict(spec=spec_tag(spec), kind=data.kind, dataset=data.name, D=data.X.shape[1], seed=seed, d_hat=rp.d_hat)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(f"{tmp}/X.npy", data.X)
        p = subprocess.run([str(DADAPY_PY), str(ROOT / "benchmarks" / "dadapy_density_worker.py"), f"{tmp}/X.npy",
                            f"{tmp}/o.npz", str(K + 1)], capture_output=True, text=True,
                           env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
        if p.returncode != 0:
            return [dict(base, values="pak", error=p.stderr[-300:])]
        o = np.load(f"{tmp}/o.npz")
        o = {k: o[k] for k in o.files}
    core_lp = data.core.logpdf(data.Z[idx]) if data.kind != "III" else None
    rows = []
    vals = {"knn100": rp.f(K, "auto"), "exact": data.logp[idx], "pak (DADApy)": o["pak"][idx],
            "kstarNN (DADApy)": o["kstarnn"][idx]}
    for name, f in vals.items():
        r = dict(base, values=name, id_2nn=float(o["id"]), kstar_median=float(np.median(o["kstar"])),
                 t_dadapy=float(o["time_pak"]))
        r.update(score(H.VTree(f, g, idx, rp.nearest), truth, L, K=K))
        r.update(H.density_agreement(f, data.logp[idx], core_lp))
        rows.append(r)
    return rows


if __name__ == "__main__":
    jobs = [(s, seed) for s in SPECS for seed in range(args.seed0, args.seed0 + args.seeds)]
    rows = []
    with Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs)):
            rows += r
            print(i + 1, "/", len(jobs), flush=True)
    rows.sort(key=lambda r: (r["spec"], r["seed"], r["values"]))
    save(rows, f"26b_hd_pak_{args.tag}")
    dump_json({"args": vars(args), "env": env_info(), "specs": SPECS,
               "dadapy": subprocess.run([str(DADAPY_PY), "-c", "import dadapy; print(dadapy.__version__)"],
                                        capture_output=True, text=True).stdout.strip()},
              RAW / f"26b_hd_pak_{args.tag}.json")
