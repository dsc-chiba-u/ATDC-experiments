"""Software phase: the package on the two real data sets of the earlier studies.

  pbmc68k   68 579 blood cells, 50 principal components of the expression (as distributed
            by the preparation step), 11 annotated cell types, grouped into 5 major classes
  ng20      18 221 newsgroup posts, sentence embeddings with 384 columns, 20 groups, 6 topics

Not a new evaluation of what works: both sets were looked at while the
representations were compared in the high-dimension study (development data
for any recommendation).  This run records what the released interface does
on them - notes and warnings included - and how long it takes.

Fits (Python package ATDC-py; three seeds)
  default                 all defaults
  reference               threshold="reference"
  pca_parallel, pca_mle   the two automatic modes
  pca_manual_Q            pca="manual" with Q components (cells: 5, 10, 20; posts: 10, 50)
  each PCA fit also with threshold="reference"

Columns: status, notes and warnings, intrinsic dimension, components kept,
threshold, reference floor, number of clusters, agreement with the annotated
labels (fine and grouped; the labels are annotations, not density clusters),
agreement between two seeds, time.  The cut table of one fit against the
annotation is written next to it (39_real_<tag>_cuts.csv): which annotated
types are united at each level of the tree.

usage: 39_real.py [--tag main] [--jobs 6]
"""
import argparse
import json
import warnings
from multiprocessing import Pool

from sw_common import PkgWorker, ROOT, vtree

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import RAW, dump_json, env_info, save

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main")
ap.add_argument("--jobs", type=int, default=6)
args = ap.parse_args()
FILES = {"ng20": ("ng20_minilm384.npy", "ng20_labels.npy", "ng20_label_names.json"),
         "pbmc68k": ("pbmc68k_pca50.npy", "pbmc68k_labels.npy", "pbmc68k_label_names.json")}
NG = ["religion", "comp", "comp", "comp", "comp", "comp", "forsale", "rec", "rec", "rec", "rec", "sci", "sci", "sci",
      "sci", "religion", "politics", "politics", "politics", "religion"]
PB = ["myeloid", "B", "progenitor", "T", "T", "T", "T", "NK", "T", "T", "myeloid"]
COARSE = {"ng20": NG, "pbmc68k": PB}
MANUAL = {"ng20": (10, 50), "pbmc68k": (5, 10, 20)}


def load(data):
    fx, fy, fn = FILES[data]
    X = np.load(ROOT / "data" / fx).astype(float)
    y = np.load(ROOT / "data" / fy)
    groups = sorted(set(COARSE[data]))
    yc = np.array([groups.index(COARSE[data][v]) for v in y])
    return X, y, yc, json.load(open(ROOT / "data" / fn)), groups


def fits(data):
    out = {"default": {}, "reference": {"threshold": "reference"}}
    for name, extra in (("pca_parallel", {"pca": "parallel"}), ("pca_mle", {"pca": "mle"}),
                        *((f"pca_manual_{q}", {"pca": "manual", "n_components": q}) for q in MANUAL[data])):
        out[name] = extra
        out[name + "_reference"] = dict(extra, threshold="reference")
    return out


def task(job):
    data, name, extra = job
    X, y, yc, names, groups = load(data)
    worker = PkgWorker()
    worker.set_data(X)
    rows, labels, cuts = [], [], []
    for seed in (2200, 2201, 2202):
        rec, arr = worker.fit(random_state=seed, **extra)
        r = dict(data=data, fit=name, seed=seed, n=len(X), D=X.shape[1], status=rec["status"],
                 reason=rec.get("reason", "")[:200], wall=rec.get("wall"))
        if arr is not None:
            lab = arr["labels"]
            labels.append(lab)
            r.update(n_clusters=rec["n_clusters"], threshold=rec["threshold"], noise_floor=rec["noise_floor"],
                     reference_floor=rec["reference_floor"], reference_time=rec["reference_time"],
                     intrinsic_dim=rec["intrinsic_dim"], q=rec["q"], pca_time=rec["pca_time"],
                     n_features=rec["n_features"], n_peaks=rec["n_peaks"],
                     diagnostics=" ".join(rec["diagnostics"]), rss_peak_mb=rec["rss_peak_mb"],
                     ari_fine=float(adjusted_rand_score(y, lab)), nmi_fine=float(normalized_mutual_info_score(y, lab)),
                     ari_grouped=float(adjusted_rand_score(yc, lab)),
                     nmi_grouped=float(normalized_mutual_info_score(yc, lab)),
                     largest_cluster_share=float(np.bincount(lab).max() / len(lab)))
            if seed == 2200:                                 # the hierarchy against the annotation
                vt = vtree(arr)
                finite = np.sort(vt.tree.persistence)[::-1]
                for k in range(1, min(12, len(finite) + 1) + 1):
                    tau = float(finite[k - 2]) if k >= 2 else float(finite[0]) * 2 if len(finite) else 1.0
                    vl = vt.vertex_labels(tau)[0][arr["nearest"]]
                    for c in np.unique(vl):
                        inside = vl == c
                        share = np.bincount(y[inside], minlength=len(names)) / np.bincount(y, minlength=len(names))
                        cuts.append(dict(data=data, fit=name, n_clusters=int(vl.max() + 1), threshold=tau,
                                         cluster=int(c), rows=int(inside.sum()),
                                         **{names[j]: round(float(share[j]), 3) for j in range(len(names))}))
        rows.append(r)
    if len(labels) >= 2:
        rep = float(np.mean([adjusted_rand_score(labels[i], labels[j]) for i in range(len(labels))
                             for j in range(i + 1, len(labels))]))
        for r in rows:
            r["ari_between_seeds"] = rep
    worker.close()
    return rows, cuts


if __name__ == "__main__":
    jobs = [(data, name, extra) for data in FILES for name, extra in fits(data).items()]
    rows, cuts = [], []
    with Pool(args.jobs) as pool:
        for r, c in pool.imap_unordered(task, jobs):
            rows += r
            cuts += c
            print(len(rows), flush=True)
    rows.sort(key=lambda r: (r["data"], r["fit"], r["seed"]))
    save(rows, f"39_real_{args.tag}")
    save(sorted(cuts, key=lambda r: (r["data"], r["fit"], r["n_clusters"], r["cluster"])), f"39_real_{args.tag}_cuts")
    dump_json({"args": vars(args), "env": env_info()}, RAW / f"39_real_{args.tag}.json")
