"""Runs the Python package ``atdc`` (ATDC-py) for the benchmark scripts.

Executed by the Python of the ATDC-py environment, never imported: the
research code of this repository is also called ``atdc``, so the package is
used in a process of its own.  One JSON object per input line:

  {"x": "data.npy", "out": "result.npz", "args": {constructor arguments},
   "extra": ["reference"]}

and one JSON object per output line (status, times, peak memory, threshold,
intrinsic dimension, number of components, diagnostics).  The arrays that the
scoring needs (vertex rows, vertex densities, graph edges, nearest vertex of
every row, labels) are written to ``out``.

usage (by sw_common.PkgWorker): /path/to/ATDC-py/.venv/bin/python pkg_worker.py
"""
import json
import resource
import sys
import time
import warnings

import numpy as np

import atdc
from atdc import ATDC, PCASelectionError

print(json.dumps({"ready": True, "version": atdc.__version__, "spec": atdc.SPEC_VERSION}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    X = np.load(job["x"])
    args = dict(job["args"])
    if args.get("vertices") is not None:
        args["vertices"] = np.asarray(args["vertices"], dtype=np.int64)
    rec = {"status": "ok"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        try:
            model = ATDC(**args).fit(X)
        except PCASelectionError as e:
            rec = {"status": "pca_failed", "reason": e.result.reason, "wall": time.perf_counter() - t0}
            print(json.dumps(rec), flush=True)
            continue
        except Exception as e:                       # recorded by the caller, never dropped
            rec = {"status": "error", "reason": repr(e)[:300], "wall": time.perf_counter() - t0}
            print(json.dumps(rec), flush=True)
            continue
        rec["wall"] = time.perf_counter() - t0
    tree = model.tree_
    np.savez(job["out"], vertex_indices=model.vertex_indices_, density=model.vertices_["density"].to_numpy(),
             edges=tree.edges, nearest=model._nearest, labels=model.labels_,
             prominence=tree.prominence, peak_row=model.peaks_["row"].to_numpy())
    rec.update(
        n_clusters=model.n_clusters_, threshold=model.threshold_, threshold_method=model.threshold_method_,
        noise_floor=model.noise_floor_, intrinsic_dim=model.intrinsic_dim_, dim=model.dim_,
        n_features=model.n_features_, n_neighbors=model.n_neighbors_, n_vertices=model.n_vertices_,
        n_peaks=tree.n_peaks, n_roots=tree.n_roots, seed=str(model.seed_),
        timings={k: float(v) for k, v in model.timings_.items()},
        diagnostics=[d["code"] for d in model.diagnostics_], warnings=len(caught),
        rss_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        q=None if model.pca_ is None else model.pca_.n_components,
        pca_time=None if model.pca_ is None else float(model.pca_.elapsed),
        reference_floor=None if model.reference_ is None else model.reference_.floor,
        reference_time=None if model.reference_ is None else float(model.reference_.elapsed))
    print(json.dumps(rec), flush=True)
