"""Runs the Python package ``atdc`` (ATDC-py) once, in a fresh process, for
the cost benchmark and the cross-language comparison.  Counterpart of
r/pkg_worker.R with the same arguments and the same output files.

usage: /path/to/ATDC-py/.venv/bin/python pkg_once.py data.bin n d args.json out_prefix
"""
import json
import sys
import time
import warnings

import numpy as np

t0 = time.perf_counter()
n, d = int(sys.argv[2]), int(sys.argv[3])
X = np.ascontiguousarray(np.fromfile(sys.argv[1], dtype=np.float64).reshape((n, d), order="F"))
t_read = time.perf_counter() - t0

import atdc  # noqa: E402
from atdc import ATDC, PCASelectionError  # noqa: E402

args = json.load(open(sys.argv[4]))
save = bool(args.pop("save", False))
if args.get("vertices") is not None:
    args["vertices"] = np.asarray(args["vertices"], dtype=np.int64) - 1          # the file is 1-based
if "seed" in args:
    args["random_state"] = args.pop("seed")
rec = {"status": "ok", "language": "Python", "version": atdc.__version__}
warnings.simplefilter("ignore")
t0, c0 = time.perf_counter(), time.process_time()
try:
    model = ATDC(**args).fit(X)
except PCASelectionError as e:
    rec.update(status="pca_failed", reason=e.result.reason[:300])
    model = None
except Exception as e:                                   # recorded by the caller
    rec.update(status="error", reason=repr(e)[:300])
    model = None
rec["wall"] = time.perf_counter() - t0
rec["cpu"] = time.process_time() - c0            # CPU seconds of the fit (less sensitive to a loaded machine)
if model is not None:
    hwm = [line for line in open("/proc/self/status") if line.startswith("VmHWM")][0]
    tree = model.tree_
    fin = lambda v: [None if not np.isfinite(x) else float(x) for x in v]      # noqa: E731
    rec.update(
        n_clusters=model.n_clusters_, threshold=model.threshold_, noise_floor=model.noise_floor_,
        intrinsic_dim=model.intrinsic_dim_, dim=model.dim_, n_features=model.n_features_,
        n_vertices=model.n_vertices_, n_neighbors=model.n_neighbors_, n_peaks=tree.n_peaks, seed=str(model.seed_),
        timings={k: float(v) for k, v in model.timings_.items()},
        diagnostics=[x["code"] for x in model.diagnostics_], t_read=t_read,
        rss_peak_mb=int("".join(c for c in hwm if c.isdigit())) / 1024.0,
        q=None if model.pca_ is None else model.pca_.n_components,
        pca_time=None if model.pca_ is None else float(model.pca_.elapsed),
        reference_floor=None if model.reference_ is None else model.reference_.floor,
        reference_values=None if model.reference_ is None else model.reference_.values.tolist(),
        reference_time=None if model.reference_ is None else float(model.reference_.elapsed),
        prominence=fin(tree.prominence[:30]), peak_rows=(model.peaks_["row"].to_numpy()[:30] + 1).tolist(),
        peak_height=fin(tree.height[:30]), peak_saddle=fin(tree.saddle[:30]))
    if save:
        (model.labels_ + 1).astype(np.int32).tofile(sys.argv[5] + "_labels.bin")
        model.vertices_["density"].to_numpy().astype(np.float64).tofile(sys.argv[5] + "_density.bin")
        (model.vertex_indices_ + 1).astype(np.int32).tofile(sys.argv[5] + "_vertices.bin")
json.dump(rec, open(sys.argv[5] + ".json", "w"))
