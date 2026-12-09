"""Helpers of the software phase (benchmarks 36-39): the packages are called
as installed software, in processes of their own.

``hd_common`` (and through it ``common``) must be imported first: it sets the
thread limits before numpy is loaded.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from hd_common import H, K_GRAPH, ROOT, TAU_REF, make_data, make_truth, score  # noqa: F401, I001

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import D, compute_truth

PKG_PY = ROOT.parent / "ATDC-py" / ".venv" / "bin" / "python"
RSCRIPT = ROOT / ".conda-env-r" / "bin" / "Rscript"
WORKER = Path(__file__).with_name("pkg_worker.py")
ENV1 = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg", "PYTHONPATH": ""}


class PkgWorker:
    """A process of the ATDC-py environment that fits ``atdc.ATDC`` on request."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="atdc_bench_")
        self.proc = subprocess.Popen([str(PKG_PY), str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, env=ENV1, cwd=self.tmp.name)
        self.info = json.loads(self.proc.stdout.readline())
        self._x = None
        self._n = 0

    def set_data(self, X):
        self._n += 1
        self._x = os.path.join(self.tmp.name, f"x{self._n}.npy")
        np.save(self._x, np.ascontiguousarray(X, dtype=float))

    def fit(self, **args):
        """Returns (record, arrays or None)."""
        out = os.path.join(self.tmp.name, "out.npz")
        self.proc.stdin.write(json.dumps({"x": self._x, "out": out, "args": args}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("package worker died: " + str(self.proc.poll()))
        rec = json.loads(line)
        if rec["status"] != "ok":
            return rec, None
        with np.load(out) as z:
            return rec, {k: z[k] for k in z.files}

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        finally:
            self.tmp.cleanup()


def vtree(arrays):
    """The research-code tree object (for the tree metrics) from the package's
    vertex densities, graph and row-to-vertex map."""
    return H.VTree(arrays["density"], arrays["edges"], arrays["vertex_indices"], arrays["nearest"])


def label_scores(labels, L, prefix=""):
    """Partition-level scores of any method; -1 is a noise label."""
    labels = np.asarray(labels)
    keep = labels >= 0
    out = {"n_est": int(len(np.unique(labels[keep]))), "frac_noise": float(1.0 - keep.mean()),
           "ari": float(adjusted_rand_score(L, labels)), "nmi": float(normalized_mutual_info_score(L, labels)),
           "ari_nonnoise": float(adjusted_rand_score(L[keep], labels[keep])) if keep.sum() > 1 else np.nan}
    return {prefix + k: v for k, v in out.items()}


def group_detected(labels, member, share=0.5):
    """Is the group ``member`` (boolean) found as a cluster of its own?  Jaccard
    index of the group with the estimated cluster that holds most of it."""
    labels = np.asarray(labels)
    inside = labels[member]
    inside = inside[inside >= 0]
    if inside.size == 0:
        return 0.0, False
    values, counts = np.unique(inside, return_counts=True)
    c = values[np.argmax(counts)]
    jac = counts.max() / float(member.sum() + np.sum(labels == c) - counts.max())
    return float(jac), bool(jac >= share)


# Structures of section 8 of the development plan -> data sets (2-D unless stated).
STRUCTURES = {
    "1 spherical, equal density": ["gauss3", "gauss3_close"],
    "2 non-convex": ["moons", "circles"],
    "3 unequal density": ["density2", "hetero"],
    "4 unequal size": ["sizes3"],
    "5 small group": ["rare05", "rare1", "rare2", "rare5"],
    "6 several peaks and passes": ["many16", "gauss3_border"],
    "7 hierarchy": ["hier"],
    "8 unimodal": ["unimodal", "banana"],
    "9 noise only": ["uniform"],
}
NOISE_DIMS = [dict(family="type1", core=c, D=d, rotate=True) for c in ("gauss3", "hier") for d in (10, 20, 50)]


def make_2d(name, n, seed):
    """A 2-D data set of ``atdc.datasets`` as an HDData record (Z = X), and the
    generating group of every row (None for the uniform box).  The groups are
    the mixture components, merged for the curved data sets (two moons, two
    rings, one banana); they are a secondary reference: the target of a
    density tree is the tree of the true density, not the components."""
    dist = D.make(name)
    rng = np.random.default_rng(1000 + int(seed))
    if isinstance(dist, D.GMM):                       # the draw of GMM.sample, keeping the components
        comp = rng.choice(len(dist.weights), size=n, p=dist.weights)
        X = dist.means[comp] + rng.normal(size=(n, dist.dim)) * np.sqrt(dist.var[comp])
        if name == "moons":
            comp = (comp >= 120).astype(int)
        elif name == "circles":
            comp = (comp >= 240).astype(int)
        elif name == "banana":
            comp = np.zeros(n, dtype=int)
    else:
        X, comp = dist.sample(n, rng), None
    return H.HDData(name, "I", X, X, dist, dist.logpdf(X), dict(D=2, unit=1.0)), comp


def run_once(language, X, args, save=False, timeout=7200, workdir=None, data_file=None):
    """One fit of a package in a fresh process (``language``: "python" or "r").

    ``args`` uses the argument names of the specification with ``seed`` for
    the seed and 1-based ``vertices``.  Returns (record, arrays or None); the
    record has ``wall`` (the fit alone), ``rss_peak_mb`` (peak resident
    memory of the process, data included), the stage times and summary
    values.  ``process_wall`` is the whole process including start-up and
    reading the data.
    """
    import time

    own = workdir is None
    tmp = tempfile.TemporaryDirectory(prefix="atdc_once_") if own else None
    wd = tmp.name if own else workdir
    try:
        n, d = X.shape
        if data_file is None:
            data_file = os.path.join(wd, "x.bin")
            np.asfortranarray(X, dtype=np.float64).T.tofile(data_file)      # column-major
        prefix = os.path.join(wd, f"out_{language}")
        with open(os.path.join(wd, "args.json"), "w") as fh:
            json.dump(dict(args, save=save), fh)
        if language == "python":
            cmd = [str(PKG_PY), str(Path(__file__).with_name("pkg_once.py"))]
        else:
            cmd = [str(RSCRIPT), str(Path(__file__).parent / "r" / "pkg_worker.R")]
        cmd += [data_file, str(n), str(d), os.path.join(wd, "args.json"), prefix]
        env = dict(ENV1, PATH=f"{RSCRIPT.parent}:/usr/bin:/bin")
        t0 = time.perf_counter()
        try:
            done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "process_wall": float(timeout)}, None
        wall = time.perf_counter() - t0
        if not os.path.exists(prefix + ".json"):
            return {"status": "crashed", "reason": (done.stderr or "")[-300:], "process_wall": wall}, None
        rec = json.load(open(prefix + ".json"))
        rec["process_wall"] = wall
        arrays = None
        if save and rec["status"] == "ok":
            arrays = {"labels": np.fromfile(prefix + "_labels.bin", dtype=np.int32),
                      "density": np.fromfile(prefix + "_density.bin", dtype=np.float64),
                      "vertices": np.fromfile(prefix + "_vertices.bin", dtype=np.int32)}
        return rec, arrays
    finally:
        if own:
            tmp.cleanup()
