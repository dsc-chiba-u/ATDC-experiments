"""Phase A: why AuToMATo was not completed in ten dimensions.

AuToMATo fits GUDHI's ToMATo (its defaults) to 1 000 bootstrap samples of the
data.  This script times that one step -- a default ``Tomato().fit`` on a
bootstrap sample of n rows -- in 2, 5 and 10 dimensions, so that the time of a
whole AuToMATo fit can be stated where it was not waited for
(15_competitors_A.py --only_automato was stopped by hand after 16 of 18 data
sets; the two left are the ten-dimensional ones).

Wall and CPU seconds, with the 1-minute load of the machine: the run was made
on a shared machine and the numbers are upper bounds.

usage: 24_automato_bootstrap.py [--tag main] [--reps 5]
"""
import argparse
import os
import time
import warnings

import numpy as np

from common import D, RAW, dump_json, env_info, save

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main")
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--seed", type=int, default=500)
args = ap.parse_args()

from gudhi.clustering.tomato import Tomato

rows = []
for name in ("gauss3", "hier", "gauss3_noise3", "hier_noise3", "gauss3_noise8", "blobs5_d10"):
    X = D.make(name).sample(args.n, np.random.default_rng(1000 + args.seed))
    rng = np.random.default_rng([args.seed, 24])
    for b in range(args.reps):
        Xb = X[rng.integers(0, len(X), len(X))]          # rows drawn with replacement, as in a bootstrap
        load = os.getloadavg()[0]
        t0, c0 = time.perf_counter(), time.process_time()
        Tomato().fit(Xb)
        rows.append(dict(dataset=name, d=X.shape[1], n=args.n, rep=b, wall=time.perf_counter() - t0,
                         cpu=time.process_time() - c0, load_before=round(load, 2),
                         distinct_rows=int(len(np.unique(Xb, axis=0)))))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    save(rows, f"24_automato_bootstrap_{args.tag}")
dump_json({"args": vars(args), "env": env_info()}, RAW / f"24_automato_bootstrap_{args.tag}.json")
