"""DADApy densities for the high-dimension study (separate numpy<2 environment).

usage: dadapy_density_worker.py X.npy out.npz maxk
Writes the PAk and the k*NN log-densities of every row, their errors, the
selected neighbourhood sizes and the TWO-NN intrinsic dimension.
"""
import sys
import time

import numpy as np
from dadapy import Data

x_path, out_path, maxk = sys.argv[1], sys.argv[2], int(sys.argv[3])
X = np.load(x_path)
t0 = time.perf_counter()
d = Data(X, verbose=False, n_jobs=1)
d.compute_distances(maxk=maxk)
d.compute_id_2NN()
d.compute_density_PAk()
pak, pak_err, kstar = np.array(d.log_den), np.array(d.log_den_err), np.array(d.kstar)
t1 = time.perf_counter()
d.compute_density_kstarNN()
np.savez(out_path, pak=pak, pak_err=pak_err, kstar=kstar, kstarnn=np.array(d.log_den), id=float(d.intrinsic_dim),
         time_pak=t1 - t0, time_all=time.perf_counter() - t0)
