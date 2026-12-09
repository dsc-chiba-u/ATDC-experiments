"""Tables of the software phase (packages ATDC-py / ATDC-r) from results/raw/35*-39*.

Writes results/summary/S_*.  Earlier outputs are not touched.  Each block is
skipped when its raw file is missing.

usage: 40_report_S.py
"""
import pandas as pd

from common import RAW, SUMMARY


def read(name):
    p = RAW / f"{name}.csv"
    if not p.exists():
        print("missing", p.name)
        return None
    return pd.read_csv(p)


def out(df, name, index=True):
    df.to_csv(SUMMARY / f"S_{name}.csv", index=index)
    print("wrote", f"S_{name}.csv", df.shape)


# ---- 35: development run behind the definition of pca="parallel" and pca="mle" (specification 4.4, 4.5)
d = read("35_pca_selection_dev")
if d is not None:
    rules = ["none", "oracle", "mp", "pa_perm", "pa_mean", "pa_norm", "pa_iso", "pa_corr", "mle"]
    s = d[d.kind.isin(["I", "II"])].copy()
    noise = s["noise"].fillna("iso") if "noise" in s else "iso"
    s["condition"] = ("I " + noise + " sigma=" + s["sigma"].fillna(1.0).astype(str)
                      + s["rotate"].fillna(False).map({True: " rotated", False: " axis-aligned"}))
    s.loc[s.kind == "II", "condition"] = "II sheet eps=" + s["eps"].astype(str)
    s["right"] = s.q == s.q_true
    s["failed"] = s.status != "ok"
    g = s.groupby(["condition", "rule"]).agg(n=("q", "size"), q_right=("right", "mean"), failed=("failed", "mean"),
                                             ari=("ari", "mean"), t_select=("t_select", "median"))
    out(g.reindex(rules, level=1).round(3), "35_pca_selection_dev_by_condition")
    q = d.groupby(["spec", "rule"])["q"].agg(["min", "max"]).unstack().reindex(columns=rules, level=1)
    out(q, "35_pca_selection_dev_q")
    one = d[d.kind == "one"].groupby(["dataset", "rule"]).agg(q_min=("q", "min"), q_max=("q", "max"),
                                                             clusters=("n_est", "mean"))
    out(one.round(2), "35_pca_selection_dev_one_gaussian")
    real = d[d.kind == "real"][["dataset", "D", "n", "rule", "q", "t_select"]]
    out(real.round(2), "35_pca_selection_dev_real", index=False)
