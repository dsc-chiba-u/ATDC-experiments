"""Numbers quoted in the manuscript, computed from the raw result tables.

Writes numbers.tex (one \\newcommand per number) and numbers.md (the same
values with their meaning, for checking the text against the tables).  No
number in the manuscript is typed by hand.

usage: python make_numbers.py [--tag36 final]      (any Python with pandas)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parent.parent / "results" / "raw"
ap = argparse.ArgumentParser()
ap.add_argument("--tag36", default="final")
args = ap.parse_args()
numbers = []          # (macro, value as text, meaning)


def add(name, value, meaning, fmt="{:.2f}"):
    text = fmt.format(value) if isinstance(value, (float, np.floating)) else str(value)
    numbers.append((name, text, meaning))


def read(name):
    path = RAW / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------- 36: structures
d = read(f"36_structure_{args.tag36}")
if d is not None:
    d["m"] = d.method + ":" + d.setting.where(d.setting.isin(["default", "best", "true_k", "silhouette_k"]), "grid")
    d.loc[(d.method == "hdbscan") & (d.default == 0.5), "m"] = "hdbscan:rule"
    d["s"] = d.structure.str.split().str[0].astype(int)
    d["right"] = d.n_est == d.n_true
    add("nSeeds", d.seed.nunique(), "seeds per data set (36)", "{}")
    add("nDatasets", d.dataset.nunique(), "data sets (36)", "{}")

    def mean(m, column="ari", **where):
        s = d[d.m == m]
        for k, v in where.items():
            s = s[s[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
        return float(s[column].astype(float).mean())

    compact = ["gauss3", "gauss3_close", "density2", "hetero", "sizes3", "rare05", "rare1", "rare2", "rare5",
               "many16", "hier"]
    per = d[d.dataset.isin(compact)].groupby(["dataset", "m"])["ari"].mean().unstack()
    for m, tag in (("atdc:default", "Atdc"), ("tomato:default", "Tomato"), ("hdbscan:rule", "HdbRule"),
                   ("hdbscan:best", "HdbBest"), ("kmeans:true_k", "KmTrue"), ("kmeans:silhouette_k", "KmSil")):
        add(f"compactMin{tag}", float(per[m].min()), f"smallest data-set mean ARI of {m} over the compact structures")
        add(f"compactMax{tag}", float(per[m].max()), f"largest data-set mean ARI of {m} over the compact structures")
        add(f"compactMean{tag}", float(per[m].mean()), f"mean ARI of {m} over the compact structures (1, 3-7)")
    for ds in ("moons", "circles", "hier", "many16", "gauss3_close", "sizes3", "density2", "gauss3_border"):
        for m, tag in (("atdc:default", "Atdc"), ("atdc:best", "AtdcBest"), ("tomato:default", "Tomato"),
                       ("hdbscan:rule", "HdbRule"), ("hdbscan:best", "HdbBest"), ("kmeans:true_k", "KmTrue"),
                       ("kmeans:silhouette_k", "KmSil")):
            add(f"{ds.replace('_', '').replace('3', 'Three').replace('16', 'Sixteen').replace('2', 'Two')}{tag}",
                mean(m, dataset=ds), f"mean ARI of {m} on {ds}")
    one = ["unimodal", "banana", "uniform"]
    for m, tag in (("atdc:default", "Atdc"), ("tomato:default", "Tomato"), ("hdbscan:rule", "HdbRule"),
                   ("hdbscan:default", "HdbDefault"), ("kmeans:silhouette_k", "KmSil")):
        add(f"oneCluster{tag}", 100 * mean(m, "right", dataset=one), f"% of runs on unimodal / noise data in which {m} reports one cluster", "{:.0f}")
    for ds in ("rare05", "rare1"):
        for m, tag in (("atdc:default", "Atdc"), ("hdbscan:rule", "HdbRule"), ("kmeans:true_k", "KmTrue"),
                       ("kmeans:silhouette_k", "KmSil"), ("tomato:default", "Tomato")):
            add(f"{ds.replace('05', 'Half').replace('1', 'One')}Found{tag}", 100 * mean(m, "found_small", dataset=ds),
                f"% of runs in which {m} finds the small group of {ds}", "{:.0f}")
    add("hierMergeOrder", mean("atdc:default", "triplet_recall", dataset="hier"), "merge-order recall of atdc on hier")
    add("hierTreeExact", 100 * mean("atdc:default", "exact", dataset="hier"), "% of runs with exactly the true peaks on hier", "{:.0f}")
    add("compactTreeExact", 100 * mean("atdc:default", "exact", dataset=compact), "% of runs with exactly the true peaks, compact structures", "{:.0f}")
    add("compactPeakF", mean("atdc:default", "f1", dataset=compact), "peak F1 of atdc, compact structures")
    add("compactDepthErr", mean("atdc:default", "depth_mae", dataset=[c for c in compact if c != "hetero"]),
        "mean absolute error of saddle depths (log-density), compact structures without hetero")
    two_d = d[d.D == 2]
    add("repeatAtdc", float(two_d[two_d.m == "atdc:default"].ari_repeat.mean()), "ARI between two seeds of atdc, 2-D data sets")
    add("countRightAtdc", 100 * float(two_d[two_d.m == "atdc:default"].right.mean()), "% of 2-D runs with the true number of clusters, atdc", "{:.0f}")
    add("countRightTomato", 100 * float(two_d[two_d.m == "tomato:default"].right.mean()), "% of 2-D runs with the true number, tomato", "{:.0f}")
    add("countRightHdbRule", 100 * float(two_d[two_d.m == "hdbscan:rule"].right.mean()), "% of 2-D runs with the true number, hdbscan rule", "{:.0f}")
    add("countRightKmSil", 100 * float(two_d[two_d.m == "kmeans:silhouette_k"].right.mean()), "% of 2-D runs with the true number, k-means silhouette", "{:.0f}")
    for D, tag in ((10, "Ten"), (20, "Twenty"), (50, "Fifty")):
        for m, mt in (("atdc:default", "Raw"), ("atdc_ref:default", "Ref"), ("atdc_pca_mle:default", "Mle"),
                      ("atdc_pca_parallel:default", "Par"), ("atdc_pca_manual:default", "Man"),
                      ("tomato:default", "Tomato"), ("hdbscan:best", "HdbBest"), ("kmeans:true_k", "KmTrue")):
            add(f"cols{tag}{mt}", mean(m, s=10, D=D), f"mean ARI of {m} with {D} columns (2 carry structure)")
        s = d[(d.m == "atdc:default") & (d.s == 10) & (d.D == D)]
        add(f"cols{tag}Flagged", 100 * float(s.diagnostics.fillna("").str.contains("intrinsic_dim").mean()),
            f"% of raw fits with {D} columns that carry a dimension note or warning", "{:.0f}")
        add(f"cols{tag}Dim", float(s.intrinsic_dim.mean()), f"mean estimated intrinsic dimension, {D} columns", "{:.1f}")

# ---------------------------------------------------------------- 38: PCA modes
d = read("38_pca_rules_final")
if d is not None:
    d["failed"] = d.status != "ok"
    d["ari"] = d.ari_package_labels                       # the package's own partition
    d["right"] = (d.q == d.q_true) & ~d.failed
    known = d[d.q_true.notna()]

    def share(mode, column="right", **where):
        s = known[known["mode"] == mode]
        for k, v in where.items():
            s = s[s[k].isin(v if isinstance(v, (list, tuple)) else [v])]
        return 100 * float(s[column].mean())

    for cond, tag in (("gap 0.5", "Half"), ("gap 1", "One"), ("gap 2.0", "Two"), ("gap 4.0", "Four")):
        for mode, mt in (("parallel", "Par"), ("parallel_std", "ParStd"), ("mle", "Mle")):
            add(f"pcaRight{tag}{mt}", share(mode, condition=cond, rotate=True),
                f"% of runs with the true number of components, {mode}, noise sd x{cond[4:]}, rotated", "{:.0f}")
            add(f"pcaAri{tag}{mt}", float(known[(known["mode"] == mode) & (known.condition == cond) & (known.rotate == True)].ari.mean()),  # noqa: E712
                f"mean ARI after {mode}, noise sd x{cond[4:]}, rotated (failed selections excluded)")
        add(f"pcaAri{tag}None", float(known[(known["mode"] == "none") & (known.condition == cond) & (known.rotate == True)].ari.mean()),  # noqa: E712
            f"mean ARI without reduction, noise sd x{cond[4:]}, rotated")
        add(f"pcaAri{tag}Manual", float(known[(known["mode"] == "manual") & (known.condition == cond) & (known.rotate == True)].ari.mean()),  # noqa: E712
            f"mean ARI with the true number, noise sd x{cond[4:]}, rotated")
    add("pcaAxisParFailed", share("parallel", "failed", condition=["gap 0.5", "gap 1", "gap 2.0"], rotate=False),
        "% of runs in which parallel analysis selects nothing: structure in two uncorrelated columns", "{:.0f}")
    add("pcaAxisMleRight", share("mle", condition=["gap 0.5", "gap 1"], rotate=False),
        "% right, mle, structure in two uncorrelated columns, noise sd <= cluster scale", "{:.0f}")
    one = d[d.condition == "one Gaussian"]
    add("pcaOneParFailed", 100 * float(one[one["mode"] == "parallel"].failed.mean()), "% of one-Gaussian runs in which parallel selects nothing", "{:.0f}")
    add("pcaOneMleQ", float(one[one["mode"] == "mle"].q.median()), "median number selected by mle on one Gaussian", "{:.0f}")
    add("pcaSecondsPar", float(d[(d["mode"] == "parallel") & (d.D == 50)].pca_time.median()), "median seconds of parallel analysis, 20000 x 50 (under load)", "{:.1f}")
    add("pcaSecondsMle", float(d[(d["mode"] == "mle") & (d.D == 50)].pca_time.median()), "median seconds of the mle step, 20000 x 50 (under load)", "{:.2f}")

# ---------------------------------------------------------------- 37: cost
d, idle = read("37_cost_main"), True
if d is None:
    d, idle = read("37_cost_loaded"), False      # measured under load: CPU seconds of the fit, an upper bound
if d is not None:
    new = read("37_cost_v091") if idle else None  # the packages alone, version 0.9.1 (see 40_report_S.py)
    if new is not None:
        d = pd.concat([d[~d.method.str.startswith("atdc")], new], ignore_index=True)
        add("packageVersion", str(new.version.dropna().iloc[0]), "version of the packages in the cost run")
    ok = d[d.status == "ok"].copy()
    ok["seconds"] = ok.wall if idle else ok.cpu
    add("costCondition", "wall time on an idle machine" if idle else "CPU time, measured while other jobs ran",
        "what the cost numbers are")

    def cost(method, n, dd, column="seconds"):
        s = ok[(ok.method == method) & (ok.n == n) & (ok.d == dd)]
        return float(s[column].median()) if len(s) else float("nan")

    for n, nt in ((10 ** 4, "TenK"), (10 ** 5, "HundredK"), (10 ** 6, "Million")):
        for dd, dt in ((2, "Two"), (10, "Ten"), (50, "Fifty")):
            for method, mt in (("atdc_py", "Py"), ("atdc_r", "R"), ("tomato", "Tomato"), ("hdbscan", "Hdb"),
                               ("kmeans", "Km"), ("atdc_py_reference", "PyRef"), ("atdc_py_pca_mle", "PyMle"),
                               ("atdc_py_pca_parallel", "PyPar")):
                v = cost(method, n, dd)
                if np.isfinite(v):
                    add(f"wall{nt}{dt}{mt}", v, f"median seconds, {method}, {n} x {dd}",
                        "{:.2f}" if v < 1 else "{:.1f}" if v < 100 else "{:.0f}")
            for method, mt in (("atdc_py", "Py"), ("atdc_r", "R"), ("tomato", "Tomato"), ("hdbscan", "Hdb")):
                v = cost(method, n, dd, "rss_peak_mb")
                if np.isfinite(v):
                    add(f"mem{nt}{dt}{mt}", v / 1024, f"peak memory GB, {method}, {n} x {dd}", "{:.2f}")
    add("costLoadMax", float(ok.load_before.max()), "largest load average before a timed run", "{:.0f}")
    for dd, dt in ((2, "Two"), (10, "Ten"), (50, "Fifty")):
        for method, mt in (("atdc_py", "Py"), ("atdc_r", "R")):
            add(f"growth{dt}{mt}", cost(method, 10 ** 6, dd) / cost(method, 10 ** 5, dd),
                f"time for a million rows over time for 100 000 rows, {method}, {dd} columns", "{:.0f}")
    growth = [cost(method, 10 ** 6, dd) / cost(method, 10 ** 5, dd) for method in ("atdc_py", "atdc_r")
              for dd in (2, 10, 50)]
    add("growthMin", float(min(growth)), "smallest factor in time from 100 000 to a million rows, both packages", "{:.0f}")
    add("growthMax", float(max(growth)), "largest factor in time from 100 000 to a million rows, both packages", "{:.0f}")
    add("speedHdbTen", cost("hdbscan", 10 ** 5, 10) / cost("atdc_py", 10 ** 5, 10),
        "HDBSCAN over atdc_py, 100 000 x 10", "{:.0f}")
    add("speedTomatoTen", cost("tomato", 10 ** 5, 10) / cost("atdc_py", 10 ** 5, 10),
        "ToMATo on all rows over atdc_py, 100 000 x 10", "{:.0f}")
    add("speedTomatoFifty", cost("tomato", 10 ** 5, 50) / cost("atdc_py", 10 ** 5, 50),
        "ToMATo on all rows over atdc_py, 100 000 x 50", "{:.0f}")
    add("refOverFit", float(np.median([cost("atdc_py_reference", n, dd) / cost("atdc_py", n, dd)
                                       for n in (10 ** 4, 10 ** 5) for dd in (2, 10, 50)])),
        "reference threshold over default fit, median of six sizes", "{:.0f}")
    # sentences of the manuscript that are words, not macros: they must stay true
    if idle:
        assert max(cost("atdc_py", 10 ** 6, 10), cost("atdc_r", 10 ** 6, 10)) < 60, "abstract: less than a minute"
        assert cost("atdc_py_pca_mle", 10 ** 6, 50) < cost("atdc_py", 10 ** 6, 50), "PCA mode lowers the cost"
        assert max(growth) <= 12, "the time grows about in proportion to the number of rows"
        assert cost("kmeans", 10 ** 6, 50) < cost("atdc_py", 10 ** 6, 50), "k-means is faster in many columns"

# ---------------------------------------------------------------- 41: cross-language
d = read("41_cross_language_v091")              # packages 0.9.1; "main" is the same comparison with 0.9.0
if d is None:
    d = read("41_cross_language_main")
if d is not None:
    same = d[(d.comparison == "same vertices") & (d.py_status == "ok") & (d.r_status == "ok")]
    det = same[same.option != "reference"]            # nothing random is left once the vertices are given
    ref = same[same.option == "reference"]            # the reference samples come from each language's generator
    add("xlFits", len(det), "fits compared with the same vertices (defaults and the three PCA modes)", "{}")
    add("xlIdentical", int(det.labels_identical.sum()), "of them with identical labels", "{}")
    add("xlDatasets", det.dataset.nunique(), "data sets in that comparison", "{}")
    add("xlDensity", float(det.max_density_diff.max()), "largest difference of a vertex density", "{:.0e}")
    add("xlSameQ", int((det.py_q.fillna(-1) == det.r_q.fillna(-1)).sum()), "fits with the same number of components", "{}")
    add("xlRefFits", len(ref), "fits with the reference threshold and the same vertices", "{}")
    add("xlRefIdentical", int(ref.labels_identical.sum()), "of them with identical labels", "{}")
    own = d[(d.comparison == "own seeds") & d.ari.notna()]
    add("xlOwnBetween", float(own.ari.mean()), "mean ARI between the languages, own generators")
    add("xlOwnWithinPy", float(own.ari_within_py.mean()), "mean ARI between two seeds, Python")
    add("xlOwnWithinR", float(own.ari_within_r.mean()), "mean ARI between two seeds, R")

# ---------------------------------------------------------------- 39: real data
d = read("39_real_main")
if d is not None:
    g = d[d.status == "ok"].groupby(["data", "fit"]).mean(numeric_only=True)
    for data, dt in (("pbmc68k", "Cells"), ("ng20", "Posts")):
        for fit, ft in (("default", "Default"), ("reference", "Reference"), ("pca_mle", "Mle"),
                        ("pca_mle_reference", "MleRef"), ("pca_parallel", "Par"), ("pca_manual_5", "ManFive"),
                        ("pca_manual_10", "ManTen"), ("pca_manual_10_reference", "ManTenRef")):
            if (data, fit) in g.index:
                r = g.loc[(data, fit)]
                add(f"real{dt}{ft}Clusters", float(r.n_clusters), f"mean number of clusters, {data}, {fit}", "{:.0f}")
                add(f"real{dt}{ft}Grouped", float(r.ari_grouped), f"ARI with the grouped annotation, {data}, {fit}")
                add(f"real{dt}{ft}Fine", float(r.ari_fine), f"ARI with the fine annotation, {data}, {fit}")
                add(f"real{dt}{ft}Dim", float(r.intrinsic_dim), f"estimated intrinsic dimension, {data}, {fit}", "{:.1f}")
                add(f"real{dt}{ft}Seeds", float(r.ari_between_seeds), f"ARI between seeds, {data}, {fit}")
                if np.isfinite(r.q):
                    add(f"real{dt}{ft}Q", float(r.q), f"components kept, {data}, {fit}", "{:.0f}")

lines = [f"\\newcommand{{\\{name}}}{{{value}}}  % {meaning}" for name, value, meaning in numbers]
(HERE / "numbers.tex").write_text("% Generated by make_numbers.py from results/raw; do not edit.\n" + "\n".join(lines) + "\n")
(HERE / "numbers.md").write_text("| macro | value | meaning |\n|---|---|---|\n" + "\n".join(
    f"| `\\{n}` | {v} | {m} |" for n, v, m in numbers) + "\n")
print(len(numbers), "numbers written")
