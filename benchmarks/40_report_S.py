"""Tables of the software phase (packages ATDC-py / ATDC-r) from results/raw/35*-39*.

Writes results/summary/S_*.  Earlier outputs are not touched.  Each block is
skipped when its raw file is missing.

usage: 40_report_S.py
"""
import numpy as np
import pandas as pd

from common import FIG, RAW, SUMMARY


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


# ---- 36: the package next to existing methods, by kind of structure (report seeds)
def setting_name(d):
    """method:setting with the grids collapsed (default / rule / best / grid)."""
    m = d.method + ":" + d.setting.where(d.setting.isin(["default", "best", "true_k", "silhouette_k"]), "grid")
    m = m.mask((d.method == "hdbscan") & (d.default == 0.5), "hdbscan:rule")
    return m.mask((d.method == "dbscan") & (d.default == 1.0) & (d.setting != "best"), "dbscan:rule")


ORDER = ["atdc:default", "atdc_ref:default", "atdc:best", "atdc_pca_parallel:default", "atdc_pca_mle:default",
         "atdc_pca_manual:default", "tomato:default", "tomato:best", "hdbscan:default", "hdbscan:rule",
         "hdbscan:best", "dbscan:rule", "dbscan:best", "kmeans:true_k", "kmeans:silhouette_k"]

d = read("36_structure_final")
if d is not None:
    d["m"] = setting_name(d)
    d = d[d.m.isin(ORDER)].copy()
    # In the tables by structure the data set whose three modes have a true prominence (0.40-0.45) just
    # below the reference level 0.5 is shown on its own: its reference partition is ONE cluster, while
    # its density does have three shallow modes.  Averaging it with the sixteen-cluster data set would
    # describe neither.
    d["structure"] = d.structure.mask(d.dataset == "gauss3_border", "6b modes just below the reference level")
    d["right"] = d.n_est == d.n_true
    d["over"] = d.n_est > d.n_true
    d["under"] = d.n_est < d.n_true
    cols = lambda t: t[[c for c in ORDER if c in t.columns]]                      # noqa: E731
    by = ["structure", "dataset"]
    out(cols(d.groupby(by + ["m"])["ari"].mean().unstack()).round(3), "36_structure_ari")
    out(cols(d.groupby(by + ["m"])["ari"].std().unstack()).round(3), "36_structure_ari_sd")
    out(cols(d.groupby(["structure", "m"])["ari"].mean().unstack()).round(3), "36_structure_ari_by_structure")
    out(cols(d.groupby(by + ["m"])["nmi"].mean().unstack()).round(3), "36_structure_nmi")
    hard = d[~d.m.str.endswith(":best")]
    out(cols(hard.groupby(by + ["m"])["right"].mean().unstack()).round(2), "36_structure_count_right")
    out(cols(hard.groupby(by + ["m"])["over"].mean().unstack()).round(2), "36_structure_over_segmented")
    out(cols(hard.groupby(by + ["m"])["under"].mean().unstack()).round(2), "36_structure_under_segmented")
    out(cols(hard.groupby(by + ["m"])["n_est"].median().unstack()), "36_structure_n_clusters_median")
    out(cols(hard.groupby(by + ["m"])["frac_noise"].mean().unstack()).round(3), "36_structure_noise_share")
    if "ari_groups" in d:
        out(cols(d.groupby(by + ["m"])["ari_groups"].mean().unstack()).round(3), "36_structure_ari_generating_groups")
    tree = d[d.m.isin(["atdc:default", "atdc_ref:default", "atdc_pca_parallel:default", "atdc_pca_mle:default",
                       "atdc_pca_manual:default"])]
    g = tree.groupby(by + ["m"]).agg(n_true=("n_true", "first"), peaks_missed=("fn", "mean"),
                                     peaks_false=("fp", "mean"), peak_f1=("f1", "mean"), tree_exact=("exact", "mean"),
                                     merge_order=("triplet_recall", "mean"), saddle_depth_error=("depth_mae", "mean"),
                                     repeat_ari=("ari_repeat", "mean"), intrinsic_dim=("intrinsic_dim", "mean"),
                                     wall=("wall", "median"))
    out(g.round(3), "36_structure_tree")
    if "found_small" in d:
        sm = d[d.found_small.notna()].copy()
        sm["found_small"] = sm.found_small.astype(float)
        out(cols(sm.groupby(by + ["m"])["found_small"].mean().unstack()).round(2), "36_structure_small_group_found")
    rep = d[d.ari_repeat.notna()].groupby(by + ["m"])["ari_repeat"].mean().unstack()
    out(cols(rep).round(3), "36_structure_repeat")
    out(cols(d[d.wall.notna()].groupby(["D", "m"])["wall"].median().unstack()).round(2),
        "36_structure_wall_under_load")
    fails = d[d.status.notna() & (d.status != "ok")]
    if len(fails):
        out(fails.groupby(["dataset", "method", "status"]).size().rename("runs").reset_index(),
            "36_structure_failed", index=False)

    # figure: agreement with the true density partition by kind of structure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [("atdc:default", "ATDC (defaults)", "#0072B2", "o"), ("tomato:default", "ToMATo on all rows", "#56B4E9", "s"),
            ("hdbscan:rule", "HDBSCAN (min_cluster_size = n/100)", "#D55E00", "^"),
            ("hdbscan:best", "HDBSCAN (best of grid, hindsight)", "#E69F00", "v"),
            ("kmeans:true_k", "k-means (true k given)", "#009E73", "D"),
            ("kmeans:silhouette_k", "k-means (k by silhouette)", "#CC79A7", "X")]
    t = d.groupby(["structure", "m"])["ari"].mean().unstack()
    structures = sorted(t.index, key=lambda s: (int(s.split()[0].rstrip("b")), s))
    fig, ax = plt.subplots(figsize=(9.6, 4.4), constrained_layout=True)
    for j, (key, label, color, marker) in enumerate(show):
        if key in t.columns:
            ax.plot(np.arange(len(structures)) + (j - 2.5) * 0.11, t.loc[structures, key], marker, color=color,
                    ms=7, label=label, alpha=0.95, markeredgecolor="white", markeredgewidth=0.6)
    for k in range(len(structures) + 1):
        ax.axvline(k - 0.5, color="#e0e0e0", lw=0.6)
    ax.set_xticks(range(len(structures)))
    ax.set_xticklabels([s.split(" ", 1)[1].replace(" ", "\n", 1) for s in structures], fontsize=8)
    ax.set_xlim(-0.5, len(structures) - 0.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("adjusted Rand index with the\ntrue density clusters (mean)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(FIG / "S_36_structure.png", dpi=160)
    fig.savefig(FIG / "S_36_structure.pdf")
    plt.close(fig)
    print("wrote S_36_structure figure")

# ---- 38: what the automatic PCA modes select (report seeds)
d = read("38_pca_rules_final")
if d is not None:
    d["failed"] = d.status != "ok"
    # the partition is the package's own; the column ari came from the research tree code applied to the
    # package's densities and graph, which differs in the assignment of a merged peak in rare cases
    # (softwarex_benchmark.md, section 5)
    out(pd.DataFrame({"fits": [int(d.tree_codes_agree.notna().sum())],
                      "identical_partitions": [int((d.tree_codes_agree == True).sum())],              # noqa: E712
                      "largest_ari_difference": [float((d.ari - d.ari_package_labels).abs().max())]}),
        "38_two_tree_codes", index=False)
    d["ari"] = d.ari_package_labels
    d["q_right"] = np.where(d.q_true.notna() & ~d.failed, d.q == d.q_true, np.nan)
    d["q_error"] = np.where(d.q_true.notna() & ~d.failed, (d.q - d.q_true).abs(), np.nan)
    d["group"] = d.condition
    rot = d.rotate.map({True: ", rotated", False: ", axis-aligned"}).fillna("")
    d.loc[d.condition.str.startswith("gap"), "group"] = "noise sd = " + d.sigma.astype(str) + " x cluster scale" + rot
    modes = ["none", "parallel", "parallel_std", "mle", "manual"]
    g = d.groupby(["group", "mode"]).agg(runs=("q", "size"), failed=("failed", "mean"), q_median=("q", "median"),
                                         q_right=("q_right", "mean"), q_error=("q_error", "mean"),
                                         ari=("ari", "mean"), peak_f1=("f1", "mean"), tree_exact=("exact", "mean"),
                                         merge_order=("triplet_recall", "mean"), saddle_depth_error=("depth_mae", "mean"),
                                         clusters=("n_est", "mean"), pca_seconds=("pca_time", "median"),
                                         fit_seconds=("wall", "median")).reindex(modes, level=1)
    out(g.round(3), "38_pca_rules")
    q = d[~d.failed].groupby(["spec", "mode"])["q"].agg(["min", "median", "max"]).unstack().reindex(columns=modes, level=1)
    out(q, "38_pca_rules_q_by_data_set")
    out(d.groupby(["D", "mode"])["pca_time"].median().unstack().reindex(columns=modes).round(3), "38_pca_rules_seconds")
    # for the figure: accuracy by number of columns (noise sd = cluster scale, rotated), and the share of runs
    # in which each rule selects the true number
    s = d[(d.condition == "gap 1") & (d.rotate == True)]                                  # noqa: E712
    out(s.groupby(["D", "mode"]).agg(ari=("ari", "mean"), failed=("failed", "mean")).reset_index().round(3),
        "38_pca_rules_by_columns", index=False)
    known = d[d.q_true.notna()].copy()
    known["right"] = (known.q == known.q_true) & ~known.failed
    names = {"gap 0.5": "noise sd 0.5 x cluster scale", "gap 1": "noise sd 1 x", "gap 2.0": "noise sd 2 x",
             "gap 4.0": "noise sd 4 x (structure has\nthe smaller variance)", "noise factors": "strong noise factors",
             "curved sheet": "curved sheet"}
    known["row"] = known.condition.map(names) + np.where(known.rotate == False, ", axis-aligned", "")   # noqa: E712
    r = known.groupby(["row", "mode"])["right"].mean().unstack().reindex(columns=["parallel", "parallel_std", "mle"])
    order = [f"{names[k]}{a}" for k in names for a in ("", ", axis-aligned") if f"{names[k]}{a}" in r.index]
    out(r.loc[order].round(3), "38_pca_rules_right_number")

# ---- 37: time and memory.  Runs measured alone: "main" (packages 0.9.0 and the existing methods) and "v091"
# (the packages alone, 0.9.1, after the change of their matrix search for large tables).  The tables take the
# existing methods from "main" and the packages from the later run; S_37_cost_versions keeps the package
# times of both versions side by side.  If no run measured alone exists, the run under load ("loaded") is
# tabulated with the CPU time of the fit as its time, and every table says so.
d, condition = read("37_cost_main"), "idle machine: wall time"
if d is None:
    d, condition = read("37_cost_loaded"), "machine under load: CPU time of the fit (an upper bound)"
if d is not None:
    package = d.method.str.startswith("atdc")
    d["run"] = "main" if condition.startswith("idle") else "loaded"
    d["version"] = package.map({True: "0.9.0", False: ""})        # the packages were at 0.9.0 in these runs
    new = read("37_cost_v091") if condition.startswith("idle") else None
    if new is not None:
        new["run"] = "v091"
        both = pd.concat([d[package], new], ignore_index=True)
        both = both[both.status == "ok"]
        versions = both.pivot_table(index=["method", "n", "d"], columns="run", values="wall", aggfunc="median")
        versions["main_over_v091"] = versions["main"] / versions["v091"]
        memory = both.pivot_table(index=["method", "n", "d"], columns="run", values="rss_peak_mb", aggfunc="median")
        out(versions.join(memory.add_suffix("_rss_mb")).round(2), "37_cost_versions")
        d = pd.concat([d[~package], new], ignore_index=True)
    ok = d[d.status == "ok"].copy()
    ok["seconds"] = ok.wall if condition.startswith("idle") else ok.cpu
    g = ok.groupby(["n", "d", "method"]).agg(seconds=("seconds", "median"), seconds_max=("seconds", "max"),
                                             wall=("wall", "median"), cpu=("cpu", "median"),
                                             rss_peak_mb=("rss_peak_mb", "median"), runs=("wall", "size"),
                                             load_before=("load_before", "max"), run=("run", "first"),
                                             version=("version", "first")).reset_index()
    g["condition"] = condition
    out(g.round(2), "37_cost", index=False)
    out(ok.pivot_table(index=["n", "d"], columns="method", values="seconds", aggfunc="median").round(2),
        "37_cost_seconds")
    out(ok.pivot_table(index=["n", "d"], columns="method", values="rss_peak_mb", aggfunc="median").round(0),
        "37_cost_memory_mb")
    stages = [c for c in d.columns if c.startswith("t_") and c != "t_read"]
    out(ok[ok.method.isin(["atdc_py", "atdc_r"])].groupby(["method", "n", "d"])[stages].median().round(2),
        "37_cost_stages")
    out(d[d.status != "ok"].groupby(["method", "n", "d", "status"]).size().rename("runs").reset_index(),
        "37_cost_not_run", index=False)
    spread = ok.groupby(["n", "d", "method"]).wall.agg(["min", "max", "median"])
    print("cost condition:", condition, "| largest load before a run:", round(float(ok.load_before.max()), 1),
          "| largest spread of the repetitions:", round(float(((spread["max"] - spread["min"]) / spread["median"]).max()), 3),
          "| cpu / wall:", round(float((ok.cpu / ok.wall).min()), 3), "to", round(float((ok.cpu / ok.wall).max()), 3))

# ---- 41: agreement of the two packages on real runs
d = read("41_cross_language_v091")              # packages 0.9.1; "main" is the same comparison with 0.9.0
if d is None:
    d = read("41_cross_language_main")
if d is not None:
    same = d[d.comparison == "same vertices"]
    out(same.groupby("option").agg(fits=("ari", "size"), labels_identical=("labels_identical", "mean"),
                                   ari_min=("ari", "min"), max_density_diff=("max_density_diff", "max"),
                                   max_prominence_diff=("max_prominence_diff", "max"),
                                   same_clusters=("py_clusters", lambda s: float((s == same.loc[s.index, "r_clusters"]).mean())),
                                   same_q=("py_q", lambda s: float((s.fillna(-1) == same.loc[s.index, "r_q"].fillna(-1)).mean())),
                                   ).round(12), "41_cross_language_same_vertices")
    own = d[d.comparison == "own seeds"]
    out(own.groupby("option").agg(fits=("ari", "size"), ari_between_languages=("ari", "mean"),
                                  ari_within_python=("ari_within_py", "mean"), ari_within_r=("ari_within_r", "mean"),
                                  same_clusters=("py_clusters", lambda s: float((s == own.loc[s.index, "r_clusters"]).mean())),
                                  same_q=("py_q", lambda s: float((s.fillna(-1) == own.loc[s.index, "r_q"].fillna(-1)).mean())),
                                  py_reference=("py_reference", "mean"), r_reference=("r_reference", "mean")).round(3),
        "41_cross_language_own_seeds")
    out(d[(d.py_status != "ok") | (d.r_status != "ok")][["dataset", "option", "comparison", "py_status", "r_status"]],
        "41_cross_language_failed", index=False)
    t = same.groupby("D").agg(py_wall=("py_wall", "median"), r_wall=("r_wall", "median"), py_rss=("py_rss", "median"),
                              r_rss=("r_rss", "median"))
    out(t.round(2), "41_cross_language_wall_under_load")

# ---- 39: the package on the two real data sets
d = read("39_real_main")
if d is not None:
    g = d.groupby(["data", "fit"]).agg(status=("status", "first"), q=("q", "median"), intrinsic_dim=("intrinsic_dim", "mean"),
                                       threshold=("threshold", "mean"), reference_floor=("reference_floor", "mean"),
                                       n_clusters=("n_clusters", "median"), ari_fine=("ari_fine", "mean"),
                                       ari_grouped=("ari_grouped", "mean"), nmi_grouped=("nmi_grouped", "mean"),
                                       largest_cluster_share=("largest_cluster_share", "mean"),
                                       ari_between_seeds=("ari_between_seeds", "mean"), wall=("wall", "median"),
                                       diagnostics=("diagnostics", "first"))
    out(g.round(3), "39_real")
