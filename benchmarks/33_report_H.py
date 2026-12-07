"""Tables and figures of the high-dimension study from results/raw/25*-34*.

Writes results/summary/H_* and results/figures/H_*.  Earlier outputs are not
touched.  Each block is skipped when its raw file is missing.  The tables use
the report seeds (tag ``final``); ``--tag dev`` builds the same tables from the
development seeds into H_dev_* (not for the report).

usage: 33_report_H.py [--tag final]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, RAW, SUMMARY

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="final")
args = ap.parse_args()
TAG = args.tag
PRE = "H_" if TAG == "final" else f"H_{TAG}_"

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE, GREEN, YELLOW, PINK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#52514e"
PURPLE = "#7b61c9"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5df",
                     "grid.linewidth": 0.6, "font.size": 9, "axes.titlesize": 10,
                     "legend.frameon": False, "lines.linewidth": 2})


def read(name, tag=None):
    p = RAW / f"{name}_{TAG if tag is None else tag}.csv"
    if not p.exists():
        print("missing", p.name)
        return None
    df = pd.read_csv(p, low_memory=False)
    if "error" in df.columns:
        bad = df[df.error.notna()]
        if len(bad):
            bad.to_csv(SUMMARY / f"{PRE}{name[:2]}_errors.csv", index=False)
        df = df[df.error.isna()]
    return df


def out(df, name, index=True):
    df.round(4).to_csv(SUMMARY / f"{PRE}{name}.csv", index=index)


def dims(ax, Ds):
    ax.set_xscale("log"); ax.set_xticks(Ds, [str(d) for d in Ds]); ax.minorticks_off()


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", color=INK2, fontsize=8, va="center")


CORES = ["gauss3", "hier", "hetero", "moons"]
CORE_TITLE = {"gauss3": "3 equal clusters", "hier": "5 clusters, shallow saddles", "hetero": "4 clusters, unequal",
              "moons": "2 curved clusters"}

# ------------------------------------------------------------------ 26: values, graph, labels apart
df = read("26_hd_decompose")
if df is not None:
    df["core"] = df.dataset.str.split("_").str[0]
    df["eps"] = df.dataset.str.extract(r"eps([\d.]+)")[0].astype(float)
    df["cell"] = df["values"] + " | " + df.graph
    c3 = df[df.block == "C3"]
    key = ["kind", "core", "D", "eps"]
    cols = ["n_true", "n_est", "ari", "ari_vertex", "best_ari", "best_ari_vertex", "exact", "separable", "prom_true_min",
            "prom_spur_max", "depth_bias", "rho_full", "rho_core", "cross_edges", "edge_len_signal"]
    g = c3.groupby(key + ["cell"], dropna=False, sort=False)[cols].mean()
    g["runs"] = c3.groupby(key + ["cell"], dropna=False, sort=False).size()
    out(g, "26_cells")
    # the ladder: what each replacement recovers (ARI; from the second column on at the best threshold in hindsight)
    piv = c3.pivot_table(index=key + ["seed"], columns="cell", values=["ari", "best_ari"], dropna=False)
    lad = pd.DataFrame({"estimator": piv[("ari", "est_full | knn_full")],
                        "+ best threshold": piv[("best_ari", "est_full | knn_full")],
                        "+ exact density": piv[("best_ari", "true_full | knn_full")]})
    if ("best_ari", "true_core | knn_full") in piv:
        lad["+ values of the signal density"] = piv[("best_ari", "true_core | knn_full")]
        lad["+ graph in the signal coordinates"] = piv[("best_ari", "true_core | knn_core")]
        lad["estimator in the signal coordinates"] = piv[("ari", "est_core | knn_core")]
    lad = lad.dropna(how="all").groupby(level=[0, 1, 2, 3], dropna=False).mean()
    out(lad, "26_ladder")
    out(lad[lad.index.get_level_values("kind") == "I"].groupby(level="D").mean(), "26_ladder_type1_mean")
    d1 = df[df.kind == "I"]
    diag = d1[d1.block == "C3"].groupby("D")[["d_hat", "contrast", "hub_skew", "recall_graph", "recall_K"]].mean()
    eg = c3[(c3.kind == "I") & (c3.cell == "est_full | knn_full")].groupby("D")[["cross_edges", "rho_full", "rho_core"]].mean()
    tr = c3[(c3.kind == "I") & (c3.cell == "true_full | knn_full")].groupby("D")[["rho_core"]].mean() \
        .rename(columns={"rho_core": "rho_true_density_with_signal_density"})
    out(diag.join(eg).join(tr), "26_diagnostics_type1")
    for blk, k2, name in (("C1", "graph", "graphs"), ("C2", "values", "densities"), ("M", "m", "vertices")):
        b = df[df.block == blk]
        cc = ["n_est", "ari", "best_ari", "separable", "n_components", "cross_edges", "n_edges", "rho_full", "rho_core",
              "slope_full", "capped_edges"]
        cc = [c for c in cc if c in b.columns and b[c].notna().any()]
        idx = ["kind", "values", k2, "D"] if blk == "C1" else ["kind", k2, "D"]
        out(b[b.kind == "I"].groupby(idx)[cc].mean(), f"26_{name}_type1")
        out(b.groupby(["kind", "dataset"] + idx[1:-1])[cc].mean(), f"26_{name}_by_dataset")
    # figure: the ladder per core, and the prominences of true and spurious peaks with the exact density
    Ds = sorted(d1.D.unique())
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    steps = [("estimator", GREY, "-"), ("+ best threshold", YELLOW, "-"), ("+ exact density", ORANGE, "-"),
             ("+ values of the signal density", PINK, "-"), ("estimator in the signal coordinates", BLUE, "-")]
    for j, core in enumerate(CORES):
        ax = axes[0, j]
        L = lad.xs(("I", core), level=("kind", "core")).droplevel("eps")
        for name, col, ls in steps:
            ax.plot(L.index, L[name], ls, color=col, marker="o", ms=3.5, label=name)
        dims(ax, Ds); ax.set_ylim(-0.03, 1.03); ax.set_title(CORE_TITLE[core])
        if j == 0:
            ax.set_ylabel("ARI with the true partition")
        ax = axes[1, j]
        t = c3[(c3.kind == "I") & (c3.core == core)]
        for cell, col, lab in (("true_full | knn_full", ORANGE, "exact density"), ("est_full | knn_full", GREY, "estimate")):
            s = t[t.cell == cell].groupby("D")[["prom_true_min", "prom_spur_max"]].mean()
            ax.plot(s.index, s.prom_true_min, "-", color=col, marker="o", ms=3.5, label=f"{lab}: weakest true peak")
            ax.plot(s.index, s.prom_spur_max, "--", color=col, marker="s", ms=3.5, label=f"{lab}: strongest spurious peak")
        dims(ax, Ds); ax.set_xlabel("dimension D (2 signal coordinates + noise)")
        if j == 0:
            ax.set_ylabel("log-prominence")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    axes[1, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("What each replacement recovers (top) and why a threshold stops working (bottom)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}26_decompose.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 26b: densities of an existing package
df = read("26b_hd_pak")
if df is not None:
    cols = ["n_est", "ari", "best_ari", "separable", "prom_true_min", "prom_spur_max", "rho_full", "rho_core", "id_2nn",
            "kstar_median", "t_dadapy"]
    out(df.groupby(["kind", "dataset", "D", "values"], sort=False)[cols].mean(), "26b_dadapy_by_dataset")
    out(df[df.kind == "I"].groupby(["D", "values"], sort=False)[cols].mean(), "26b_dadapy_type1")

# ------------------------------------------------------------------ 25: representations
df = read("25_hd_subspace")
if df is not None:
    for extra in ("dev_auto", "dev_tight") if TAG == "dev" else ():
        e = read("25_hd_subspace", extra)
        if e is not None:
            df = pd.concat([df, e[~e.rep.isin(["raw", "oracle"]) | (extra == "dev_tight")]], ignore_index=True)
    for c in ("sigma", "noise", "rotate", "omega", "core", "eps", "J", "k"):
        if c not in df.columns:
            df[c] = np.nan
    df["cond"] = np.select(
        [df.family.eq("type1") & df.sigma.isna() & df.noise.isna() & df.rotate.isna(),
         df.family.eq("type1") & df.sigma.notna(), df.family.eq("type1") & df.noise.notna(),
         df.family.eq("type1") & df.rotate.notna(), df.family.eq("type2") & df.omega.isna(),
         df.family.eq("type2") & df.omega.notna()],
        ["noise at cluster scale", "noise scale", "correlated noise", "rotated", "sheet", "tight sheet"], "full-dimensional")
    cols = ["n_true", "n_est", "ari", "best_ari", "exact", "separable", "stability", "recall_graph", "recall_K", "loc_err",
            "d_hat", "q", "q_mp", "prom_true_min", "prom_spur_max", "depth_bias", "triplet_recall"]
    cols = [c for c in cols if c in df.columns]
    key = ["cond", "core", "D", "sigma", "eps", "dataset"]
    g = df.groupby(key + ["rep"], dropna=False, sort=False)[cols].mean()
    g["runs"] = df.groupby(key + ["rep"], dropna=False, sort=False).size()
    out(g, "25_by_dataset")
    for cond, idx in (("noise at cluster scale", ["D"]), ("noise scale", ["sigma", "D"]), ("correlated noise", ["D"]),
                      ("rotated", ["D"]), ("sheet", ["D", "eps"]), ("tight sheet", ["D", "eps"]),
                      ("full-dimensional", ["dataset"])):
        s = df[df.cond == cond]
        if len(s):
            t = s.groupby(["rep"] + idx)[["ari", "best_ari", "exact", "stability", "n_est", "q"]].mean()
            out(t, "25_" + cond.replace(" ", "_").replace("-", "_"))
    main = df[df.cond == "noise at cluster scale"]
    Ds = sorted(main.D.unique())
    reps = [("raw", GREY, "observed data"), ("oracle", BLUE, "signal coordinates (reference)"),
            ("pca_mp", GREEN, "principal components above the bulk"), ("pca10", YELLOW, "10 principal components"),
            ("std", PINK, "columns standardised"), ("ica2", PURPLE, "2 least-Gaussian directions"),
            ("umap5", ORANGE, "UMAP, 5-d")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    for rep, col, lab in reps:
        s = main[main.rep == rep].groupby("D").ari.mean()
        ax.plot(s.index, s.values, "-", color=col, marker="o", ms=3.5, label=lab)
    dims(ax, Ds); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("dimension D"); ax.set_ylabel("ARI with the true partition")
    ax.set_title("Noise at the cluster scale (4 structures)"); ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    sc = pd.concat([df[df.cond == "noise scale"], main[main.core.isin(["gauss3", "hier"])].assign(sigma=1.0)])
    sc = sc[sc.D == 20]
    for rep, col, lab in reps:
        s = sc[sc.rep == rep].groupby("sigma").ari.mean()
        if len(s):
            ax.plot(s.index, s.values, "-", color=col, marker="o", ms=3.5)
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"]); ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03); ax.set_xlabel("noise s.d. / cluster s.d. (D = 20)"); ax.set_title("Noise louder than the signal")
    ax = axes[2]
    sh = df[(df.cond == "sheet") & (df.D == 20)]
    for rep, col, lab in reps:
        s = sh[sh.rep == rep].groupby("eps").ari.mean()
        if len(s):
            ax.plot(range(len(s)), s.values, "-", color=col, marker="o", ms=3.5)
            ax.set_xticks(range(len(s)), [f"{e:g}" for e in s.index])
    ax.set_ylim(-0.03, 1.03); ax.set_xlabel("noise normal to the sheet / cluster s.d. (D = 20)")
    ax.set_title("Structure on a rolled-up sheet")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}25_representations.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 27: bandwidth and threshold
df = read("27_hd_threshold")
if df is not None:
    df["core"] = df.dataset.str.split("_").str[0]
    df["eps"] = df.dataset.str.extract(r"eps([\d.]+)")[0].astype(float)
    df["ratio"] = df.prom_true_min / df.prom_spur_max.replace(0, np.nan)
    key = ["kind", "core", "D", "eps"]
    cols = ["n_true", "d_hat", "floor", "n_est", "ari", "exact", "best_ari", "best_ari_tau", "separable", "prom_true_min",
            "prom_spur_max", "ref_max", "tau_reference", "n_est_reference", "ari_reference", "exact_reference",
            "tau_stable", "n_est_stable", "ari_stable", "stability_at_floor"]
    out(df.groupby(key + ["K"], dropna=False, sort=False)[cols].mean(), "27_by_dataset_K")
    d1 = df[(df.kind == "I") & (df.core != "unimodal")]
    out(d1.groupby(["K", "D"])[cols].mean(), "27_type1_by_K")
    k100 = df[df.K == 100]
    rules = k100.groupby(key, dropna=False, sort=False)[["n_true", "n_est", "ari", "n_est_reference", "ari_reference",
                                                         "exact", "exact_reference", "n_est_stable", "ari_stable",
                                                         "best_ari", "tau_reference", "ref_max", "prom_true_min",
                                                         "prom_spur_max", "separable"]].mean()
    out(rules, "27_rules_K100")
    out(k100[(k100.kind == "I") & (k100.core != "unimodal")].groupby("D")[
        ["ari", "ari_reference", "ari_stable", "best_ari", "exact", "exact_reference", "separable"]].mean(),
        "27_rules_type1_mean")
    # one Gaussian: how often does each rule report more than one cluster?
    uni = df[df.core == "unimodal"]
    if len(uni):
        u = uni.assign(false_floor=uni.n_est > 1, false_reference=uni.n_est_reference > 1, false_stable=uni.n_est_stable > 1)
        out(u.groupby(["K", "D"])[["n_est", "false_floor", "n_est_reference", "false_reference", "n_est_stable",
                                   "false_stable", "ref_max", "prom_spur_max"]].mean(), "27_one_gaussian")
    # is a stable threshold a correct one?  all thresholds of the stability grid, K = 100
    rows = []
    for _, r in k100[k100.stab_tau.notna()].iterrows():
        st = np.array(r.stab_stability.split(), float); ar = np.array(r.stab_ari.split(), float)
        nn = np.array(r.stab_n.split(), float)
        for s, a, k in zip(st, ar, nn):
            rows.append(dict(kind=r.kind, core=r.core, D=r.D, stability=s, ari=a, n=k, n_true=r.n_true))
    sa = pd.DataFrame(rows)
    sa = sa[sa.n > 1]                                   # one cluster is always stable
    sa["bin"] = pd.cut(sa.stability, [-1, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0])
    t = sa.groupby("bin", observed=True).agg(thresholds=("ari", "size"), ari_mean=("ari", "mean"),
                                             ari_q10=("ari", lambda v: v.quantile(0.1)),
                                             right_count=("n", lambda v: np.mean(v.values == sa.loc[v.index, "n_true"].values)))
    out(t, "27_stability_vs_accuracy")
    out(sa.assign(high=sa.D >= 20).groupby(["high", "bin"], observed=True).agg(
        thresholds=("ari", "size"), ari_mean=("ari", "mean"),
        right_count=("n", lambda v: np.mean(v.values == sa.loc[v.index, "n_true"].values))), "27_stability_vs_accuracy_by_dim")
    # figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    Ds = sorted(d1.D.unique())
    ax = axes[0]
    for K_, col in zip(sorted(d1.K.unique()), [PINK, ORANGE, GREY, GREEN, BLUE]):
        s = d1[d1.K == K_].groupby("D")[["ari", "best_ari"]].mean()
        ax.plot(s.index, s.ari, "-", color=col, marker="o", ms=3.5, label=f"K = {K_}")
        ax.plot(s.index, s.best_ari, ":", color=col, lw=1.2)
    dims(ax, Ds); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("dimension D"); ax.set_ylabel("ARI with the true partition")
    ax.set_title("Bandwidth: at the noise floor (solid),\nat the best threshold in hindsight (dotted)"); ax.legend(fontsize=7)
    ax = axes[1]
    s = k100[(k100.kind == "I") & (k100.core != "unimodal")].groupby("D")[["ari", "ari_reference", "ari_stable", "best_ari"]].mean()
    for c, col, lab in (("ari", GREY, "noise floor (default)"), ("ari_reference", GREEN, "reference floor"),
                        ("ari_stable", BLUE, "finest stable threshold"), ("best_ari", YELLOW, "best in hindsight (bound)")):
        ax.plot(s.index, s[c], "-" if c != "best_ari" else ":", color=col, marker="o", ms=3.5, label=lab)
    dims(ax, Ds); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("dimension D"); ax.set_title("Threshold rules, K = 100"); ax.legend(fontsize=7)
    ax = axes[2]
    s = k100[(k100.kind == "I") & (k100.core != "unimodal")].groupby("D")[["prom_true_min", "prom_spur_max", "ref_max", "floor"]].mean()
    ax.plot(s.index, s.prom_true_min, "-", color=BLUE, marker="o", ms=3.5, label="weakest true peak")
    ax.plot(s.index, s.prom_spur_max, "-", color=ORANGE, marker="s", ms=3.5, label="strongest spurious peak")
    ax.plot(s.index, s.ref_max, "--", color=GREEN, marker="^", ms=3.5, label="reference: one Gaussian, same n")
    ax.plot(s.index, s.floor, ":", color=GREY, label="noise floor")
    dims(ax, Ds); ax.set_xlabel("dimension D"); ax.set_ylabel("log-prominence (unit of the estimator)")
    ax.set_title("What the threshold has to separate"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}27_threshold.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 29: more data
df = read("29_hd_sample_size", "main")
if df is not None:
    cols = ["n_est", "ari", "best_ari", "exact", "separable", "prom_true_min", "prom_spur_max", "r_K", "d_hat"]
    g = df.groupby(["values", "core", "D", "n", "m"])[cols].mean()
    g["runs"] = df.groupby(["values", "core", "D", "n", "m"]).size()
    out(g, "29_by_core")
    out(df.groupby(["values", "D", "n", "m"])[cols].mean(), "29_mean")
    est = df[df["values"] == "est_full"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, D_ in zip(axes, sorted(est.D.unique())):
        s = est[est.D == D_]
        for m_, col in zip(sorted(s.m.unique()), [GREY, PINK, ORANGE, GREEN, BLUE, PURPLE, YELLOW]):
            t = s[s.m == m_].groupby("n")[["ari", "best_ari"]].mean()
            if len(t) > 1:
                ax.plot(t.index, t.ari, "-", color=col, marker="o", ms=3.5, label=f"m = {m_:,}".replace(",", " "))
                ax.plot(t.index, t.best_ari, ":", color=col, lw=1.2)
        full = s[s.m == s.n].groupby("n")[["ari", "best_ari"]].mean()
        ax.plot(full.index, full.ari, "-", color=INK, marker="s", ms=3.5, label="all rows as vertices")
        ax.plot(full.index, full.best_ari, ":", color=INK, lw=1.2)
        ax.set_xscale("log"); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("rows n"); ax.set_title(f"D = {D_}")
    axes[0].set_ylabel("ARI (solid: noise floor, dotted: best threshold)"); axes[0].legend(fontsize=7)
    fig.suptitle("More rows in the observed space (2 signal coordinates + noise)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}29_sample_size.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 31: local geometry
df = read("31_hd_local")
if df is not None:
    df["core"] = df.dataset.str.split("_").str[0]
    df["eps"] = df.dataset.str.extract(r"eps([\d.]+)")[0].astype(float)
    cols = ["n_true", "n_est", "ari", "best_ari", "exact", "separable", "d_hat", "prom_true_min", "prom_spur_max",
            "depth_bias", "recall_graph", "label_dist", "t_rep"]
    cols = [c for c in cols if c in df.columns]
    out(df.groupby(["kind", "core", "D", "eps", "rep"], dropna=False, sort=False)[cols].mean(), "31_by_dataset")
    out(df.groupby(["kind", "D", "eps", "rep"], dropna=False, sort=False)[cols].mean(), "31_by_kind")

# ------------------------------------------------------------------ 32: next to existing tools
df = read("32_hd_compare")
if df is not None:
    df["core"] = df.dataset.str.split("_").str[0]
    df["group"] = np.select([df.dataset.str.contains("iso4"), df.dataset.str.contains("factor"),
                             df.kind.eq("II") & df.dataset.str.contains("_w"), df.kind.eq("II"), df.kind.eq("III"),
                             df.core.eq("unimodal")],
                            ["noise 4x", "correlated noise", "tight sheet", "sheet", "full-dimensional", "one Gaussian"],
                            "noise 1x")
    key = ["group", "dataset", "D"]
    dflt = df[df.default == 1.0]
    a = dflt.groupby(key + ["rep", "method"], sort=False)[["n_true", "n_est", "ari", "k_correct", "frac_noise"]].mean()
    best = df.groupby(key + ["rep", "method", "seed"], sort=False).ari.max().groupby(level=[0, 1, 2, 3, 4], sort=False).mean()
    a["ari_best_of_grid"] = best
    a["runs"] = dflt.groupby(key + ["rep", "method"], sort=False).size()
    out(a, "32_by_dataset")
    tab = dflt.pivot_table(index=["group", "dataset", "D"], columns=["rep", "method"], values="ari", sort=False)
    out(tab, "32_ari_default")
    grp = dflt.groupby(["group", "rep", "method"], sort=False).ari.mean().unstack("method")
    out(grp, "32_ari_default_by_group")
    out(df.groupby(["group", "rep", "method", "seed", "dataset"], sort=False).ari.max()
        .groupby(level=[0, 1, 2], sort=False).mean().unstack("method"), "32_ari_best_of_grid_by_group")
    out(dflt.groupby(["group", "rep", "method"], sort=False).k_correct.mean().unstack("method"), "32_count_correct_by_group")
    # figure: the tree and the reference methods, raw against prepared
    groups = [g_ for g_ in ["noise 1x", "noise 4x", "correlated noise", "sheet", "tight sheet", "full-dimensional"]
              if g_ in grp.index.levels[0]]
    methods = [("atdc", BLUE, "subsample tree"), ("full", GREY, "tree, all rows"), ("tomato", PURPLE, "GUDHI ToMATo"),
               ("hdbscan", ORANGE, "HDBSCAN (defaults)"), ("leiden", GREEN, "Leiden"), ("kmeans", YELLOW, "k-means, true k")]
    reps = [r for r in ["raw", "pca", "ica", "lpca", "umap"] if r in grp.index.levels[1]]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.1 * len(groups), 3.9), sharey=True)
    for ax, g_ in zip(np.atleast_1d(axes), groups):
        t = grp.loc[g_].reindex(reps)
        w = 0.8 / len(methods)
        for i, (m_, col, lab) in enumerate(methods):
            if m_ in t:
                ax.bar(np.arange(len(reps)) + (i - (len(methods) - 1) / 2) * w, t[m_].values, w * 0.9, color=col, label=lab)
        ax.set_xticks(range(len(reps)), reps); ax.set_ylim(0, 1.03); ax.set_title(g_); ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("ARI with the true partition (default settings)")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}32_compare.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 28: real data
df = read("28_hd_embeddings", "main")
if df is not None:
    first = df[df.draw == 0].set_index(["data", "rep"])
    cols = ["d", "d_hat", "recall15", "k", "ari", "nmi", "ari_coarse", "purity", "purity_coarse", "triple_order",
            "n_triples", "best_ari", "best_k", "stability_draws", "t_rep", "t_fit"]
    g = df.groupby(["data", "rep"], sort=False)[cols].mean()
    for c in ("stability_at_floor", "tau_reference", "k_reference", "ari_reference", "ari_coarse_reference",
              "triple_order_reference", "tau_stable", "k_stable", "ari_stable", "ari_coarse_stable"):
        g[c] = first[c]
    out(g, "28_by_representation")
    um = g[g.index.get_level_values("rep").str.startswith("umap")].reset_index()
    p = um.rep.str.extract(r"umap_c(\d+)_n(\d+)_d([\d.]+)_s(\d+)").astype(float)
    um["components"], um["neighbours"], um["min_dist"], um["seed"] = p[0], p[1], p[2], p[3]
    out(um.groupby(["data", "components", "neighbours", "min_dist"])[
        ["recall15", "k", "ari", "ari_coarse", "triple_order", "stability_draws", "k_reference", "ari_reference", "best_ari",
         "t_rep"]].mean(), "28_umap_grid")
    lab = RAW / "28_hd_embeddings_main_labels.npz"
    if lab.exists():
        from sklearn.metrics import adjusted_rand_score
        z = np.load(lab)
        rows = []
        for data in df.data.unique():
            names = [k for k in z.files if k.startswith(data + "|")]
            # the same UMAP setting with two seeds: how much of the partition is the embedding's own randomness
            for k in names:
                if k.endswith("_s0") and k[:-1] + "1" in z.files:
                    rows.append(dict(data=data, a=k.split("|")[1], b=k.split("|")[1][:-1] + "1", kind="umap seeds",
                                     ari=adjusted_rand_score(z[k], z[k[:-1] + "1"])))
            pick = [f"{data}|{r}" for r in ("raw", "l2", "pca5", "pca10", "pca20", "pca_mp", "pcaw_mp", "ica10",
                                            "umap_c2_n30_d0.0_s0", "umap_c5_n30_d0.0_s0", "umap_c10_n30_d0.0_s0")]
            pick = [k for k in pick if k in z.files]
            for i, a in enumerate(pick):
                for b in pick[i + 1:]:
                    rows.append(dict(data=data, a=a.split("|")[1], b=b.split("|")[1], kind="representations",
                                     ari=adjusted_rand_score(z[a], z[b])))
        out(pd.DataFrame(rows), "28_between_partitions", index=False)
        # what the clusters contain (largest classes of the annotation), for the reading of the partitions
        import json
        from common import ROOT
        rows = []
        for data, fy, fn in (("ng20", "ng20_labels.npy", "ng20_label_names.json"),
                             ("pbmc68k", "pbmc68k_labels.npy", "pbmc68k_label_names.json")):
            if not (ROOT / "data" / fy).exists():
                continue
            y = np.load(ROOT / "data" / fy); names = json.loads((ROOT / "data" / fn).read_text())
            for rep in ("raw", "pca10", "pca_mp", "umap_c5_n30_d0.0_s0", "umap_c2_n30_d0.0_s0"):
                k = f"{data}|{rep}"
                if k not in z.files:
                    continue
                lab = z[k]
                for c in np.argsort(-np.bincount(lab))[:40]:
                    cnt = np.bincount(y[lab == c], minlength=len(names))
                    top = np.argsort(-cnt)[:3]
                    rows.append(dict(data=data, rep=rep, cluster=int(c), rows=int(cnt.sum()),
                                     share_of_data=cnt.sum() / len(y), purity=cnt[top[0]] / cnt.sum(),
                                     top=" | ".join(f"{names[t]} {cnt[t] / cnt.sum():.2f}" for t in top if cnt[t] > 0)))
        out(pd.DataFrame(rows), "28_cluster_contents", index=False)

# ------------------------------------------------------------------ 30: cost
df = read("30_hd_cost", "main")
if df is not None:
    cols = [c for c in ["q", "t_rep", "t_estimator", "t_index_full", "t_query", "t_graph", "t_tree", "t_label", "t_ref",
                          "wall", "cpu", "rss_peak_mb", "n_est", "load_before"] if c in df.columns]
    g = df.groupby(["data", "n", "d", "pipeline"], sort=False)[cols].mean()
    g["runs"] = df.groupby(["data", "n", "d", "pipeline"], sort=False).size()
    out(g, "30_cost")

# ------------------------------------------------------------------ accuracy against end-to-end time
cost, cmp_ = read("30_hd_cost", "main"), read("32_hd_compare")
if cost is not None and cmp_ is not None:
    pairs = {"type1_D50": "gauss3_D50_iso1", "type1_D20": "hier_D20_iso1", "sheet_D20": "hier_sheet20_eps0.3"}
    title = {"type1_D50": "3 clusters + 48 noise coordinates", "type1_D20": "5 clusters + 18 noise coordinates",
             "sheet_D20": "5 clusters on a rolled sheet, D = 20"}

    def acc(dataset, pipe):
        parts = pipe.split("+")
        if ":" in parts[0]:
            method, rep = parts[0].split(":")
        else:
            method, rep = ("atdc_ref" if "ref" in parts[1:] else "atdc"), parts[0]
        d = cmp_[(cmp_.dataset == dataset) & (cmp_.rep == rep) & (cmp_.method == method)]
        if method == "hdbscan":                     # the setting timed in 30: min_cluster_size n/100, min_samples 10
            d = d[d.param == "mcs=200,single=0"]
        elif method == "leiden":
            d = d[d.param == "res=1.0"]
        return d.ari.mean() if len(d) else np.nan
    rows = []
    c20 = cost[cost.n == 20000].groupby(["data", "pipeline"], sort=False)[["wall", "rss_peak_mb"]].mean().reset_index()
    for _, r in c20.iterrows():
        if r.data in pairs:
            rows.append(dict(data=r.data, pipeline=r.pipeline, wall=r.wall, rss_peak_mb=r.rss_peak_mb,
                             ari=acc(pairs[r.data], r.pipeline)))
    pf = pd.DataFrame(rows).dropna(subset=["ari"])
    pf["frontier"] = [not ((pf.data == r.data) & (pf.wall < r.wall) & (pf.ari >= r.ari)).any() for r in pf.itertuples()]
    # k-means is given the true number of clusters; the same frontier among the methods that are not
    nk = pf[~pf.pipeline.str.startswith("kmeans")]
    pf["frontier_without_kmeans"] = [(not r.pipeline.startswith("kmeans")) and
                                     not ((nk.data == r.data) & (nk.wall < r.wall) & (nk.ari >= r.ari)).any()
                                     for r in pf.itertuples()]
    out(pf, "30_accuracy_time", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), sharey=True)
    for ax, data in zip(axes, pairs):
        t = pf[pf.data == data].sort_values("wall")
        own = ~t.pipeline.str.contains(":")
        ax.scatter(t.wall[own], t.ari[own], s=42, color=BLUE, zorder=3, edgecolor=SURF, linewidth=1.2, label="subsample tree after …")
        ax.scatter(t.wall[~own], t.ari[~own], s=42, color=GREY, marker="s", zorder=3, edgecolor=SURF, linewidth=1.2,
                   label="reference method : input")
        fr = t[t.frontier_without_kmeans]
        ax.step(fr.wall, fr.ari, where="post", color=ORANGE, lw=1.6, zorder=2,
                label="best accuracy for the time, k-means (true k given) left out")
        ax.set_xscale("log"); ax.set_xlabel("wall time, preparation included [s]"); ax.set_title(title[data])
        ax.set_ylim(-0.06, 1.12); ax.set_xlim(t.wall.min() / 1.6, t.wall.max() * 2.6)
        # labels: first free position among a few offsets (boxes in pixels), so that names do not sit on each other
        fig.canvas.draw()
        placed = []
        for r in t.sort_values("ari", ascending=False).itertuples():
            x0, y0 = ax.transData.transform((r.wall, r.ari))
            w, h = 5.6 * len(r.pipeline) + 4, 11
            for dx, dy in ((6, 3), (6, -11), (6, 15), (6, -23), (-w - 6, 3), (-w - 6, -11), (6, 27), (-w - 6, 15), (6, -35)):
                box = (x0 + dx, y0 + dy - 2, x0 + dx + w, y0 + dy + h - 2)
                if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                    break
            placed.append(box)
            ax.annotate(r.pipeline, (r.wall, r.ari), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK2,
                        arrowprops=None if (dx, dy) == (6, 3) else dict(arrowstyle="-", color="#a9a8a2", lw=0.6,
                                                                        shrinkA=0, shrinkB=3))
    axes[0].set_ylabel("ARI with the true partition")
    hnd, lab = axes[0].get_legend_handles_labels()
    fig.legend(hnd, lab, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / f"{PRE}30_accuracy_time.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 34: R and Python
df = read("34_hd_cross_language", "main")
if df is not None:
    out(df.drop(columns=[c for c in ("R",) if c in df.columns]), "34_cross_language", index=False)
print("done")
