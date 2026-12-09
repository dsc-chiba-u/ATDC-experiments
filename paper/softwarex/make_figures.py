"""Figures of the SoftwareX manuscript.

Run with the Python of the ATDC-py environment (the package ``atdc`` must be
the installed package, not the research code of this repository):

    ../../../ATDC-py/.venv/bin/python make_figures.py [--only 1,2]

Figure 1  architecture: the estimator, the two packages, the shared specification
Figure 2  a complete analysis of the example data (merge tree, prominence path, clusters)
Figures 3-5 are drawn from the tables in results/summary/S_* (40_report_S.py).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
SUMMARY = HERE.parent.parent / "results" / "summary"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "legend.fontsize": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, VERMILLION, GREEN, ORANGE, PINK, SKY, BLACK = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7",
                                                     "#56B4E9", "#000000")
GREY = "#8a8a8a"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def figure1():
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, text, face="#f3f6fa", edge="#4a6785", size=6.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=face, ec=edge,
                                    lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.3)

    def arrow(x0, y0, x1, y1, style="-|>", color="#4a6785"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, lw=0.9, color=color,
                                     shrinkA=0, shrinkB=0))

    # the estimator
    ax.text(0.5, 55, "Estimator (the same five steps in both packages)", fontsize=8, weight="bold", va="top")
    steps = [("table\nn rows,\nd columns", 10), ("optional:\nstandardize;\nPCA: parallel,\nmle, manual", 13.6),
             ("(i) m vertices:\nuniform\nsubsample", 12.4), ("(ii) kNN\nlog-density of\neach vertex,\nagainst all rows", 14),
             ("(iii) kNN\ngraph of the\nvertices", 11.4), ("(iv) merge tree:\npeaks, saddles,\nprominences", 13.6),
             ("(v) threshold:\nclusters;\nrows to the\nnearest vertex", 13)]
    gap = (99 - sum(w for _, w in steps)) / (len(steps) - 1)
    x, spans = 0.5, []
    for i, (text, w) in enumerate(steps):
        box(x, 37, w, 13.5, text, face="#fff6e0" if i == 1 else "#f3f6fa", edge="#b98b00" if i == 1 else "#4a6785")
        spans.append((x, x + w))
        x += w + gap
    for (_, right), (left, _) in zip(spans[:-1], spans[1:]):
        arrow(right + 0.25, 43.75, left - 0.25, 43.75)

    # results
    ax.text(0.5, 33.2, "Results of one fit", fontsize=8, weight="bold", va="top")
    results = [("tables\npeaks, prominence path,\ncut table", 21), ("figures\nmerge tree, prominence path,\nclusters, eigenvalues", 25),
               ("diagnostics\nintrinsic dimension, resolution,\nreference threshold,\nnotes and warnings", 27),
               ("report\nHTML and Markdown, CSV,\nparameter file, Methods text", 23)]
    gap = (99 - sum(w for _, w in results)) / (len(results) - 1)
    x = 0.5
    for text, w in results:
        box(x, 18.6, w, 11, text, face="#eef7f1", edge="#2f7d57")
        x += w + gap
    arrow(50, 36.6, 50, 30.0)

    # the two packages and what they share
    ax.text(0.5, 15.2, "Two implementations of one specification", fontsize=8, weight="bold", va="top")
    box(0.5, 1.0, 28, 10.5, "Python package atdc\nscikit-learn estimator\nATDC().fit(X)")
    box(71.5, 1.0, 28, 10.5, "R package atdc\nS3 classes and methods\natdc(x)")
    box(34.5, 1.0, 31, 10.5, "common specification\nmessage table, conformance data\n(identical files, tested in both)",
        face="#f6eef7", edge="#7b4f8a")
    arrow(34.2, 6.25, 28.9, 6.25, style="<|-|>", color="#7b4f8a")
    arrow(65.8, 6.25, 71.1, 6.25, style="<|-|>", color="#7b4f8a")
    save(fig, "fig1_architecture")


def figure2():
    from atdc import ATDC, load_example

    model = ATDC(random_state=0).fit(load_example())
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    model.plot_tree(ax=axes[0])
    model.plot_path(ax=axes[1])
    model.plot_clusters(ax=axes[2])
    axes[0].set_xlabel("")
    axes[2].set_xlabel("column 1")
    axes[2].set_ylabel("column 2")
    axes[2].get_legend().remove()                  # the clusters are numbered at their peaks
    axes[1].legend(frameon=False, fontsize=6, loc="lower left")
    for ax, title in zip(axes, ("(a) merge tree", "(b) prominence path", "(c) clusters, default threshold")):
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(7.5)
        ax.yaxis.label.set_size(7.5)
        for text in ax.texts:
            text.set_fontsize(6.5)
    save(fig, "fig2_example")


def figure3():
    """Agreement with the true density clusters by kind of structure (36_structure, report seeds)."""
    t = pd.read_csv(SUMMARY / "S_36_structure_ari_by_structure.csv", index_col=0)
    show = [("atdc:default", "ATDC, defaults", BLUE, "o"), ("tomato:default", "ToMATo on all rows", SKY, "s"),
            ("hdbscan:rule", "HDBSCAN, min. cluster size n/100", VERMILLION, "^"),
            ("hdbscan:best", "HDBSCAN, best of grid (hindsight)", ORANGE, "v"),
            ("kmeans:true_k", "k-means, true k given", GREEN, "D"), ("kmeans:silhouette_k", "k-means, k by silhouette", PINK, "X")]
    structures = sorted(t.index, key=lambda s: (int(s.split()[0].rstrip("b")), s))
    fig, ax = plt.subplots(figsize=(7.4, 3.3), constrained_layout=True)
    for j, (key, label, color, marker) in enumerate(show):
        ax.plot(np.arange(len(structures)) + (j - 2.5) * 0.12, t.loc[structures, key], marker, color=color, ms=6,
                label=label, markeredgecolor="white", markeredgewidth=0.5, clip_on=False)
    for k in range(1, len(structures)):
        ax.axvline(k - 0.5, color="#e3e3e3", lw=0.6)
    names = {"1": "spherical,\nequal\ndensity", "2": "non-\nconvex", "3": "unequal\ndensity", "4": "unequal\nsize",
             "5": "small\ngroup", "6": "sixteen\ngroups", "6b": "modes just\nbelow the\nreference", "7": "hierarchy",
             "8": "unimodal", "9": "noise\nonly", "10": "signal +\nnoise\ncolumns"}
    ax.set_xticks(range(len(structures)))
    ax.set_xticklabels([names[s.split()[0]] for s in structures], fontsize=6.6)
    ax.set_xlim(-0.5, len(structures) - 0.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("adjusted Rand index with the\ntrue density clusters (mean)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
    save(fig, "fig3_structures")


def figure4():
    """Many columns: (a) accuracy by number of columns for the PCA modes, (b) what the two rules select."""
    d = pd.read_csv(SUMMARY / "S_38_pca_rules_by_columns.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), constrained_layout=True)
    styles = {"none": ("no reduction", GREY, "o"), "parallel": ("parallel analysis", VERMILLION, "^"),
              "mle": ("evidence (mle)", BLUE, "s"), "manual": ("true number (manual)", BLACK, "x")}
    ax = axes[0]
    for mode, (label, color, marker) in styles.items():
        s = d[d["mode"] == mode].sort_values("D")
        ax.plot(s["D"], s["ari"], marker + "-", color=color, label=label, ms=5, lw=1.3)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100])
    ax.set_xticklabels(["10", "20", "50", "100"])
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("number of columns (2 carry the structure)")
    ax.set_ylabel("adjusted Rand index (mean)")
    ax.set_title("(a) accuracy of the tree", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    g = pd.read_csv(SUMMARY / "S_38_pca_rules_right_number.csv", index_col=0)
    ax = axes[1]
    order = list(g.index)
    short = {}
    for row in order:
        s = row.replace("\n", " ").replace("noise sd ", "noise ").replace(" x cluster scale", "×").replace(" x", "×")
        s = s.replace(" (structure has the smaller variance)", "").replace(", axis-aligned", ", aligned")
        short[row] = s.replace("strong noise factors", "3 noise factors")
    y = np.arange(len(order))[::-1]
    for off, (mode, (label, color, _)) in zip((0.17, -0.17), [(m, styles[m]) for m in ("parallel", "mle")]):
        ax.barh(y + off, g.loc[order, mode], height=0.3, color=color, label=label)
    ax.set_yticks(y)
    ax.set_yticklabels([short[r] for r in order], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("runs in which the true number is selected (share)")
    ax.set_title("(b) what the two rules select", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig4_columns")


def figure5():
    """Wall time and peak memory by number of rows (37_cost, measured alone)."""
    d = pd.read_csv(SUMMARY / "S_37_cost.csv")
    styles = {"atdc_py": ("ATDC, Python", BLUE, "o", "-"), "atdc_r": ("ATDC, R", SKY, "s", "-"),
              "tomato": ("ToMATo on all rows", ORANGE, "v", "--"), "hdbscan": ("HDBSCAN", VERMILLION, "^", "--"),
              "kmeans": ("k-means", GREEN, "D", ":")}
    dims = sorted(d["d"].unique())
    fig, axes = plt.subplots(1, len(dims) + 1, figsize=(7.4, 3.0), constrained_layout=True)
    for ax, dim in zip(axes, dims):
        for method, (label, color, marker, ls) in styles.items():
            s = d[(d["method"] == method) & (d["d"] == dim)].sort_values("n")
            if len(s):
                ax.plot(s["n"], s["seconds"], marker=marker, ls=ls, color=color, label=label, ms=4.5, lw=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{dim} columns", loc="left")
        ax.set_xlabel("rows")
        ax.grid(True, which="major", color="#ececec", lw=0.5)
    loaded = "load" in str(d["condition"].iloc[0])
    axes[0].set_ylabel("CPU time of the fit (s)" if loaded else "wall time, one core (s)")
    ax = axes[-1]
    for method, (label, color, marker, ls) in styles.items():
        s = d[(d["method"] == method) & (d["d"] == dims[-1])].sort_values("n")
        if len(s):
            ax.plot(s["n"], s["rss_peak_mb"] / 1024, marker=marker, ls=ls, color=color, label=label, ms=4.5, lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"memory, {dims[-1]} columns", loc="left")
    ax.set_xlabel("rows")
    ax.set_ylabel("peak memory (GB)")
    ax.grid(True, which="major", color="#ececec", lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=7.5)
    save(fig, "fig5_cost")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    figures = {name[6:]: fn for name, fn in sorted(globals().items()) if name.startswith("figure") and name[6:].isdigit()}
    for key, draw in figures.items():
        if not args.only or key in args.only.split(","):
            draw()
