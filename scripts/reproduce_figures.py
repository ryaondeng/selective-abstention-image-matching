# -*- coding: utf-8 -*-
"""Regenerate Figs. 1-6 (PNG + PDF) directly from frozen evaluation outputs.

Usage (from release root):
    python scripts/reproduce_figures.py [--out results/figures]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

TABLES = "results/tables"
F_MAIN = f"{TABLES}/t17_main_20261123-103735.json"
F_SEC = f"{TABLES}/t17_secondary_20261123-105410.json"
F_G1 = f"{TABLES}/g1_20261119-121404.json"
F_SYN = f"{TABLES}/scene_correlation_r2.json"
PAIRS = {
    "lightglue_superpoint": "results/raw/t17_main_lightglue_superpoint_20261122-145320/pairs.csv.gz",
    "tiny_roma": "results/raw/t17_main_tiny_roma_20261122-212817/pairs.csv.gz",
}
MATCHERS = ("lightglue_superpoint", "tiny_roma")
NAMES = {"lightglue_superpoint": "LightGlue", "tiny_roma": "tiny-RoMa"}
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
ALPHA, NOMINAL, LINE = 0.10, 0.90, 0.85

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "legend.frameon": False,
})


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig1(out):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def T(*ls):
        return "\n".join(ls)

    def box(x0, x1, y0, y1, text, edge=INK2, lw=1.2, fs=7.4):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.0,rounding_size=1.2",
                                    fc="#fcfcfb", ec=edge, lw=lw))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.4)

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1.2, ls=ls,
                                     shrinkA=0, shrinkB=0))

    ax.text(1, 39.5, "Calibration (offline, ground truth used)", fontsize=8.5, color=INK2, va="center")
    ax.plot([0, 100], [20.5, 20.5], color=GRID, lw=1.2)
    ax.text(1, 18.2, "Deployment (online, no ground truth)", fontsize=8.5, color=INK2, va="center")

    box(1, 24, 24, 35, T("Calibration scenes", "(grouped by scene)", "violation label", r"$v=\mathbb{1}\{e>\tau\}$"))
    box(28, 47, 24, 35, T("Risk score", r"$s=1-\bar{c}$", "(mean match", "confidence)"))
    box(51, 82, 24, 35, T("Scene-level cluster bootstrap", r"upper bound $U_{\mathrm{CB}}(q)$", "fixed-sequence test, fixed grid,", "scene eligibility"), edge=BLUE, lw=1.6)
    ax.text(66.5, 22.1, r"baseline: per-pair CP ($U_{\mathrm{CP}}$, $k_{\min}$)", ha="center", va="center", fontsize=6.8, color=INK2)
    box(86, 99, 24, 35, T("Threshold", r"$\hat q$", "(or none:", "abstain all)"), edge=BLUE, lw=1.6)
    arrow(24.4, 29.5, 27.6, 29.5)
    arrow(47.4, 29.5, 50.6, 29.5)
    arrow(82.4, 29.5, 85.6, 29.5)

    box(1, 24, 2, 13, T("New image pair", r"$\rightarrow$ matcher", r"$\rightarrow$ score $s$"))
    box(28, 47, 2, 13, T(r"Compare $s$ with $\hat q$", "(no ground truth,", "no refitting)"))
    box(60, 99, 7.8, 13, T(r"$s\leq\hat q$: Accept (pass to localization)"), edge=BLUE)
    box(60, 99, 2, 6.8, T(r"$s>\hat q$: Abstain (pair not usable)"), edge=ORANGE)
    arrow(24.4, 7.5, 27.6, 7.5)
    arrow(47.4, 10.5, 59.6, 10.5)
    arrow(47.4, 4.5, 59.6, 4.5)

    ax.plot([92.5, 92.5, 37.5], [23.6, 15.8, 15.8], color=INK2, lw=1.2, ls="--")
    arrow(37.5, 15.8, 37.5, 13.4, ls="--")
    save(fig, out, "fig1_pipeline")


def fig2(syn, out):
    rows = {(r["method"], r["sigma"], r["m"], r["n_scenes"]): r for r in syn["rows"]}
    ms = (5, 15, 30)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, sg in zip(axes, (1.5, 3.0)):
        for meth, col, ls, mk, lab in (
            ("cp_fixed", ORANGE, "--", "s", "CP (per-pair)"),
            ("cluster_boot", BLUE, "-", "o", "CB (scene-level)"),
        ):
            rs = [rows[(meth, sg, m, 58)] for m in ms]
            y = np.array([r["coverage"] for r in rs])
            se = np.array([1.96 * np.sqrt(r["coverage"] * (1 - r["coverage"]) / r["reps"]) for r in rs])
            ax.fill_between(ms, y - se, y + se, color=col, alpha=0.16, lw=0)
            ax.plot(ms, y, ls=ls, marker=mk, color=col, lw=1.8, ms=5, mec="#fcfcfb", mew=1.2, label=lab)
        ax.axhline(NOMINAL, color=INK2, lw=0.9, ls=":")
        ax.text(30, NOMINAL + 0.006, "nominal 0.90", fontsize=7.5, color=INK2, va="bottom", ha="right")
        ax.set_xticks(ms)
        ax.set_ylim(0.6, 1.0)
        ax.set_xlabel("pairs per scene $m$ (58 scenes)")
        ax.set_title(rf"between-scene spread $\sigma$ = {sg}", loc="left", fontsize=9.5)
    axes[0].set_ylabel("exact satisfaction rate")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(r"Synthetic scene-correlation experiment ($\alpha=\delta$ = 0.10, 300 rounds; shaded: Monte Carlo 95% CI)",
                 x=0.01, ha="left", fontsize=9, color=INK2, y=1.02)
    save(fig, out, "fig2_scene_corr")


def fig3(main, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, mt in zip(axes, MATCHERS):
        pr = main["cells"][mt]["per_rep"]["S0"]
        for key, col, ls, lab in (("cp", ORANGE, "--", "CP (per-pair)"), ("cb", BLUE, "-", "CB (scene-level)")):
            R = np.asarray(pr[key]["R"], dtype=float)
            R = R[np.isfinite(R)]
            x = np.sort(R)
            y = np.arange(1, len(x) + 1) / len(x)
            ax.step(x, y, where="post", color=col, lw=1.6, ls=ls, label=f"{lab}")
            sat = float(np.mean(R <= ALPHA))
            ax.plot([ALPHA], [sat], "o", ms=6, color=col, mec="#fcfcfb", mew=1.5, zorder=5)
            y_lab = sat + (0.025 if key == "cb" else -0.025)
            ax.annotate(f"sat = {sat:.3f}", (ALPHA, sat), xytext=(0.175, y_lab), textcoords="data",
                        color=col, fontsize=8, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.65, shrinkA=2, shrinkB=5),
                        bbox=dict(fc="#fcfcfb", ec="none", alpha=0.85, pad=0.5))
        ax.axvline(ALPHA, color=INK2, lw=0.9, ls="--")
        ax.set_xlim(0.0, 0.40)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(r"population risk of accepted set, $R(\hat q)$")
        ax.set_title(NAMES[mt], loc="left", fontsize=9.5)
    axes[0].set_ylabel("fraction of rounds with $R(\\hat q) \\leq x$")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(r"DOTA, 1000 calibration rounds ($n_T$ = 29 scenes); dashed line: $\alpha$ = 0.10", x=0.01, ha="left", fontsize=9, color=INK2, y=1.02)
    save(fig, out, "fig3_dota_R_ecdf")


def fig4(main, sec, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    ns = (19, 29, 58, 116)
    for ax, mt in zip(axes, MATCHERS):
        cells = [sec["E10"][mt]["19"], main["cells"][mt], sec["E10"][mt]["58"], sec["E10"][mt]["116"]]
        cb = [c["S0"]["cb"] for c in cells]
        cp = [c["S0"]["cp"] for c in cells]
        ax.fill_between(ns, [c["sat_lo"] for c in cb], [c["sat_hi"] for c in cb], color=BLUE, alpha=0.18, lw=0)
        ax.plot(ns, [c["sat"] for c in cb], "-o", color=BLUE, lw=1.8, ms=5, mec="#fcfcfb", mew=1.2, label="CB (scene-level)")
        ax.plot(ns, [c["sat"] for c in cp], "--s", color=ORANGE, lw=1.8, ms=4.8, mec="#fcfcfb", mew=1.2, label="CP (per-pair)")
        ax.axhline(NOMINAL, color=INK2, lw=0.9, ls=":")
        ax.axhline(LINE, color=INK2, lw=0.9, ls="--")
        ax.axvline(29, color=INK2, lw=0.6, alpha=0.5)
        ax.text(30.5, 0.992, r"main design ($n_T$=29)", fontsize=7.5, color=INK2, va="top")
        if mt == MATCHERS[0]:
            ax.text(118, NOMINAL + 0.005, "nominal 0.90", ha="right", va="bottom", fontsize=7.5, color=INK2)
            ax.text(18.5, LINE + 0.006, "threshold 0.85", ha="left", va="bottom", fontsize=7.5, color=INK2,
                    bbox=dict(fc="#fcfcfb", ec="none", alpha=0.9, pad=0.5))
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_ylim(0.5, 1.0)
        ax.set_xlabel(r"calibration scenes $n_T$ (log scale)")
        ax.set_title(NAMES[mt], loc="left", fontsize=9.5)
    axes[0].set_ylabel("empirical satisfaction rate")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(r"DOTA calibration-budget sweep (shaded: Monte Carlo 95% CI of CB; $R$=1000 at $n_T$=29, $R$=500 elsewhere)",
                 x=0.01, ha="left", fontsize=9, color=INK2, y=1.02)
    save(fig, out, "fig4_budget_curve")


def fig5(out):
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"])
    rows = [("clean", "Clean"), ("gaussian_noise", "Gaussian noise"), ("motion_blur", "Motion blur"), ("low_light", "Low light"),
            ("jpeg", "JPEG"), ("low_resolution", "Low resolution"), ("mixed", "Mixed")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, mt in zip(axes, MATCHERS):
        d = pd.read_csv(PAIRS[mt], usecols=["condition", "viol"])
        rate = d.groupby("condition")["viol"].mean()
        M = np.full((len(rows), 3), np.nan)
        for i, (key, _) in enumerate(rows):
            if key in ("clean", "mixed"):
                M[i, 0] = rate[key]
            else:
                for lv in range(3):
                    M[i, lv] = rate[f"{key}:{lv}"]
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(3):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="#fcfcfb" if M[i, j] > 0.45 else INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["level 1 /\nsingle", "level 2", "level 3"])
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="#fcfcfb", lw=2)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(NAMES[mt], loc="left", fontsize=9.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("violation rate (error > 3 px)")
    cb.outline.set_visible(False)
    fig.suptitle("DOTA test-pool violation rates (55–56 scenes per condition)", x=0.01, ha="left", fontsize=9, color=INK2, y=1.01)
    save(fig, out, "fig5_condition_heat")


def fig6(g1, out):
    types = [("gaussian_noise", "Gaussian noise"), ("motion_blur", "Motion blur"), ("low_light", "Low light"),
             ("jpeg", "JPEG"), ("low_resolution", "Low resolution")]
    conds = [(f"{k}:{lv}", f"{lab}, level {lv + 1}") for k, lab in types for lv in range(3)]
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ys = np.arange(len(conds))[::-1]
    off = {"lightglue_superpoint": 0.17, "tiny_roma": -0.17}
    for mt, col in zip(MATCHERS, (BLUE, ORANGE)):
        v = g1["v1"][mt]
        d = np.array([v[c]["vs_clean"]["delta_ece_w10"] for c, _ in conds])
        lo = np.array([v[c]["vs_clean"]["ci_lower"] for c, _ in conds])
        hi = np.array([v[c]["vs_clean"]["ci_upper"] for c, _ in conds])
        ax.errorbar(d, ys + off[mt], xerr=[d - lo, hi - d], fmt="o", ms=5, color=col, mec="#fcfcfb", mew=1.0,
                    elinewidth=1.3, capsize=0)
        ax.plot([], [], "o", ms=5.5, color=col, mec="#fcfcfb", mew=1.0, label=NAMES[mt])
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([c[1] for c in conds])
    for k in range(1, len(types)):
        ax.axhline(ys[3 * k - 1] - 0.5 + 0.0, color=GRID, lw=1.0)
    ax.set_xlabel(r"$\Delta$ECE$_{w10}$ vs. clean (positive = larger calibration error)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.suptitle("HPatches viewpoint sequences (test, 29 scenes; bars: 95% bootstrap CI)", x=0.02, ha="left", fontsize=9, color=INK2, y=0.98)
    save(fig, out, "fig6_hpatches_dece")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m, s, g, y = load(F_MAIN), load(F_SEC), load(F_G1), load(F_SYN)
    fig1(a.out)
    fig2(y, a.out)
    fig3(m, a.out)
    fig4(m, s, a.out)
    fig5(a.out)
    fig6(g, a.out)


if __name__ == "__main__":
    main()
