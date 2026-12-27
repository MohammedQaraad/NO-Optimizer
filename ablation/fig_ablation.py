# -*- coding: utf-8 -*-
"""Figure for the main-protocol ablation: (a) W/T/L of NO against each variant
over all functions, (b) pooled Friedman mean rank of every variant.

    python ablation/fig_ablation.py --data ablation_out --out figures
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import pandas as pd                      # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 11, "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="ablation_out")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
pw = pd.read_csv(os.path.join(a.data, "ablation_pairwise.csv"))
rk = pd.read_csv(os.path.join(a.data, "ablation_ranks_posthoc.csv"))
variants = list(dict.fromkeys(pw["variant"]))
n_fun = pw.groupby("variant").size().iloc[0]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
y = range(len(variants))[::-1]
W = [(pw[pw.variant == v].result_for_NO == "Win").sum() for v in variants]
T = [(pw[pw.variant == v].result_for_NO == "Tie").sum() for v in variants]
L = [(pw[pw.variant == v].result_for_NO == "Loss").sum() for v in variants]
ax.barh(list(y), W, color="#009E73", label="full NO better")
ax.barh(list(y), T, left=W, color="#BDBDBD", label="no significant difference")
ax.barh(list(y), L, left=[w + t for w, t in zip(W, T)], color="#D55E00", label="variant better")
ax.set_yticks(list(y))
ax.set_yticklabels(variants)
ax.set_xlabel("number of functions (of %d); paired Wilcoxon, Holm, $\\alpha$ = 0.05" % n_fun)
ax.set_title("(a) Full NO against each variant")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
p = rk[rk.suite == "Pooled"].sort_values("mean_rank")
cols = ["#D55E00" if v == "NO" else ("#555555" if s is True or s == "True" else "#9ecae1")
        for v, s in zip(p.variant, p.significant_holm)]
ax2.barh(range(len(p))[::-1], p.mean_rank, color=cols, edgecolor="black", linewidth=0.6)
ax2.set_yticks(range(len(p))[::-1])
ax2.set_yticklabels(p.variant)
ax2.set_xlabel("pooled Friedman mean rank (1 = best)")
ax2.set_title("(b) Mean rank; dark = differs from NO (Holm)")
os.makedirs(a.out, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(a.out, "fig_ablation_main_protocol." + ext), dpi=300)
print("saved", os.path.join(a.out, "fig_ablation_main_protocol.[pdf|png]"))
