#!/usr/bin/env python3
"""
Section 4 (Experimental evaluation) -- tables (CSV) and figures for the NO paper.

Expected layout (names are matched loosely, case/punctuation-insensitive):

    <root>/CEC2017[50Dim]/{experiment.csv, experiment_details.csv}
    <root>/CEC2017[100Dim]/...      ("1000Dim" is also accepted)
    <root>/CEC2020[20Dim]/...
    <root>/CEC2021[20Dim]/...
    <root>/CEC2022[20Dim]/...
    (the Zenodo folder names CEC2017-50D, CEC2017-100D, CEC2020-20D, ... are accepted too)

Usage
    python section4_analysis.py --root /path/to/root --out section4_out
    # a single suite / custom folder:
    python section4_analysis.py --suite CEC2022-20D=/path/to/folder --out out

Every file has one row per (optimizer, function, run) in experiment_details.csv
and Iter1..IterT best-so-far columns.  The final objective of a run is the last
Iter column.  Everything (ranks, tests, tables) is computed on the error
f(x) - f*, with errors < TOL treated as 0 (CEC convention).

Requires: numpy, pandas, scipy, matplotlib.
"""
import argparse
import re
import sys
import warnings
warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# CONFIGURATION  (edit here)
# =============================================================================
PROPOSED = "NO"
EXCLUDE = {"EO"}                       # dropped on load, never reported
RENAME = {"L_SHADE": "L-SHADE", "LSHADE": "L-SHADE", "L-SHADE": "L-SHADE"}
ALGO_ORDER = ["NO", "L-SHADE", "SHADE", "JADE", "SADE",
              "HHO", "INFO", "MPA", "SRA", "RIME", "RUN"]
DE_FAMILY = ["L-SHADE", "SHADE", "JADE", "SADE"]

POPSIZE = 20            # x-axis of convergence plots = iteration * POPSIZE (FEs)
MAX_FES = 50_000
ALPHA = 0.05
TOL = 1e-8              # errors below TOL are set to 0 (only if bias is known)
RANK_STAT = "median"    # statistic of the 30 runs used for per-function ranks
PAIRWISE_TEST = "mannwhitney"   # "mannwhitney" (independent runs) or "wilcoxon" (paired)
CURVE_STAT = "median"   # "median" or "mean" for convergence curves
SUBTRACT_BIAS = True    # report f - f* instead of raw f
CURVE_FLOOR = 1e-8      # floor for log-scale convergence plots

CEC2017_BIAS = {i: 100.0 * i for i in range(1, 31)}
CEC2020_BIAS = dict(zip(range(1, 11), [100, 1100, 700, 1900, 1700, 1600, 2100, 2200, 2400, 2500]))
CEC2021_BIAS = dict(CEC2020_BIAS)   # same optimum values as CEC2020 (check against your loader)
CEC2022_BIAS = dict(zip(range(1, 13), [300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700]))


def _cat(uni, basic, hyb, comp):
    d = {}
    for rng, name in ((uni, "Unimodal"), (basic, "Basic multimodal"),
                      (hyb, "Hybrid"), (comp, "Composition")):
        for i in rng:
            d[i] = name
    return d


CAT_2017 = _cat([1, 3], range(4, 11), range(11, 21), range(21, 31))   # F2 excluded
CAT_2020 = _cat([1], range(2, 5), range(5, 8), range(8, 11))
CAT_2022 = _cat([1], range(2, 6), range(6, 9), range(9, 13))
CATEGORIES = ["Unimodal", "Basic multimodal", "Hybrid", "Composition"]

SUITES = OrderedDict([
    ("CEC2017-50D", dict(folders=["CEC2017[50Dim]", "CEC2017-50D"], dim=50, n=29, official="5x10^5",
                         bias=CEC2017_BIAS, cat=CAT_2017, rep=[1, 8, 16, 24])),
    ("CEC2017-100D", dict(folders=["CEC2017[100Dim]", "CEC2017[1000Dim]", "CEC2017-100D"], dim=100, n=29,
                          official="10^6", bias=CEC2017_BIAS, cat=CAT_2017, rep=[1, 8, 16, 24])),
    ("CEC2020-20D", dict(folders=["CEC2020[20Dim]", "CEC2020-20D"], dim=20, n=10, official="10^7",
                         bias=CEC2020_BIAS, cat=CAT_2020, rep=[1, 4, 7, 10])),
    ("CEC2021-20D", dict(folders=["CEC2021[20Dim]", "CEC2021-20D"], dim=20, n=10, official="~10^6",
                         bias=CEC2021_BIAS, cat=CAT_2020, rep=[1, 4, 7, 10])),
    ("CEC2022-20D", dict(folders=["CEC2022[20Dim]", "CEC2022-20D"], dim=20, n=12, official="10^6",
                         bias=CEC2022_BIAS, cat=CAT_2022, rep=[1, 5, 7, 10])),
])

# Table 4.2 (edit to match your final settings)
PARAM_TABLE = [
    ("NO", "sigma_0 = 0.2, S_c = 5, sigma_min = 1/range, sigma_max = 0.5"),
    ("L-SHADE", "H = 6, p = 0.11, arc_rate = 1.4, min pop = 4 (original defaults)"),
    ("SHADE", "H = 100, p = 0.11, arc_rate = 2 (original defaults)"),
    ("JADE", "c = 0.1, p = 0.05 (original defaults)"),
    ("SADE", "original defaults"),
    ("HHO", "beta = 1.5 (original defaults)"),
    ("INFO", "original defaults"), ("MPA", "original defaults"),
    ("SRA", "original defaults"), ("RIME", "original defaults"), ("RUN", "original defaults"),
]

COLORS = {"NO": "#D55E00", "L-SHADE": "#0072B2", "SHADE": "#0072B2", "JADE": "#56B4E9",
          "SADE": "#56B4E9", "HHO": "#009E73", "INFO": "#E69F00", "MPA": "#CC79A7",
          "SRA": "#009E73", "RIME": "#E69F00", "RUN": "#CC79A7"}
LSTYLE = {"NO": "-", "L-SHADE": "-", "SHADE": "-.", "JADE": "--", "SADE": ":",
          "HHO": "-", "INFO": "-", "MPA": "-", "SRA": "--", "RIME": "--", "RUN": "--"}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})

CHECKS = []          # collected data-integrity messages


def note(msg):
    CHECKS.append(msg)
    print("  [check]", msg)


# =============================================================================
# LOADING
# =============================================================================
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_folder(root, candidates):
    root = Path(root)
    dirs = [d for d in root.iterdir() if d.is_dir()] if root.exists() else []
    for c in candidates:
        for d in dirs:
            if _norm(d.name) == _norm(c):
                return d
    return None


def fnum(name):
    m = re.search(r"\d+", str(name))
    if not m:
        raise ValueError(f"cannot parse function id from {name!r}")
    return int(m.group())


def load_suite(label, cfg, folder):
    folder = Path(folder)
    det = pd.read_csv(folder / "experiment_details.csv")
    det["Optimizer"] = det["Optimizer"].astype(str).str.strip().replace(RENAME)
    det = det[~det["Optimizer"].isin(EXCLUDE)].copy()
    det["fid"] = det["objfname"].map(fnum)
    iter_cols = sorted([c for c in det.columns if c.startswith("Iter")],
                       key=lambda c: int(c[4:]))
    n_iter = len(iter_cols)

    # Optimum value f* of every row, taken from the function number AS STORED in the data,
    # before any relabelling. opfunu 1.0.1 numbers CEC2017 as F1..F29 with the official F2
    # removed (opfunu F2 = official F3, ..., opfunu F29 = official F30) and gives opfunu Fk the
    # bias 100*k. The earlier version relabelled first and then subtracted the bias of the
    # official id (100*(k+1)), which understated every CEC2017 error except F1 by 100 and set
    # errors below 100 to zero.
    det["fstar"] = det.fid.map(lambda k: cfg["bias"].get(k, 0.0)) if SUBTRACT_BIAS else 0.0

    # CEC2017: F2 is excluded; handle both "f1..f30" (official numbering) and opfunu's "f1..f29"
    if label.startswith("CEC2017"):
        if 2 in set(det.fid) and det.fid.max() >= 30:
            det = det[det.fid != 2]
            note(f"{label}: F2 present in data and dropped (excluded per protocol).")
        elif det.fid.max() == 29 and det.fid.nunique() == 29:
            det["fid"] = det.fid.map(lambda k: k if k == 1 else k + 1)
            note(f"{label}: opfunu numbering f1..f29 mapped to official CEC2017 ids F1, F3..F30 "
                 f"(optimum values taken from the opfunu numbering).")

    algos = [a for a in ALGO_ORDER if a in set(det.Optimizer)]
    missing = [a for a in ALGO_ORDER if a not in algos]
    if missing:
        note(f"{label}: missing optimizers {missing}")
    funcs = sorted(det.fid.unique())
    if len(funcs) != cfg["n"]:
        note(f"{label}: found {len(funcs)} functions, expected {cfg['n']}.")

    finals, cmed, cmean, times = {}, {}, {}, []
    fstar_of = {}
    runs_per = set()
    mono_bad = 0
    for (a, f), g in det.groupby(["Optimizer", "fid"]):
        curves = g[iter_cols].to_numpy(float)
        runs_per.add(len(g))
        fst = g["fstar"].unique()
        if len(fst) != 1:
            raise SystemExit(f"{label}: inconsistent optimum values for {a}, F{f}: {fst}")
        b = float(fst[0])
        fstar_of[(a, f)] = b
        err = curves - b
        # best-so-far should be non-increasing
        mono_bad += int((np.diff(curves, axis=1) > 1e-9 * np.maximum(1, np.abs(curves[:, :-1]))).any(axis=1).sum())
        fin = err[:, -1].copy()
        if b:
            fin[fin < TOL] = 0.0
        finals[(a, f)] = fin
        cmed[(a, f)] = np.median(err, axis=0)
        cmean[(a, f)] = err.mean(axis=0)
        times.append(dict(Optimizer=a, fid=f, time=g["ExecutionTime"].mean()))
    if len(runs_per) != 1:
        raise SystemExit(f"{label}: unequal number of runs per (optimizer, function): {runs_per}")
    R = runs_per.pop()
    if mono_bad:
        note(f"{label}: {mono_bad} runs have increasing 'best-so-far' curves (check logging).")
    # budget consistency
    if n_iter * POPSIZE != MAX_FES:
        note(f"{label}: {n_iter} iterations x popsize {POPSIZE} = {n_iter*POPSIZE} FEs "
             f"(configured budget {MAX_FES}).")
    # raw-vs-aggregate file consistency
    ex = folder / "experiment.csv"
    if ex.exists():
        agg = pd.read_csv(ex)
        agg["Optimizer"] = agg["Optimizer"].astype(str).str.strip().replace(RENAME)
        agg = agg[~agg.Optimizer.isin(EXCLUDE)]
        agg["fid"] = agg.objfname.map(fnum)
        if label.startswith("CEC2017") and agg.fid.max() == 29 and agg.fid.nunique() == 29:
            agg["fid"] = agg.fid.map(lambda k: k if k == 1 else k + 1)
        last = iter_cols[-1]
        dev = 0.0
        for _, r in agg.iterrows():
            key = (r.Optimizer, r.fid)
            if key in cmean:
                raw_mean = cmean[key][-1] + fstar_of[key]
                dev = max(dev, abs(raw_mean - r[last]) / max(1.0, abs(r[last])))
        if dev > 1e-3:
            note(f"{label}: experiment.csv final means deviate from the per-run file by up to "
                 f"{dev:.2e} (relative). They should coincide.")
    return dict(label=label, cfg=cfg, algos=algos, funcs=funcs, runs=R, n_iter=n_iter,
                finals=finals, cmed=cmed, cmean=cmean, times=pd.DataFrame(times))


# =============================================================================
# STATISTICS
# =============================================================================
def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 0.0
    for i, idx in enumerate(order):
        prev = max(prev, min(1.0, (m - i) * p[idx]))
        adj[idx] = prev
    return adj


def a12(x, y):
    """P(x < y) + 0.5 P(x == y): probability that x (NO) is better (smaller)."""
    x = np.asarray(x)[:, None]
    y = np.asarray(y)[None, :]
    return float(((x < y).mean() + 0.5 * (x == y).mean()))


def pairwise_p(x, y):
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        return 1.0
    try:
        if PAIRWISE_TEST == "wilcoxon":
            d = np.asarray(x) - np.asarray(y)
            if np.all(d == 0):
                return 1.0
            return float(stats.wilcoxon(x, y, alternative="two-sided").pvalue)
        return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def stat_of(v):
    return np.median(v) if RANK_STAT == "median" else np.mean(v)


def analyse_suite(S):
    algos, funcs = S["algos"], S["funcs"]
    A, F = len(algos), len(funcs)
    M = np.array([[stat_of(S["finals"][(a, f)]) for f in funcs] for a in algos])
    ranks = np.apply_along_axis(stats.rankdata, 0, M)         # average ties, lower = better
    S["M"], S["ranks"] = M, ranks
    S["mean_rank"] = pd.Series(ranks.mean(axis=1), index=algos)

    # pairwise NO vs baselines (Holm over baselines per function)
    base = [a for a in algos if a != PROPOSED]
    rows = []
    for f in funcs:
        x = S["finals"][(PROPOSED, f)]
        raw = [pairwise_p(x, S["finals"][(b, f)]) for b in base]
        adj = holm(raw)
        for b, p, pa in zip(base, raw, adj):
            y = S["finals"][(b, f)]
            mx, my = np.median(x), np.median(y)
            A12 = a12(x, y)
            better = mx < my if mx != my else A12 > 0.5
            res = "Tie"
            if pa < ALPHA:
                res = "Win" if better else "Loss"
            rows.append(dict(suite=S["label"], fid=f, baseline=b, p_raw=p, p_holm=pa,
                             A12_NO_better=A12, median_NO=mx, median_base=my, result=res))
    S["pw"] = pd.DataFrame(rows)

    # Friedman omnibus (+ Iman-Davenport) and post-hoc vs NO
    S["friedman"] = friedman_block(ranks, algos, M)


def friedman_block(ranks, algos, M):
    k, N = ranks.shape
    out = {}
    chi, p = stats.friedmanchisquare(*[M[i] for i in range(k)])
    ff = (N - 1) * chi / (N * (k - 1) - chi) if N * (k - 1) - chi > 0 else np.inf
    p_id = stats.f.sf(ff, k - 1, (k - 1) * (N - 1))
    out.update(chi2=chi, p=p, FF=ff, p_ID=p_id, k=k, N=N)
    R = ranks.mean(axis=1)
    se = np.sqrt(k * (k + 1) / (6.0 * N))
    i0 = algos.index(PROPOSED)
    base = [i for i in range(k) if i != i0]
    z = np.array([(R[i] - R[i0]) / se for i in base])
    praw = 2 * stats.norm.sf(np.abs(z))
    padj = holm(praw)
    out["posthoc"] = pd.DataFrame(dict(baseline=[algos[i] for i in base],
                                       mean_rank=R[base], rank_NO=R[i0],
                                       rank_diff_base_minus_NO=R[base] - R[i0],
                                       z=z, p_raw=praw, p_holm=padj))
    return out


# =============================================================================
# TABLES
# =============================================================================
def fmt_sci(v):
    return "0" if v == 0 else f"{v:.3e}"


def make_tables(SS, out):
    T = Path(out) / "tables"
    T.mkdir(parents=True, exist_ok=True)
    labels = [S["label"] for S in SS]
    algos = [a for a in ALGO_ORDER if all(a in S["algos"] for S in SS)]
    base = [a for a in algos if a != PROPOSED]

    # ---- Table 4.1
    rows = []
    for S in SS:
        rows.append({"Suite": S["label"], "Dimension": S["cfg"]["dim"],
                     "# functions": len(S["funcs"]), "Official CEC budget": S["cfg"]["official"],
                     "Our budget (FEs)": MAX_FES, "Population size": POPSIZE,
                     "Runs": S["runs"], "Iterations recorded": S["n_iter"],
                     "Nmax/D": MAX_FES / S["cfg"]["dim"]})
    t41 = pd.DataFrame(rows)
    t41.to_csv(T / "table_4_1_suites.csv", index=False)
    pd.DataFrame(PARAM_TABLE, columns=["Algorithm", "Key parameters"]).to_csv(
        T / "table_4_2_parameters.csv", index=False)

    # ---- Table 4.3 Friedman mean ranks
    tab = pd.DataFrame({S["label"]: S["mean_rank"] for S in SS}).loc[algos]
    tab["Aggregate (mean of suites)"] = tab.mean(axis=1)
    pooled_ranks = np.concatenate([S["ranks"] for S in SS], axis=1)
    tab["Pooled (all functions)"] = pd.Series(pooled_ranks.mean(axis=1), index=algos)
    tab = tab.sort_values("Aggregate (mean of suites)")
    tab.insert(0, "Rank", range(1, len(tab) + 1))
    tab.round(3).to_csv(T / "table_4_3_friedman_ranks.csv", index_label="Algorithm")

    # ---- Friedman omnibus + post-hoc vs NO
    om, ph = [], []
    pooled_M = np.concatenate([S["M"] for S in SS], axis=1)
    blocks = [(S["label"], S["friedman"], S["algos"]) for S in SS]
    pooled = friedman_block(pooled_ranks, algos, pooled_M)
    blocks.append(("Pooled", pooled, algos))
    for lab, fr, al in blocks:
        om.append(dict(Suite=lab, k=fr["k"], N_functions=fr["N"], chi2=fr["chi2"], p_Friedman=fr["p"],
                       F_ImanDavenport=fr["FF"], p_ImanDavenport=fr["p_ID"]))
        d = fr["posthoc"].copy()
        d.insert(0, "Suite", lab)
        d["significant_holm"] = d.p_holm < ALPHA
        ph.append(d)
    pd.DataFrame(om).to_csv(T / "table_friedman_omnibus.csv", index=False)
    pd.concat(ph).to_csv(T / "table_posthoc_vs_NO_holm.csv", index=False)

    # ---- Table 4.4 W/T/L
    allpw = pd.concat([S["pw"] for S in SS])
    allpw.to_csv(T / "table_B_all_pairwise_long.csv", index=False)
    wtl = pd.DataFrame(index=base)
    for lab in labels:
        d = allpw[allpw.suite == lab]
        wtl[lab] = [wtl_str(d[d.baseline == b]) for b in base]
    wtl[f"Aggregate (of {sum(len(S['funcs']) for S in SS)})"] = [
        wtl_str(allpw[allpw.baseline == b]) for b in base]
    wtl.to_csv(T / "table_4_4_wtl.csv", index_label="Baseline")
    # numeric version
    num = []
    for b in base:
        for lab in labels + ["Aggregate"]:
            d = allpw[(allpw.baseline == b) & ((allpw.suite == lab) | (lab == "Aggregate"))]
            num.append(dict(baseline=b, suite=lab, Win=(d.result == "Win").sum(),
                            Tie=(d.result == "Tie").sum(), Loss=(d.result == "Loss").sum(),
                            mean_A12_NO_better=d.A12_NO_better.mean()))
    pd.DataFrame(num).to_csv(T / "table_4_4_wtl_numeric_with_effect_size.csv", index=False)

    # ---- Appendix A / B per suite
    for S in SS:
        lab = S["label"]
        a_rows, b_rows, r_rows, long_rows = [], [], [], []
        for j, f in enumerate(S["funcs"]):
            r1, r2, r3 = {"Function": f"F{f}"}, {"Function": f"F{f}"}, {"Function": f"F{f}"}
            for i, a in enumerate(S["algos"]):
                v = S["finals"][(a, f)]
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                r1[a] = f"{fmt_sci(med)} ({fmt_sci(q3 - q1)})"
                r2[a] = f"{fmt_sci(v.mean())} ({fmt_sci(v.std(ddof=1))})"
                r3[a] = S["ranks"][i, j]
                long_rows.append(dict(suite=lab, fid=f, category=S["cfg"]["cat"].get(f, "?"), algo=a,
                                      median=med, q1=q1, q3=q3, mean=v.mean(), std=v.std(ddof=1),
                                      min=v.min(), max=v.max(), rank=S["ranks"][i, j]))
            a_rows.append({"Function": r1["Function"], **{a: r1[a] for a in S["algos"]}})
            r_rows.append({"Function": r3["Function"], **{a: r3[a] for a in S["algos"]}})
            c = {"Function": f"F{f}"}
            d = S["pw"][S["pw"].fid == f].set_index("baseline")
            for b in base:
                c[b] = d.loc[b, "p_holm"]
            b_rows.append(c)
            S.setdefault("meanstd", []).append(r2)
        pd.DataFrame(a_rows).to_csv(T / f"table_A_median_IQR_{lab}.csv", index=False)
        pd.DataFrame(S["meanstd"]).to_csv(T / f"table_A_mean_std_{lab}.csv", index=False)
        pd.DataFrame(r_rows).to_csv(T / f"table_A_function_ranks_{lab}.csv", index=False)
        pd.DataFrame(b_rows).to_csv(T / f"table_B_pHolm_{lab}.csv", index=False)
        pd.DataFrame(long_rows).to_csv(T / f"all_final_stats_long_{lab}.csv", index=False)

    # ---- Rank by function category (pooled + per suite)
    long = []
    for S in SS:
        for j, f in enumerate(S["funcs"]):
            for i, a in enumerate(S["algos"]):
                long.append(dict(suite=S["label"], fid=f, cat=S["cfg"]["cat"].get(f, "?"),
                                 algo=a, rank=S["ranks"][i, j]))
    L = pd.DataFrame(long)
    pc = L.pivot_table(index="algo", columns="cat", values="rank", aggfunc="mean")[CATEGORIES].loc[algos]
    pc["All"] = L.groupby("algo")["rank"].mean()
    cnt = L[L.algo == PROPOSED].groupby("cat").size().reindex(CATEGORIES)
    pc.loc["(# functions)"] = list(cnt.values) + [cnt.sum()]
    pc.round(3).to_csv(T / "table_4_5_rank_by_category_pooled.csv", index_label="Algorithm")
    ps = L.pivot_table(index=["suite", "cat"], columns="algo", values="rank", aggfunc="mean")[algos]
    ps.round(3).to_csv(T / "table_4_5_rank_by_category_per_suite.csv")

    # ---- Computational cost
    tt = pd.concat([S["times"].assign(suite=S["label"]) for S in SS])
    c = tt.groupby(["suite", "Optimizer"])["time"].mean().unstack()[algos]
    c["_"] = 0
    c = c.drop(columns="_")
    rel = c.div(c[PROPOSED], axis=0)
    c.round(3).to_csv(T / "table_cost_mean_time_per_run.csv")
    rel.round(3).to_csv(T / "table_cost_relative_to_NO.csv")

    # ---- Sensitivity of mean ranks to the ranking rule
    sens = {}
    for S in SS:
        for rule in ("median", "mean", "per-run (Friedman over runs)"):
            if rule == "per-run (Friedman over runs)":
                rk = np.mean([stats.rankdata([S["finals"][(a, f)][r] for a in S["algos"]])
                              for f in S["funcs"] for r in range(S["runs"])], axis=0)
            else:
                fn = np.median if rule == "median" else np.mean
                Mx = np.array([[fn(S["finals"][(a, f)]) for f in S["funcs"]] for a in S["algos"]])
                rk = np.apply_along_axis(stats.rankdata, 0, Mx).mean(axis=1)
            sens[(S["label"], rule)] = pd.Series(rk, index=S["algos"])
    pd.DataFrame(sens).loc[algos].round(3).to_csv(T / "table_rank_sensitivity_to_ranking_rule.csv")

    # ---- Per-function rank spread for NO (distribution facts)
    sp = []
    for S in SS:
        for a in S["algos"]:
            r = S["ranks"][S["algos"].index(a)]
            q1, med, q3 = np.percentile(r, [25, 50, 75])
            sp.append(dict(suite=S["label"], algo=a, mean=r.mean(), median=med, q1=q1, q3=q3,
                           iqr=q3 - q1, best=r.min(), worst=r.max()))
    pd.DataFrame(sp).round(3).to_csv(T / "table_rank_distribution_summary.csv", index=False)
    return dict(tab=tab, wtl_long=allpw, algos=algos, base=base, pooled=pooled,
                pooled_ranks=pooled_ranks, L=L, sp=pd.DataFrame(sp), pc=pc, omni=pd.DataFrame(om))


def wtl_str(d):
    return f"{(d.result == 'Win').sum()}/{(d.result == 'Tie').sum()}/{(d.result == 'Loss').sum()}"


# =============================================================================
# FIGURES
# =============================================================================
def save(fig, out, name):
    d = Path(out) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


SHORT_CAT = {"Unimodal": "unimodal", "Basic multimodal": "multimodal", "Hybrid": "hybrid",
             "Composition": "composition"}


def curve_panel(ax, S, f, algos, title):
    d = S["cmed"] if CURVE_STAT == "median" else S["cmean"]
    x = np.arange(1, S["n_iter"] + 1) * POPSIZE
    for a in algos[::-1]:
        y = np.maximum(d[(a, f)], CURVE_FLOOR)
        ax.plot(x, y, color=COLORS[a], ls=LSTYLE[a], lw=3 if a == PROPOSED else 1.2,
                zorder=10 if a == PROPOSED else 2, label=a)
    ax.set_yscale("log")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(alpha=.25)
    ax.set_xlim(0, MAX_FES)


def shared_legend(fig, algos, y=-0.02):
    handles = [plt.Line2D([], [], color=COLORS[a], ls=LSTYLE[a], lw=3 if a == PROPOSED else 1.5)
               for a in algos]
    fig.legend(handles, algos, loc="lower center", ncol=min(len(algos), 11), frameon=False,
               bbox_to_anchor=(0.5, y))


def fig_convergence(SS, out, algos):
    ylab = "Error  f(x) - f*" if SUBTRACT_BIAS else "Best-so-far fitness"
    stat = CURVE_STAT
    main = [S for S in SS if S["label"] in ("CEC2017-50D", "CEC2017-100D")]
    others = [S for S in SS if S not in main]
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for group, name in ((main, "fig_4_1_convergence_CEC2017"), (others, "fig_A_convergence_other_suites")):
        if not group:
            continue
        ncol = 4
        fig, axs = plt.subplots(len(group), ncol, figsize=(13, 2.9 * len(group)), squeeze=False)
        letters = iter("abcdefghijklmnopqrstuvwxyz")
        for r, S in enumerate(group):
            for c, f in enumerate(S["cfg"]["rep"]):
                if f not in S["funcs"]:
                    axs[r, c].axis("off")
                    continue
                cat = S["cfg"]["cat"].get(f, "")
                curve_panel(axs[r, c], S, f, S["algos"],
                            f"({next(letters)}) F{f} ({SHORT_CAT.get(cat, cat)})")
                if c == 0:
                    axs[r, c].set_ylabel(f"{S['label']}\n{ylab}")
                if r == len(group) - 1:
                    axs[r, c].set_xlabel("Function evaluations")
        shared_legend(fig, algos, y=-0.03)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        save(fig, out, name)
    # all functions per suite (appendix)
    for S in SS:
        n = len(S["funcs"])
        ncol = 5 if n > 12 else 4
        nrow = int(np.ceil(n / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow), squeeze=False)
        for k, ax in enumerate(axs.ravel()):
            if k >= n:
                ax.axis("off")
                continue
            f = S["funcs"][k]
            curve_panel(ax, S, f, S["algos"], f"F{f}")
            if k % ncol == 0:
                ax.set_ylabel(ylab)
        shared_legend(fig, algos, y=-0.01)
        fig.suptitle(f"{S['label']}: {stat} convergence over {S['runs']} runs", y=1.0)
        fig.tight_layout(rect=(0, 0.04, 1, 0.98))
        save(fig, out, f"fig_A_convergence_all_{S['label']}")


def draw_rank_box(ax, ranks_by_algo, title):
    order = sorted(ranks_by_algo, key=lambda a: np.mean(ranks_by_algo[a]))
    rng = np.random.default_rng(0)
    for i, a in enumerate(order):
        v = np.asarray(ranks_by_algo[a])
        y = len(order) - 1 - i
        col = "#D55E00" if a == PROPOSED else "#9ecae1"
        #ax.boxplot([v], positions=[y], orientation="horizontal", widths=.6, whis=(0, 100), patch_artist=True,
        ax.boxplot([v], positions=[y], vert=False, widths=.6, whis=(0, 100), patch_artist=True,
                   boxprops=dict(facecolor=col, alpha=.85, edgecolor="k"),
                   medianprops=dict(color="k", lw=2.2), whiskerprops=dict(lw=1),
                   capprops=dict(lw=1), showfliers=False, manage_ticks=False)
        ax.scatter(v, y + rng.uniform(-.18, .18, len(v)), s=9, c="k", alpha=.5, zorder=3, lw=0)
        ax.scatter([v.mean()], [y], marker="D", s=38, c="w", edgecolor="k", lw=1.3, zorder=5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1])
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == PROPOSED:
            lbl.set_color("#D55E00")
            lbl.set_fontweight("bold")
    ax.set_xlim(.5, 11.5)
    ax.set_xticks(range(1, 12))
    ax.grid(axis="x", alpha=.3)
    ax.set_title(title, fontweight="bold")


def fig_rank_boxplots(SS, out, R):
    algos = R["algos"]
    panels = [(S["label"], {a: S["ranks"][S["algos"].index(a)] for a in algos}, len(S["funcs"])) for S in SS]
    pr = R["pooled_ranks"]
    panels.append(("All suites pooled", {a: pr[i] for i, a in enumerate(algos)}, pr.shape[1]))
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13, 4.6 * nrow), squeeze=False)
    for ax, (lab, d, n) in zip(axs.ravel(), panels):
        draw_rank_box(ax, d, f"{lab}  (n = {n})")
        ax.set_xlabel("Rank within function (1 = best)")
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, out, "fig_4_2_rank_boxplots")


def fig_category_heatmap(SS, out, R):
    pc = R["pc"].drop(index="(# functions)")[CATEGORIES + ["All"]].astype(float)
    pc = pc.sort_values("All")
    cnt = R["pc"].loc["(# functions)"]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(pc.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=11)
    ax.set_xticks(range(pc.shape[1]))
    ax.set_xticklabels([f"{c}\n(n={int(cnt[c])})" for c in pc.columns], fontsize=8)
    ax.set_yticks(range(pc.shape[0]))
    ax.set_yticklabels(pc.index)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == PROPOSED:
            lbl.set_color("#D55E00")
            lbl.set_fontweight("bold")
    for i in range(pc.shape[0]):
        for j in range(pc.shape[1]):
            ax.text(j, i, f"{pc.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Mean rank by function category (pooled over suites)", fontweight="bold")
    fig.colorbar(im, ax=ax, label="mean rank (1 = best)")
    save(fig, out, "fig_4_3_rank_by_category")


def fig_wtl(SS, out, R):
    d = R["wtl_long"]
    base = R["base"]
    W = [(d[(d.baseline == b)].result == "Win").sum() for b in base]
    T = [(d[(d.baseline == b)].result == "Tie").sum() for b in base]
    Lo = [(d[(d.baseline == b)].result == "Loss").sum() for b in base]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(base))[::-1]
    ax.barh(y, W, color="#2ca25f", label="NO wins")
    ax.barh(y, T, left=W, color="#bdbdbd", label="Tie")
    ax.barh(y, Lo, left=np.array(W) + np.array(T), color="#de2d26", label="NO loses")
    ax.set_yticks(y)
    ax.set_yticklabels(base)
    ax.set_xlabel(f"# functions (of {W[0] + T[0] + Lo[0]}); Holm-corrected, alpha = {ALPHA}")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.12))
    save(fig, out, "fig_4_4_wtl_bars")


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426}


def fig_cd(out, R):
    pr, algos = R["pooled_ranks"], R["algos"]
    k, N = pr.shape
    ranks = pr.mean(axis=1)
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * N))
    order = np.argsort(ranks)
    names = [algos[i] for i in order]
    r = ranks[order]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    lo, hi = 1, k
    px = lambda v: 0.82 - 0.64 * (v - lo) / (hi - lo)       # best rank on the right
    ya = 0.62
    ax.plot([px(lo), px(hi)], [ya, ya], "k", lw=1.2)
    for t in range(lo, hi + 1):
        ax.plot([px(t)] * 2, [ya, ya + .015], "k", lw=1)
        ax.text(px(t), ya + .025, str(t), ha="center", fontsize=8)
    # CD scale
    ax.plot([px(lo), px(lo + cd)], [.95, .95], "k", lw=2)
    ax.text((px(lo) + px(lo + cd)) / 2, .97, f"CD = {cd:.2f}", ha="center", fontsize=8)
    half = (k + 1) // 2
    for i, (n, v) in enumerate(zip(names, r)):
        right = i < half
        j = i if right else i - half
        y = ya - .08 - .07 * j
        xl = .84 if right else .16
        ax.plot([px(v), px(v), xl], [ya, y, y], "k", lw=.8)
        ax.text(xl + (.01 if right else -.01), y, f"{n} ({v:.2f})", ha="left" if right else "right",
                va="center", fontsize=9, color="#D55E00" if n == PROPOSED else "k",
                fontweight="bold" if n == PROPOSED else "normal")
    # cliques (not significantly different at alpha=.05)
    cl, last = [], -1
    for i in range(k):
        j = max(jj for jj in range(i, k) if r[jj] - r[i] < cd)
        if j > i and j > last:
            cl.append((i, j))
            last = j
    for c, (i, j) in enumerate(cl):
        yb = ya + .09 + .035 * c
        ax.plot([px(r[i]) + .004, px(r[j]) - .004], [yb, yb], "k", lw=3, solid_capstyle="butt")
    ax.set_title(f"Nemenyi critical-difference diagram (pooled, N = {N} functions, alpha = 0.05)",
                 fontweight="bold")
    save(fig, out, "fig_4_5_critical_difference")


# =============================================================================
# TEXT SUMMARY (numbers + automatic claim checks)
# =============================================================================
def write_summary(SS, out, R):
    algos, base = R["algos"], R["base"]
    tab = R["tab"]
    sp = R["sp"]
    L = []
    P = L.append
    P("# Section 4 -- computed facts (use these numbers in the text)\n")
    P(f"Algorithms compared: {', '.join(algos)}  (NO + {len(base)} baselines). "
      f"Runs per (function, algorithm): {SS[0]['runs']}. "
      f"Functions: {sum(len(S['funcs']) for S in SS)}.  Ranking statistic: {RANK_STAT} of final error; "
      f"pairwise test: {PAIRWISE_TEST}, Holm over {len(base)} baselines per function.\n")
    P("## NO's position")
    for S in SS:
        mr = S["mean_rank"].sort_values()
        pos = list(mr.index).index(PROPOSED) + 1
        nxt = mr.index[pos - 2] if pos > 1 else None
        P(f"- {S['label']}: NO mean rank {mr[PROPOSED]:.2f}, position {pos}/{len(mr)}; "
          f"top-3 = {', '.join(f'{a} {v:.2f}' for a, v in mr.head(3).items())}"
          + (f"; gap to the algorithm just above ({nxt}) = {mr[PROPOSED] - mr[nxt]:.2f}" if nxt else ""))
    agg = tab["Aggregate (mean of suites)"].sort_values()
    P(f"- Aggregate: NO {agg[PROPOSED]:.2f}, position {list(agg.index).index(PROPOSED) + 1}/{len(agg)}.")
    nonDE = [a for a in algos if a not in DE_FAMILY + [PROPOSED]]
    ok = all(S["mean_rank"][PROPOSED] < S["mean_rank"][nonDE].min() for S in SS)
    P(f"- NO is better (lower mean rank) than every non-DE metaheuristic in every suite: **{ok}**")
    om = R["omni"]
    P("\n## Friedman omnibus")
    for _, r in om.iterrows():
        P(f"- {r.Suite}: chi2 = {r.chi2:.2f}, p = {r.p_Friedman:.2e}; Iman-Davenport p = {r.p_ImanDavenport:.2e}")
    P("\n## Post-hoc vs NO (Holm, pooled over all functions)")
    ph = R["pooled"]["posthoc"]
    for _, r in ph.iterrows():
        P(f"- {r.baseline}: rank diff (baseline - NO) = {r.rank_diff_base_minus_NO:+.2f}, "
          f"p_holm = {r.p_holm:.3g} -> {'significant' if r.p_holm < ALPHA else 'not significant'}")
    P("\n## Win/Tie/Loss of NO (aggregate)")
    d = R["wtl_long"]
    for b in base:
        x = d[d.baseline == b]
        P(f"- vs {b}: {wtl_str(x)}   (mean A12 = {x.A12_NO_better.mean():.2f})")
    P("\n## Rank distribution (per-function ranks) -- check any statement about the box plots")
    for S in SS:
        s = sp[sp.suite == S["label"]].set_index("algo")
        P(f"- {S['label']}: NO median {s.loc[PROPOSED, 'median']:.1f}, IQR {s.loc[PROPOSED, 'iqr']:.1f}, "
          f"best {s.loc[PROPOSED, 'best']:.1f}, worst {s.loc[PROPOSED, 'worst']:.1f}; "
          f"narrowest IQR among algorithms: {s['iqr'].idxmin()} ({s['iqr'].min():.1f}); "
          f"widest: {s['iqr'].idxmax()} ({s['iqr'].max():.1f}); "
          f"lowest median: {', '.join(s.index[s['median'] == s['median'].min()])}")
    P("\n## Rank-vs-W/T/L disagreements (rank order says NO is ahead but it loses more than it wins, or vice versa)")
    any_dis = False
    for S in SS:
        dd = d[d.suite == S["label"]]
        for b in base:
            x = dd[dd.baseline == b]
            w, l = (x.result == "Win").sum(), (x.result == "Loss").sum()
            rk = S["mean_rank"][PROPOSED] < S["mean_rank"][b]
            if (rk and l > w) or ((not rk) and w > l):
                any_dis = True
                P(f"- {S['label']} vs {b}: mean ranks NO {S['mean_rank'][PROPOSED]:.2f} vs {S['mean_rank'][b]:.2f}; "
                  f"W/T/L = {wtl_str(x)}")
    if not any_dis:
        P("- none")
    P("\n## Rank by function category (pooled)")
    pc = R["pc"]
    P("```\n" + pc.round(2).to_string() + "\n```")
    P("\n## Budget per dimension (confound between dimension and budget)")
    for S in SS:
        P(f"- {S['label']}: Nmax/D = {MAX_FES / S['cfg']['dim']:.0f}")
    P("\n## Data-integrity notes")
    P("\n".join(f"- {c}" for c in CHECKS) if CHECKS else "- none")
    P("\n## Things to confirm in the text (cannot be verified from the files)")
    P("- Convergence x-axis = iteration x population size. If NO spends extra evaluations on escape jumps "
      "(Eq. 15) or L-SHADE shrinks its population, confirm that the recorded curves are aligned by FEs and "
      "that every algorithm stopped at the same number of FEs.")
    P("- ExecutionTime unit (assumed seconds), Python and package versions, machine.")
    (Path(out) / "section4_numbers.md").write_text("\n".join(L), encoding="utf-8")


def write_captions(SS, out):
    labs = ", ".join(S["label"] for S in SS)
    txt = f"""Figure 4.1. {CURVE_STAT.capitalize()} convergence (over {SS[0]['runs']} independent runs) of the error f(x) - f* on
representative CEC2017 functions at 50D (top row) and 100D (bottom row): unimodal (F1), basic multimodal (F8),
hybrid (F16) and composition (F24). Vertical axis: log scale, errors floored at {CURVE_FLOOR:g}. Horizontal axis:
function evaluations (iterations x population size {POPSIZE}). NO is the thick orange line.

Figure 4.2. Distribution of per-function ranks (1 = best) among the {len(SS[0]['algos'])} algorithms for each suite and
for all functions pooled (n = number of functions). Each grey point is one function; box = inter-quartile range, thick
bar = median, diamond = mean, whiskers = min and max. Ranks are computed from the {RANK_STAT} final error over
{SS[0]['runs']} runs (ties receive average ranks). Algorithms are sorted by mean rank; NO is orange.

Figure 4.3. Mean per-function rank by function category, pooled over {labs}.

Figure 4.4. Pairwise outcome of NO against each baseline over all functions ({PAIRWISE_TEST} test, Holm-corrected, alpha = {ALPHA}).

Figure 4.5. Critical-difference diagram of the mean ranks over all functions pooled (Nemenyi test, alpha = 0.05).
Algorithms connected by a bar are not significantly different.

Figure A.x. All-function convergence plots per suite.
"""
    (Path(out) / "captions.txt").write_text(txt, encoding="utf-8")


# =============================================================================
# MAIN
# =============================================================================
def main():
    global TOL, RANK_STAT, PAIRWISE_TEST, CURVE_STAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="folder that contains the suite folders")
    ap.add_argument("--suite", action="append", default=[],
                    help="LABEL=FOLDER (repeatable), e.g. CEC2022-20D=/data/cec2022")
    ap.add_argument("--out", default="section4_out")
    ap.add_argument("--tol", type=float, default=TOL, help="errors below this are set to 0 (0 disables)")
    ap.add_argument("--rank-stat", choices=["median", "mean"], default=RANK_STAT)
    ap.add_argument("--test", choices=["mannwhitney", "wilcoxon"], default=PAIRWISE_TEST)
    ap.add_argument("--curve-stat", choices=["median", "mean"], default=CURVE_STAT)
    args = ap.parse_args()
    TOL, RANK_STAT, PAIRWISE_TEST, CURVE_STAT = args.tol, args.rank_stat, args.test, args.curve_stat
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    given = dict(s.split("=", 1) for s in args.suite)
    SS = []
    for label, cfg in SUITES.items():
        folder = Path(given[label]) if label in given else find_folder(args.root, cfg["folders"])
        if folder is None or not (folder / "experiment_details.csv").exists():
            print(f"[skip] {label}: folder with experiment_details.csv not found")
            continue
        print(f"[load] {label} <- {folder}")
        SS.append(load_suite(label, cfg, folder))
    if not SS:
        sys.exit("No suites found.")
    common = [a for a in ALGO_ORDER if all(a in S["algos"] for S in SS)]
    if PROPOSED not in common:
        sys.exit("NO not found in all suites.")
    for S in SS:
        S["algos"] = [a for a in S["algos"] if a in common]
        analyse_suite(S)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R = make_tables(SS, out)
    fig_convergence(SS, out, common)
    fig_rank_boxplots(SS, out, R)
    fig_category_heatmap(SS, out, R)
    fig_wtl(SS, out, R)
    fig_cd(out, R)
    write_summary(SS, out, R)
    write_captions(SS, out)
    (out / "data_checks.txt").write_text("\n".join(CHECKS) if CHECKS else "no issues detected", encoding="utf-8")
    print(f"\nDone -> {out.resolve()}")


if __name__ == "__main__":
    main()
