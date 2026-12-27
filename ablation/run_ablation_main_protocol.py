# -*- coding: utf-8 -*-
"""
Ablation of NO under the main protocol of Section 4 (does the state-dependent
trigger matter?).

Protocol: the five configurations of Section 4 (CEC2017-50D, CEC2017-100D,
CEC2020-20D, CEC2021-20D, CEC2022-20D; 90 functions), N = 20, an EXACT budget
of 50,000 function evaluations per run for every variant, 30 runs. Run r uses
seed r for every variant, so the initial populations are identical and the
runs are paired.

Stages (each one can be resumed; finished runs are skipped):
    check      NO_variant("NO") reproduces optimizers/NO.py draw for draw
    calibrate  strike frequency of NO per function (5 extra runs, seeds 10000+)
               and the evaluations the Section 4 protocol (2,500 iterations)
               really used
    run        all variants x functions x runs  ->  ablation_runs.csv
    analyse    tests, ranks, W/T/L, mechanism statistics, numbers summary
    all        calibrate + run + analyse

Usage (from the NO-Optimizer repository root, so that optimizers/NO.py and
opfunu are importable):
    python ablation/run_ablation_main_protocol.py --stage check
    python ablation/run_ablation_main_protocol.py --stage all --jobs 32 --out ablation_out
    python ablation/run_ablation_main_protocol.py --stage all --smoke --out /tmp/abl_smoke
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from no_variants import VARIANTS, NO_variant          # noqa: E402

POP, BUDGET, RUNS, ALPHA, TOL = 20, 50_000, 30, 0.05, 1e-8
CALIB_RUNS, CALIB_SEED0 = 5, 10_000
SECTION4_ITERS = 2_500                                 # Section 4: 2,500 iterations
SUITES = {
    "CEC2017-50D": (2017, 50, [1] + list(range(3, 31))),
    "CEC2017-100D": (2017, 100, [1] + list(range(3, 31))),
    "CEC2020-20D": (2020, 20, list(range(1, 11))),
    "CEC2021-20D": (2021, 20, list(range(1, 11))),
    "CEC2022-20D": (2022, 20, list(range(1, 13))),
}
BASE = [v for v in VARIANTS if v != "NO"]


# ------------------------------------------------------------------ problems
_CACHE = {}


CEC2017_SOURCE = "opfunu"          # or "cec2017py" (set by --cec2017-source)


class _Problem:
    def __init__(self, year, fid, dim):
        if year == 2017 and CEC2017_SOURCE == "cec2017py":
            # cec2017-py (D. Tilley): f1..f30 take an (m, D) array; optimum 100 * i
            try:
                import cec2017.functions as c17
            except ImportError as e:
                raise RuntimeError("--cec2017-source cec2017py needs the cec2017 package (%s)" % e)
            fn = getattr(c17, "f%d" % fid)
            self.lb, self.ub, self.f_star = [-100.0] * dim, [100.0] * dim, 100.0 * fid
            self._f = lambda x: fn(np.asarray(x, dtype=float).reshape(1, -1))[0]
            return
        import opfunu
        cls = getattr(opfunu.cec_based, "F%d%d" % (fid, year), None)
        if cls is None:
            raise RuntimeError("opfunu has no F%d%d" % (fid, year))
        p = cls(ndim=dim)
        self.lb, self.ub = list(map(float, p.lb)), list(map(float, p.ub))
        self.f_star, self._f = float(p.f_global), p.evaluate

    def evaluate(self, x):
        return float(self._f(np.asarray(x, dtype=float)))


def _parse_funcs(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def validate(suites):
    """Build every problem once in the main process; stop before any run if one is missing."""
    bad = []
    for s in suites:
        for f in SUITES[s][2]:
            try:
                problem(s, f)
            except Exception as e:                     # noqa: BLE001
                bad.append("%s F%d: %s" % (s, f, e))
    if bad:
        raise SystemExit("cannot build these problems, nothing was run:\n  " + "\n  ".join(bad)
                         + "\nUse the same CEC2017 functions and source as Section 4: "
                           "--cec2017-funcs and --cec2017-source (see README).")


def problem(suite, fid):
    key = (suite, fid)
    if key not in _CACHE:
        year, dim, _ = SUITES[suite]
        _CACHE[key] = _Problem(year, fid, dim)
    return _CACHE[key]


# ------------------------------------------------------------------ workers
def _err(best, f_star):
    e = best - f_star
    return 0.0 if e < TOL else float(e)


def calib_worker(job):
    suite, fid, seed = job["suite"], job["fid"], job["seed"]
    prob, dim = problem(suite, fid), SUITES[suite][1]
    np.random.seed(seed)
    r = NO_variant(prob, prob.lb, prob.ub, dim, POP, "NO", budget=BUDGET)
    np.random.seed(seed)
    r4 = NO_variant(prob, prob.lb, prob.ub, dim, POP, "NO", iters=SECTION4_ITERS)
    return dict(suite=suite, function=fid, seed=seed,
                p_trigger=r["strikes"] / max(1, r["iterations"] * (POP - 1)),
                iterations_at_budget=r["iterations"],
                section4_nfe=r4["nfe"], section4_misses=r4["misses"])


def run_worker(job):
    suite, fid, seed, v = job["suite"], job["fid"], job["seed"], job["variant"]
    prob, dim = problem(suite, fid), SUITES[suite][1]
    np.random.seed(seed)
    r = NO_variant(prob, prob.lb, prob.ub, dim, POP, v, budget=BUDGET,
                   p_trigger=job.get("p_trigger"))
    tot_gain = r["strike_gain"] + r["taxis_gain"]
    return dict(suite=suite, function=fid, variant=v, run=seed,
                final_error=_err(r["best"], prob.f_star), nfe=r["nfe"],
                iterations=r["iterations"], strikes=r["strikes"], hits=r["hits"],
                misses=r["misses"], escapes=r["escapes"], restarts=r["restarts"],
                hit_rate=(r["hits"] / r["strikes"]) if r["strikes"] else "",
                strike_share_of_gain=(r["strike_gain"] / tot_gain) if tot_gain > 0 else "",
                seconds=round(r["seconds"], 2))


# ------------------------------------------------------------------ csv helpers
def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _pool(func, jobs, n):
    if n <= 1:
        for j in jobs:
            yield func(j)
        return
    with Pool(n) as p:
        yield from p.imap_unordered(func, jobs, chunksize=1)


# ------------------------------------------------------------------ stages
def stage_check(a):
    """Equivalence with optimizers/NO.py (the Section 4 implementation)."""
    sys.path.insert(0, a.repo)
    try:
        import optimizers.NO as repo_no
    except ImportError as e:
        raise SystemExit("cannot import optimizers/NO.py from --repo %s (%s)" % (a.repo, e))
    import contextlib
    import io

    class Sphere:
        def evaluate(self, x):
            return float(np.sum((np.asarray(x) - 3.0) ** 2))

    cases = [(Sphere(), [-100.0] * 10, [100.0] * 10, 10, 15)]
    try:
        prob = problem("CEC2022-20D", 4)
        cases.append((prob, prob.lb, prob.ub, 20, 40))
    except SystemExit:
        pass
    ok = True
    for objf, lb, ub, dim, T in cases:
        for seed in (0, 1, 2):
            np.random.seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                ref = repo_no.NO(objf, list(lb), list(ub), dim, POP, T, "check")
            np.random.seed(seed)
            new = NO_variant(objf, list(lb), list(ub), dim, POP, "NO", iters=T)
            same = (ref.best == new["best"]) and np.array_equal(ref.convergence, new["curve"])
            ok &= same
            print("dim %3d seed %d: repo %.12g  variant %.12g  %s"
                  % (dim, seed, ref.best, new["best"], "OK" if same else "DIFFERENT"))
    print("EQUIVALENCE " + ("PASSED" if ok else "FAILED"))
    if not ok:
        sys.exit(1)


def _calibration(a):
    path = os.path.join(a.out, "trigger_calibration.csv")
    have = {(r["suite"], int(r["function"]), int(r["seed"])) for r in _read(path)}
    jobs = [dict(suite=s, fid=f, seed=CALIB_SEED0 + i)
            for s in a.suites for f in SUITES[s][2] for i in range(a.calib_runs)
            if (s, f, CALIB_SEED0 + i) not in have]
    print("calibrate: %d runs to do" % len(jobs), flush=True)
    for row in _pool(calib_worker, jobs, a.jobs):
        _append(path, row)
    p = {}
    for r in _read(path):
        p.setdefault((r["suite"], int(r["function"])), []).append(float(r["p_trigger"]))
    return {k: float(np.mean(v)) for k, v in p.items()}


def stage_run(a):
    p = _calibration(a)
    path = os.path.join(a.out, "ablation_runs.csv")
    have = {(r["suite"], int(r["function"]), r["variant"], int(r["run"])) for r in _read(path)}
    jobs = []
    for s in a.suites:
        for f in SUITES[s][2]:
            for v in VARIANTS:
                for r in range(a.runs):
                    if (s, f, v, r) not in have:
                        jobs.append(dict(suite=s, fid=f, seed=r, variant=v, p_trigger=p[(s, f)]))
    print("run: %d runs to do" % len(jobs), flush=True)
    for k, row in enumerate(_pool(run_worker, jobs, a.jobs), 1):
        _append(path, row)
        if k % 200 == 0:
            print("  %d / %d" % (k, len(jobs)), flush=True)


# ------------------------------------------------------------------ statistics
def holm(p):
    p = np.asarray(p, float)
    order, adj, prev = np.argsort(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - i) * p[idx]))
        adj[idx] = prev
    return adj


def signed_rank(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.all(d == 0):
        return 1.0
    try:
        return float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def a12(x, y):
    """P(run of NO < run of variant) + 0.5 P(tie): > 0.5 means NO is better."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float((x < y).mean() + 0.5 * (x == y).mean())


def friedman(M):
    """M: functions x variants (median errors). Mean ranks, chi2, Iman-Davenport, post-hoc vs column 0."""
    N, k = M.shape
    R = np.apply_along_axis(stats.rankdata, 1, M)
    mr = R.mean(0)
    chi = 12 * N / (k * (k + 1)) * np.sum(mr ** 2) - 3 * N * (k + 1)
    p = stats.chi2.sf(chi, k - 1)
    ff = (N - 1) * chi / (N * (k - 1) - chi) if N * (k - 1) - chi > 0 else np.inf
    pid = stats.f.sf(ff, k - 1, (k - 1) * (N - 1))
    se = np.sqrt(k * (k + 1) / (6 * N))
    z = (mr[1:] - mr[0]) / se
    praw = 2 * stats.norm.sf(np.abs(z))
    return mr, chi, p, ff, pid, z, praw, holm(praw)


def stage_analyse(a):
    rows = _read(os.path.join(a.out, "ablation_runs.csv"))
    if not rows:
        raise SystemExit("no ablation_runs.csv in %s" % a.out)
    E, H, S = {}, {}, {}
    for r in rows:
        key = (r["suite"], int(r["function"]), r["variant"])
        E.setdefault(key, {})[int(r["run"])] = float(r["final_error"])
        if r["hit_rate"] != "":
            H.setdefault(key, []).append(float(r["hit_rate"]))
        if r["strike_share_of_gain"] != "":
            S.setdefault(key, []).append(float(r["strike_share_of_gain"]))
    suites = [s for s in SUITES if any(k[0] == s for k in E)]
    pw, blocks = [], {}
    for s in suites:
        funcs = sorted({k[1] for k in E if k[0] == s and all((s, k[1], v) in E for v in VARIANTS)})
        M = []
        for f in funcs:
            x_map = E[(s, f, "NO")]
            raw, info = [], []
            for v in BASE:
                y_map = E[(s, f, v)]
                seeds = sorted(set(x_map) & set(y_map))
                x = np.array([x_map[q] for q in seeds])
                y = np.array([y_map[q] for q in seeds])
                raw.append(signed_rank(x, y))
                info.append((v, x, y))
            adj = holm(raw)
            for (v, x, y), p, q in zip(info, raw, adj):
                mx, my, A = float(np.median(x)), float(np.median(y)), a12(x, y)
                better = mx < my if mx != my else A > 0.5
                res = ("Win" if better else "Loss") if q < ALPHA else "Tie"
                pw.append(dict(suite=s, function=f, variant=v, n_pairs=len(x), median_NO=mx,
                               median_variant=my, mean_NO=float(x.mean()), mean_variant=float(y.mean()),
                               A12_NO_better=A, p_signed_rank=p, p_holm=q, result_for_NO=res))
            M.append([np.median(list(E[(s, f, v)].values())) for v in VARIANTS])
        blocks[s] = np.array(M)
    _write(os.path.join(a.out, "ablation_pairwise.csv"), pw)

    # W/T/L, mean A12
    wtl = []
    for v in BASE:
        row = dict(variant=v)
        for s in suites + ["Aggregate"]:
            d = [r for r in pw if r["variant"] == v and (s == "Aggregate" or r["suite"] == s)]
            row[s] = "%d/%d/%d" % tuple(sum(r["result_for_NO"] == t for r in d) for t in ("Win", "Tie", "Loss"))
        row["mean_A12_NO_better"] = round(float(np.mean([r["A12_NO_better"] for r in pw if r["variant"] == v])), 3)
        wtl.append(row)
    _write(os.path.join(a.out, "ablation_wtl.csv"), wtl)

    # Friedman per suite and pooled
    fr, ranks = [], []
    allM = np.vstack([blocks[s] for s in suites])
    for s, M in list(blocks.items()) + [("Pooled", allM)]:
        mr, chi, p, ff, pid, z, praw, padj = friedman(M)
        fr.append(dict(suite=s, n_functions=M.shape[0], chi2=chi, p_friedman=p, F_iman_davenport=ff,
                       p_iman_davenport=pid))
        for j, v in enumerate(VARIANTS):
            ranks.append(dict(suite=s, variant=v, mean_rank=mr[j],
                              z_vs_NO="" if j == 0 else z[j - 1], p_raw="" if j == 0 else praw[j - 1],
                              p_holm="" if j == 0 else padj[j - 1],
                              significant_holm="" if j == 0 else bool(padj[j - 1] < ALPHA)))
    _write(os.path.join(a.out, "ablation_friedman.csv"), fr)
    _write(os.path.join(a.out, "ablation_ranks_posthoc.csv"), ranks)

    # mechanism: hit rate and share of improvement from strikes
    mech = []
    for s in suites + ["Pooled"]:
        for v in VARIANTS:
            ks = [k for k in H if k[2] == v and (s == "Pooled" or k[0] == s)]
            hr = [np.median(H[k]) for k in ks]
            sh = [np.median(S[k]) for k in S if k[2] == v and (s == "Pooled" or k[0] == s)]
            st = [np.mean([float(r["strikes"]) for r in rows if r["variant"] == v and r["suite"] == k[0]
                           and int(r["function"]) == k[1]]) for k in ks]
            mech.append(dict(suite=s, variant=v, functions_with_strikes=len(ks),
                             median_hit_rate=float(np.median(hr)) if hr else "",
                             median_strikes_per_run=float(np.median(st)) if st else "",
                             median_strike_share_of_gain=float(np.median(sh)) if sh else ""))
    _write(os.path.join(a.out, "ablation_mechanism.csv"), mech)
    # paired test of hit rate: NO vs randomTrigger / scheduleTrigger (per-function medians)
    hit_tests = []
    for v in ("NO-randomTrigger", "NO-scheduleTrigger"):
        ks = [(k[0], k[1]) for k in H if k[2] == "NO" and (k[0], k[1], v) in H]
        x = np.array([np.median(H[(s, f, "NO")]) for s, f in ks])
        y = np.array([np.median(H[(s, f, v)]) for s, f in ks])
        hit_tests.append(dict(comparison="NO vs " + v, n_functions=len(ks), median_hit_NO=float(np.median(x)),
                              median_hit_variant=float(np.median(y)),
                              functions_NO_higher=int((x > y).sum()), p_signed_rank=signed_rank(x, y)))
    _write(os.path.join(a.out, "ablation_hit_rate_tests.csv"), hit_tests)

    # Section 4 budget audit
    cal = _read(os.path.join(a.out, "trigger_calibration.csv"))
    audit = []
    for s in suites:
        n = [float(r["section4_nfe"]) for r in cal if r["suite"] == s]
        if n:
            audit.append(dict(suite=s, runs=len(n), section4_nfe_min=min(n), section4_nfe_median=float(np.median(n)),
                              section4_nfe_max=max(n), budget=50_000))
    _write(os.path.join(a.out, "section4_budget_audit.csv"), audit)

    # numbers summary for the text
    L = ["# Ablation under the main protocol - numbers for the text\n",
         "Protocol: N = %d, exact budget %d FEs, paired seeds; %d functions in %d configurations."
         % (POP, BUDGET, allM.shape[0], len(suites)), "", "## Friedman (mean ranks; 1 = best)"]
    for s in suites + ["Pooled"]:
        f0 = [r for r in fr if r["suite"] == s][0]
        rk = sorted([r for r in ranks if r["suite"] == s], key=lambda r: r["mean_rank"])
        L.append("- %s (n=%d): chi2 = %.2f, p = %.3g; ranks: %s" % (
            s, f0["n_functions"], f0["chi2"], f0["p_friedman"],
            ", ".join("%s %.2f%s" % (r["variant"], r["mean_rank"],
                                     "*" if r["significant_holm"] is True else "") for r in rk)))
    L.append("  (* = post-hoc vs NO significant after Holm)\n\n## W/T/L of NO against each variant (paired Wilcoxon, Holm over the %d variants per function)" % len(BASE))
    for r in wtl:
        L.append("- vs %s: %s; aggregate %s; mean A12 = %.2f" % (
            r["variant"], ", ".join("%s %s" % (s, r[s]) for s in suites), r["Aggregate"], r["mean_A12_NO_better"]))
    L.append("\n## Mechanism (pooled, medians over functions)")
    for r in [m for m in mech if m["suite"] == "Pooled"]:
        L.append("- %s: hit rate %s, strikes/run %s, share of improvement from strikes %s" % (
            r["variant"], _fmt(r["median_hit_rate"]), _fmt(r["median_strikes_per_run"]),
            _fmt(r["median_strike_share_of_gain"])))
    for r in hit_tests:
        L.append("- hit rate %s: NO %.3f vs %.3f; NO higher on %d/%d functions; p = %.3g" % (
            r["comparison"], r["median_hit_NO"], r["median_hit_variant"], r["functions_NO_higher"],
            r["n_functions"], r["p_signed_rank"]))
    L.append("\n## Section 4 budget audit (NO at 2,500 iterations, N = 20)")
    for r in audit:
        L.append("- %s: %d-%d FEs (median %d) instead of %d" % (
            r["suite"], r["section4_nfe_min"], r["section4_nfe_max"], r["section4_nfe_median"], r["budget"]))
    with open(os.path.join(a.out, "ablation_numbers.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def _fmt(v):
    return "-" if v == "" else "%.3g" % v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["check", "calibrate", "run", "analyse", "all"])
    ap.add_argument("--out", default="ablation_out")
    ap.add_argument("--repo", default=os.path.dirname(HERE), help="NO-Optimizer root (for --stage check)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--calib-runs", type=int, default=CALIB_RUNS)
    ap.add_argument("--suites", nargs="+", default=list(SUITES), choices=list(SUITES))
    ap.add_argument("--smoke", action="store_true", help="2 runs, 1 calibration run, 3 functions per suite")
    ap.add_argument("--cec2017-funcs", default="1-29",
                    help='CEC2017 functions: "1-29" = opfunu F1-F29 (official F1, F3-F30), as in Section 4; "1,3-30" with --cec2017-source cec2017py')
    ap.add_argument("--cec2017-source", default="opfunu", choices=["opfunu", "cec2017py"],
                    help="where the CEC2017 functions come from (must match Section 4)")
    a = ap.parse_args()
    global CEC2017_SOURCE
    CEC2017_SOURCE = a.cec2017_source
    for s in ("CEC2017-50D", "CEC2017-100D"):
        SUITES[s] = (SUITES[s][0], SUITES[s][1], _parse_funcs(a.cec2017_funcs))
    if a.smoke:
        global BUDGET
        a.runs, a.calib_runs, BUDGET = 2, 1, 2_000
        for s in SUITES:
            SUITES[s] = (SUITES[s][0], SUITES[s][1], SUITES[s][2][:3])
    os.makedirs(a.out, exist_ok=True)
    if a.stage != "check":
        validate(a.suites)
    if a.stage == "check":
        return stage_check(a)
    if a.stage in ("calibrate",):
        _calibration(a)
    if a.stage in ("run", "all"):
        stage_run(a)
    if a.stage in ("analyse", "all"):
        stage_analyse(a)


if __name__ == "__main__":
    main()
