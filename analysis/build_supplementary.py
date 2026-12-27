#!/usr/bin/env python3
"""
Build the Supplementary Material of Section 4 as four Word files from the
output of section4_analysis.py.

    Supplementary_Tables_S1-S2_per_function_results.docx
        S1  median (IQR) and per-function rank, all suites
        S2  mean (standard deviation), all suites
    Supplementary_Tables_S3-S7_statistical_comparisons.docx
        S3-S7  one table per suite: Holm-corrected Mann-Whitney p-values of NO
               against each baseline, W/T/L, and the per-suite post-hoc
               rank comparison against NO
    Supplementary_Figures_S1-S6_convergence_figures.docx
        S1  representative functions of CEC2020, CEC2021, CEC2022
        S2-S6  all functions of CEC2017-50D, CEC2017-100D, CEC2020, CEC2021, CEC2022
    Supplementary_Tables_S8-S10_reproducibility_sensitivity_cost.docx
        S8  experimental setup and environment
        S9  mean ranks under three ranking rules (per suite and aggregate)
        S10 mean run time per algorithm

Usage
    python analysis/section4_analysis.py --root <results> --out section4_out
    python analysis/build_supplementary.py --in section4_out --out supplementary

Requires: pandas, numpy, python-docx.
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SUITES = ["CEC2017-50D", "CEC2017-100D", "CEC2020-20D", "CEC2021-20D", "CEC2022-20D"]
ALGOS = ["NO", "L-SHADE", "SHADE", "JADE", "SADE", "HHO", "INFO", "MPA", "SRA", "RIME", "RUN"]
BASE = ALGOS[1:]
RUNS, BUDGET = 30, 50_000

# Edit to match the machine and software actually used.
ENVIRONMENT = [
    ("Hardware", "High-performance server, AMD EPYC 7713 processor, 1 TiB RAM"),
    ("Operating system", "Rocky Linux 9.9"),
    ("Software", "Python 3.8.19; numpy, opfunu, scipy, pandas, matplotlib"),
    ("Code", "https://doi.org/10.5281/zenodo.25500003 (MIT licence)"),
    ("Raw results", "https://doi.org/10.5281/zenodo.25500230 (CC BY 4.0)"),
]


# ----------------------------------------------------------------------------- helpers
def suite_label(s):
    a, b = s.split("-")
    return f"{a}, {b}"


def new_doc(landscape=True):
    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    s = d.sections[0]
    if landscape:
        s.orientation = WD_ORIENT.LANDSCAPE
        s.page_width, s.page_height = Inches(11), Inches(8.5)
    else:
        s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = Inches(0.5 if landscape else 0.8)
    s.top_margin = s.bottom_margin = Inches(0.6)
    p = s.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        r._r.append(e)
    r.font.size = Pt(9)
    return d


def shade(c, col):
    p = c._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), col)
    p.append(s)


def border(c, **kw):
    p = c._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for k, v in kw.items():
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(v))
        e.set(qn("w:color"), "000000")
        b.append(e)
    p.append(b)


def table(d, widths, header, hsize=7.5):
    t = d.add_table(rows=1, cols=len(widths))
    pr = t._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for k, v in (("top", 10), ("bottom", 10), ("left", 30), ("right", 30)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    pr.append(m)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    pr.append(lay)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, c in enumerate(t.columns):
        c.width = Inches(widths[i])
    h = t.rows[0]
    x = h._tr.get_or_add_trPr()
    e = OxmlElement("w:tblHeader")
    e.set(qn("w:val"), "true")
    x.append(e)
    for i, s in enumerate(header):
        c = h.cells[i]
        c.width = Inches(widths[i])
        shade(c, "D9D9D9")
        border(c, top=12, bottom=6)
        cell(c, s, hsize, True)
    t._w = widths
    return t


def row(t):
    r = t.add_row()
    x = r._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    e.set(qn("w:val"), "true")
    x.append(e)
    for i, c in enumerate(r.cells):
        c.width = Inches(t._w[i])
    return r


def cell(c, text, size=7, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, sup=None, color=None):
    p = c.paragraphs[0]
    p.alignment = align
    f = p.paragraph_format
    f.space_before = f.space_after = Pt(0)
    f.line_spacing = 1.0
    if text:
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.bold = bold
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    if sup:
        r = p.add_run(sup)
        r.font.size = Pt(size)
        r.font.superscript = True
        r.bold = True
    return p


def group_row(t, text):
    r = row(t)
    m = r.cells[0].merge(r.cells[-1])
    shade(m, "F2F2F2")
    border(m, top=6, bottom=6)
    cell(m, text, 7.5, True, WD_ALIGN_PARAGRAPH.LEFT)


def close(t):
    for r in t.rows[:-1]:
        for c in r.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    for c in t.rows[-1].cells:
        border(c, bottom=12)


def heading(d, text, size=14):
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)


def body(d, text, size=10.5):
    p = d.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    for r in p.runs:
        r.font.size = Pt(size)


def caption(d, label, text):
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(label + " ")
    r.bold = True
    r.font.size = Pt(10)
    r = p.add_run(text)
    r.font.size = Pt(10)


def sci(x):
    v = float(x)
    return "0" if v == 0 else re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{v:.2e}")


def pair(s):
    m = re.match(r"^(\S+) \((\S+)\)$", s)
    return f"{sci(m.group(1))} ({sci(m.group(2))})"


def pval(p):
    if p >= 0.9995:
        return "1.000"
    if p < 1e-3:
        return re.sub(r"e-0*(\d)", r"e−\1", f"{p:.1e}")
    return f"{p:.3f}"


def read(tdir, name):
    f = Path(tdir) / name
    if not f.exists():
        raise SystemExit(f"missing {f}; run section4_analysis.py first")
    return pd.read_csv(f)


# ----------------------------------------------------------------------------- S1-S2
def build_s1_s2(tdir, out):
    d = new_doc()
    heading(d, "Supplementary Tables S1–S2. Per-function results")
    body(d, f"Statistics of the final error f(x) − f(x*) over {RUNS} independent runs of each algorithm "
            f"({BUDGET:,} function evaluations per run) for every function of the five suites. Errors below "
            "10⁻⁸ are set to zero. Table S1 gives the median with the interquartile range (IQR) and, in square "
            "brackets, the rank of each algorithm on the function (1 = lowest median; ties receive average ranks); "
            "the last row of each suite is the mean rank over its functions (Table 4.3). Table S2 gives the mean "
            "with the standard deviation. Bold marks the best entry of each function; functions on which all "
            "algorithms obtain the same value are not marked. The NO column is shaded. CEC2017 F2 is excluded.")
    W = [0.42] + [0.87] * 11
    for kind in ("median", "mean"):
        if kind == "median":
            caption(d, "Table S1.", "Median (IQR) of the final error and, in square brackets, the rank of each "
                    "algorithm on the function. Bold: best rank. Last row of each suite: mean rank.")
        else:
            d.add_page_break()
            caption(d, "Table S2.", "Mean (standard deviation) of the final error. Bold: lowest mean.")
        t = table(d, W, ["Func."] + ALGOS)
        for s in SUITES:
            med = read(tdir, f"table_A_median_IQR_{s}.csv")
            mean = read(tdir, f"table_A_mean_std_{s}.csv")
            rk = read(tdir, f"table_A_function_ranks_{s}.csv")
            group_row(t, f"{suite_label(s)} ({len(med)} functions)")
            for i in range(len(med)):
                r = row(t)
                cell(r.cells[0], med.Function[i], 6.5, True)
                ranks = rk.loc[i, ALGOS].astype(float).values
                if kind == "median":
                    vals = med.loc[i, ALGOS].values
                    best = [ranks.min() < ranks.max() and x == ranks.min() for x in ranks]
                else:
                    vals = mean.loc[i, ALGOS].values
                    m = np.array([float(v.split()[0]) for v in vals])
                    best = [m.min() < m.max() and x == m.min() for x in m]
                for j in range(11):
                    c = r.cells[j + 1]
                    if j == 0:
                        shade(c, "EDEDED")
                    p = cell(c, pair(vals[j]), 6.0, best[j])
                    if kind == "median":
                        x = ranks[j]
                        q = p.add_run(f" [{int(x) if x == int(x) else f'{x:g}'}]")
                        q.font.size = Pt(5.4)
                        q.font.color.rgb = RGBColor.from_string("555555")
            if kind == "median":
                r = row(t)
                cell(r.cells[0], "Mean rank", 5.5, True)
                border(r.cells[0], top=6)
                mr = rk[ALGOS].astype(float).mean().values
                for j in range(11):
                    c = r.cells[j + 1]
                    border(c, top=6)
                    if j == 0:
                        shade(c, "EDEDED")
                    cell(c, f"{mr[j]:.3f}", 6.8, mr[j] == mr.min())
        close(t)
    d.save(Path(out) / "Supplementary_Tables_S1-S2_per_function_results.docx")


# ----------------------------------------------------------------------------- S3-S7
def build_s3_s7(tdir, out):
    L = read(tdir, "table_B_all_pairwise_long.csv")
    PH = read(tdir, "table_posthoc_vs_NO_holm.csv")
    d = new_doc()
    heading(d, "Supplementary Tables S3–S7. Statistical comparisons against NO")
    body(d, f"One table per suite (S3: CEC2017-50D, S4: CEC2017-100D, S5: CEC2020-20D, S6: CEC2021-20D, "
            f"S7: CEC2022-20D). The upper part gives, for every function, the Holm-corrected p-value of the "
            f"two-sided Mann–Whitney U test between the {RUNS} final errors of NO and those of each baseline "
            "(correction over the ten baselines of the function). A comparison is significant when the corrected "
            "p-value is below 0.05; its direction is given by the Vargha–Delaney effect size A12 (probability that "
            "a run of NO ends with a lower error than a run of the baseline). Green with + : NO significantly "
            "better; red with − : NO significantly worse; unshaded: tie. The row W/T/L counts the wins, ties and "
            "losses of NO (Table 4.4). The lower part gives the per-suite post-hoc comparison of the mean "
            "Friedman ranks against NO: z = (R_baseline − R_NO)/√(k(k+1)/(6n)) with k = 11 algorithms and n "
            "functions, two-sided p-values, Holm correction over the ten baselines; bold marks significance at "
            "α = 0.05. The pooled post-hoc comparison is given in Table 4.5.")
    W = [0.95] + [0.86] * 10
    for k, s in enumerate(SUITES):
        if k:
            d.add_page_break()
        S = L[L.suite == s]
        caption(d, f"Table S{3 + k}.", f"{suite_label(s)}: pairwise Mann–Whitney tests (Holm-corrected p-values) "
                f"and per-suite post-hoc rank comparison against NO.")
        t = table(d, W, ["Func."] + BASE)
        group_row(t, f"Pairwise tests per function ({S.fid.nunique()} functions)")
        for fid in sorted(S.fid.unique()):
            r = row(t)
            cell(r.cells[0], f"F{fid}", 7, True)
            for j, b in enumerate(BASE):
                q = S[(S.fid == fid) & (S.baseline == b)].iloc[0]
                c = r.cells[j + 1]
                if q.result == "Win":
                    shade(c, "D5EBD5")
                    cell(c, pval(q.p_holm), 7, sup="+")
                elif q.result == "Loss":
                    shade(c, "F4D0D0")
                    cell(c, pval(q.p_holm), 7, sup="−")
                else:
                    cell(c, pval(q.p_holm), 7)
        r = row(t)
        cell(r.cells[0], "W/T/L", 6.5, True)
        border(r.cells[0], top=6)
        for j, b in enumerate(BASE):
            vc = S[S.baseline == b].result.value_counts()
            border(r.cells[j + 1], top=6)
            cell(r.cells[j + 1], f"{vc.get('Win', 0)}/{vc.get('Tie', 0)}/{vc.get('Loss', 0)}", 7, True)
        P = PH[PH.Suite == s].set_index("baseline").loc[BASE]
        group_row(t, f"Post-hoc rank comparison against NO (mean rank of NO = {P.rank_NO.iloc[0]:.3f})")
        for lab, col, fmt in (("Mean rank", "mean_rank", lambda v: f"{v:.3f}"),
                              ("Rank diff.", "rank_diff_base_minus_NO", lambda v: f"{v:+.3f}".replace("-", "−")),
                              ("z", "z", lambda v: f"{v:.2f}".replace("-", "−")),
                              ("p (raw)", "p_raw", pval),
                              ("p (Holm)", "p_holm", pval)):
            r = row(t)
            cell(r.cells[0], lab, 6.5, True)
            for j, b in enumerate(BASE):
                sig = bool(P.loc[b, "significant_holm"])
                cell(r.cells[j + 1], fmt(P.loc[b, col]), 7, sig and col == "p_holm")
        close(t)
    d.save(Path(out) / "Supplementary_Tables_S3-S7_statistical_comparisons.docx")


# ----------------------------------------------------------------------------- Figures S1-S6
FIGS = [
    ("other_suites", "Median convergence curves on representative functions of the three 20D suites. Row 1: "
     "CEC2020-20D, row 2: CEC2021-20D, row 3: CEC2022-20D. Columns: a unimodal function (F1), a basic "
     "multimodal function (F4 for CEC2020 and CEC2021, F5 for CEC2022), a hybrid function (F7) and a "
     "composition function (F10). Panels (a) to (l) are numbered row by row."),
    ("all_CEC2017-50D", "Median convergence curves of all 29 CEC2017 functions at 50D (F1, F3 to F30), one "
     "panel per function."),
    ("all_CEC2017-100D", "Median convergence curves of all 29 CEC2017 functions at 100D (F1, F3 to F30), one "
     "panel per function."),
    ("all_CEC2020-20D", "Median convergence curves of all 10 CEC2020 functions at 20D (F1 to F10), one panel "
     "per function."),
    ("all_CEC2021-20D", "Median convergence curves of all 10 CEC2021 functions at 20D (F1 to F10), one panel "
     "per function."),
    ("all_CEC2022-20D", "Median convergence curves of all 12 CEC2022 functions at 20D (F1 to F12), one panel "
     "per function."),
]


def build_figs(fdir, out):
    d = new_doc(landscape=False)
    heading(d, "Supplementary Figures S1–S6. Convergence figures")
    body(d, "Figure S1 shows representative functions of the three 20D suites, and Figures S2 to S6 show every "
            "function of CEC2017 at 50D and 100D, CEC2020, CEC2021 and CEC2022, one panel per function. Figure "
            "4.1 shows representative CEC2017 functions in the same format.")
    body(d, f"In all figures the curves show the median over {RUNS} independent runs of the best error "
            "f(x) − f(x*) found so far, on a logarithmic vertical axis, with errors floored at 10⁻⁸. The "
            f"horizontal axis is the number of function evaluations (up to {BUDGET:,}). Colors and line styles "
            "identify the algorithms as in the legend of each figure; NO is the thick orange line. CEC2017 panels "
            "use the original function numbers (F2 is excluded). Where several algorithms reach the floor, their "
            "lines overlap and NO is drawn on top. The spread between runs is given by the IQR in Table S1.")
    for k, (name, cap) in enumerate(FIGS):
        f = Path(fdir) / f"fig_A_convergence_{name}.png"
        if not f.exists():
            raise SystemExit(f"missing {f}; run section4_analysis.py first")
        d.add_page_break()
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(f), width=Inches(6.9))
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(f"Figure S{k + 1}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r = p.add_run(cap + f" Median over {RUNS} runs of the best error found so far against the number of "
                      "function evaluations; NO is the thick orange line.")
        r.font.size = Pt(9.5)
    d.save(Path(out) / "Supplementary_Figures_S1-S6_convergence_figures.docx")


# ----------------------------------------------------------------------------- S8-S10
def build_s8_s10(tdir, out):
    S = pd.read_csv(Path(tdir) / "table_rank_sensitivity_to_ranking_rule.csv", header=[0, 1], index_col=0)
    C = read(tdir, "table_cost_mean_time_per_run.csv").set_index("suite").loc[SUITES, ALGOS]
    nfun = {s: len(read(tdir, f"table_A_median_IQR_{s}.csv")) for s in SUITES}
    hours = sum(C.loc[s].sum() * nfun[s] * RUNS for s in SUITES) / 3600
    rules = ["median", "mean", "per-run (Friedman over runs)"]
    d = new_doc()
    heading(d, "Supplementary Tables S8–S10. Reproducibility, sensitivity to the ranking rule and run time")

    caption(d, "Table S8.", "Experimental setup and software environment.")
    t = table(d, [2.3, 7.3], ["Item", "Value"], 9)
    items = [
        ("Benchmark suites", "IEEE CEC2017 (50D and 100D; F1, F3–F30, F2 excluded), CEC2020 (20D; 10 functions), "
                             "CEC2021 (20D; 10 functions), CEC2022 (20D; 12 functions); "
                             f"{sum(nfun.values())} function instances"),
        ("Algorithms", "NO and ten baselines: " + ", ".join(BASE)),
        ("Budget", f"{BUDGET:,} objective-function evaluations per run for all algorithms, suites and dimensions"),
        ("Independent runs", f"{RUNS} per (algorithm, function, suite); "
                             f"{len(ALGOS)} × {sum(nfun.values())} × {RUNS} = "
                             f"{len(ALGOS) * sum(nfun.values()) * RUNS:,} runs"),
        ("Population sizes", "20 for all eleven algorithms"),
        ("Random seeds", "The released code seeds run k (k = 0, …, 29) with k (numpy.random and Python's random module); the reported runs were produced before this seeding was added"),
        ("Performance measure", "Final error f(x) − f(x*); values below 10⁻⁸ are set to zero. Convergence curves "
                                "record the best error found so far against the number of evaluations"),
        ("Statistical analysis", "Median and IQR, mean and standard deviation; two-sided Mann–Whitney U test per "
                                 "function with Holm correction over the ten baselines, A12 effect size; per-suite "
                                 "and pooled mean ranks, Friedman test with Iman–Davenport correction, post-hoc "
                                 "z-test against NO with Holm correction, Nemenyi critical difference; α = 0.05"),
    ] + ENVIRONMENT + [
        ("Total computing time", f"Approximately {hours:,.0f} hours of cumulative run time (sum of the mean run "
                                 "times of Table S10 over all algorithms, functions and runs)"),
    ]
    for a, b in items:
        r = row(t)
        cell(r.cells[0], a, 9, True, WD_ALIGN_PARAGRAPH.LEFT)
        cell(r.cells[1], b, 9, False, WD_ALIGN_PARAGRAPH.LEFT)
    close(t)

    d.add_page_break()
    caption(d, "Table S9.", "Mean rank of each algorithm (1 = best) when the algorithms are ranked on every function "
            "by the median final error (med.), by the mean final error (mean), or run by run (runs, Friedman over "
            "runs). The last three columns average the five suites with equal weight; the number in parentheses "
            "is the resulting position. The median columns are the values of Table 4.3. Bold: best of the column.")
    W = [0.8] + [0.52] * 15 + [0.75] * 3
    hdr = ["Algorithm"]
    for s in SUITES:
        hdr += [f"{s} med.", "mean", "runs"]
    t = table(d, W, hdr + ["Aggr. med.", "Aggr. mean", "Aggr. runs"], 7)
    agg = pd.DataFrame({r: S.xs(r, axis=1, level=1)[SUITES].mean(axis=1) for r in rules})
    pos = agg.rank().astype(int)
    for a in ALGOS:
        r = row(t)
        cell(r.cells[0], a, 8, a == "NO", WD_ALIGN_PARAGRAPH.LEFT)
        for si, s in enumerate(SUITES):
            for k, rl in enumerate(rules):
                col = S[(s, rl)]
                cell(r.cells[1 + 3 * si + k], f"{col[a]:.2f}", 7.2, col[a] == col.min())
        for k, rl in enumerate(rules):
            cell(r.cells[16 + k], f"{agg.loc[a, rl]:.2f} ({pos.loc[a, rl]})", 7.2, agg.loc[a, rl] == agg[rl].min())
        if a == "NO":
            for c in r.cells:
                shade(c, "EDEDED")
    close(t)

    caption(d, "Table S10.", f"Mean wall-clock time per run, in seconds, for a budget of {BUDGET:,} function "
            "evaluations, and ratio to the time of NO averaged over the five suites (Table 4.8). Bold: lowest "
            "time of the suite.")
    W = [0.9] + [1.05] * 5 + [1.2]
    t = table(d, W, ["Algorithm"] + [suite_label(s) for s in SUITES] + ["Mean ratio to NO"], 8.5)
    ratio = C.div(C["NO"], axis=0).mean()
    for a in ALGOS:
        r = row(t)
        cell(r.cells[0], a, 8.5, a == "NO", WD_ALIGN_PARAGRAPH.LEFT)
        for si, s in enumerate(SUITES):
            cell(r.cells[1 + si], f"{C.loc[s, a]:.1f}", 8.5, C.loc[s, a] == C.loc[s].min())
        cell(r.cells[6], f"{ratio[a]:.2f}", 8.5, a == "NO")
        if a == "NO":
            for c in r.cells:
                shade(c, "EDEDED")
    close(t)
    d.save(Path(out) / "Supplementary_Tables_S8-S10_reproducibility_sensitivity_cost.docx")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="section4_out",
                    help="output folder of section4_analysis.py (contains tables/ and figures/)")
    ap.add_argument("--out", default="supplementary")
    a = ap.parse_args()
    tdir, fdir = Path(a.inp) / "tables", Path(a.inp) / "figures"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    build_s1_s2(tdir, out)
    build_s3_s7(tdir, out)
    build_figs(fdir, out)
    build_s8_s10(tdir, out)
    print(f"Done -> {out.resolve()}")


if __name__ == "__main__":
    main()
