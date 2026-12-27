# Ablation of NO under the main protocol (Section 4)

Answers one question: **does the state-dependent strike trigger of NO matter?**
Every variant gets an exact budget of 50,000 evaluations, N = 20, 30 runs with
seeds 0-29 (paired: identical initial populations), on all 90 functions of
Section 4.

| variant | what changes |
|---|---|
| NO | as used for Section 4 (`optimizers/NO.py`, no restart) |
| NO-noStrike | trigger never fires: taxis only |
| NO-randomTrigger | strike with fixed probability p, p = strike frequency of NO on that function |
| NO-scheduleTrigger | strike probability 2p x (FEs used / budget): same mean, clock-driven (tests contribution C1) |
| NO-noEscape | a missed strike is not followed by the escape jump |
| NO+restart | NO plus the diversity restart of Section 3.6 / Algorithm 1 |

## Files
* `no_variants.py` - NO and the variants; `NO` reproduces `optimizers/NO.py` draw for draw.
* `run_ablation_main_protocol.py` - stages `check`, `calibrate`, `run`, `analyse`, `all`.
* `fig_ablation.py` - the figure.

## Run (from the repository root)
    python ablation/run_ablation_main_protocol.py --stage check
    python ablation/run_ablation_main_protocol.py --stage all --smoke --out /tmp/abl_smoke
    python ablation/run_ablation_main_protocol.py --stage all --jobs 32 --out ablation_out
    python ablation/fig_ablation.py --data ablation_out --out figures

`check` must print `EQUIVALENCE PASSED` before the full run. The full run is
16,200 runs plus 450 calibration runs (about 2,200 CPU-hours in our run: roughly 35 h on 64
cores). It can be stopped and restarted; finished runs are skipped. `--suites`
limits it to some configurations.

## CEC2017 functions: use the same set and source as Section 4
opfunu 1.0.1 numbers CEC2017 as F1-F29 with the official F2 removed: opfunu Fk is the
official F1 for k = 1 and F(k+1) for k >= 2, with optimum value 100*k. Section 4 used opfunu, so run
* `--cec2017-funcs 1-29` (the default).
Function ids in the output files are opfunu ids; add 1 to every CEC2017 id >= 2 to get the official number.
(`--cec2017-funcs 1,3-30 --cec2017-source cec2017py` runs the official numbering with the cec2017-py package.)
The script builds every problem before starting and stops with a list if any is missing.

## Outputs (`--out`)
* `ablation_runs.csv` - one row per run (final error, FEs, strikes, hits, escapes, restarts, hit rate)
* `ablation_pairwise.csv` - per function and variant: medians, means, A12, p, Holm p, W/T/L
* `ablation_wtl.csv`, `ablation_friedman.csv`, `ablation_ranks_posthoc.csv`
* `ablation_mechanism.csv`, `ablation_hit_rate_tests.csv` - how often strikes hit, how much of the improvement they bring
* `trigger_calibration.csv`, `section4_budget_audit.csv` - p per function; FEs really used by the Section 4 protocol
* `ablation_numbers.md` - all numbers for the text
