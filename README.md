# NO — Nemertea Optimization

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25500003.svg)](https://doi.org/10.5281/zenodo.25500003)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25500230.svg)](https://doi.org/10.5281/zenodo.25500230)

![Graphical abstract of Nemertea Optimization: each worm searches by taxis (chemotaxis, mechanotaxis with the one-fifth rule) until its own stagnation counter reaches S_c, then switches to a strike with an escape jump on a miss](docs/graphical_abstract.png)

Reference Python implementation of the Nemertea Optimization (NO)
algorithm and the CEC benchmark framework used for the experiments in
the paper.

## Contents

- `optimizer.py` — main driver; the CEC suite is selected at runtime via
  `params['CECType']` (one of `cec2017`, `cec2019`, `cec2020`,
  `cec2021`, `cec2022`)
- `optimizers/` — NO and ten baselines: L-SHADE, SHADE, JADE, SADE,
  HHO, INFO, MPA, SRA, RIME, RUN
- `benchmarks.py` — CEC benchmark loader built on `opfunu`
- `plot_convergence.py`, `plot_boxplot.py` — figure helpers
- `RUN_ALL.ipynb` — Jupyter notebook that drives all five CEC
  configurations
- `analysis/section4_analysis.py` — computes every table (CSV) and
  figure of Section 4 of the paper from the raw results
- `analysis/build_supplementary.py` — builds the Supplementary Tables
  S1–S10 and Figures S1–S6 (Word files) from the output of the analysis
  script

## Installation

    git clone https://github.com/MohammedQaraad/NO-Optimizer.git
    cd NO-Optimizer
    python -m venv .venv
    .venv\Scripts\activate        # Windows PowerShell
    pip install -r requirements.txt

## Running

Open RUN_ALL.ipynb and execute the cells, or run a single configuration
from a Python shell:

    from optimizer import run

    params = {
        'PopulationSize': 20,
        'Iterations': 2500,
        'CECType': 'cec2020',
    }
    objectivefunc = [f"f{i}" for i in range(1, 11)]
    optimizer = ["L_SHADE_", "JADE_", "SHADE_", "SADE_",
                 "HHO_", "INFO_", "MPA", "SRA", "RIME_", "RUN_", "NO"]
    export_flags = {'Export_avg': True, 'Export_details': True,
                    'Export_convergence': True, 'Export_boxplot': True}

    run(optimizer, objectivefunc, 30, params, export_flags, dim=20)

Output goes to a timestamped directory per configuration:

    YYYY-MM-DD-HH-MM-SS/
        experiment.csv           # mean convergence per (algorithm, function)
        experiment_details.csv   # per-run convergence

## Reproducing the paper

The raw per-run results of the paper (30 runs × 11 algorithms × 90
functions, about 245 MB zipped) are archived on Zenodo:
https://doi.org/10.5281/zenodo.25500230

1. Download the five zip files (`CEC2017-50D.zip`, `CEC2017-100D.zip`,
   `CEC2020-20D.zip`, `CEC2021-20D.zip`, `CEC2022-20D.zip`) and unzip
   each one into `results/`, so that every configuration has its own
   folder containing `experiment.csv` and `experiment_details.csv`:

       results/CEC2017-50D/experiment_details.csv
       results/CEC2017-100D/experiment_details.csv
       ...

2. Compute all tables and figures of Section 4:

       python analysis/section4_analysis.py --root results --out section4_out

   This writes `section4_out/tables/*.csv`, `section4_out/figures/*.png|pdf`,
   a summary of the key numbers (`section4_numbers.md`) and data checks
   (`data_checks.txt`). Options: `--rank-stat mean`, `--test wilcoxon`,
   `--curve-stat mean`, `--tol 0`.

3. Build the supplementary Word files:

       python analysis/build_supplementary.py --in section4_out --out supplementary

To regenerate the raw results instead of downloading them, run the five
configurations in `RUN_ALL.ipynb`. Run `k` (k = 0, …, 29) is seeded with
`k` for both `numpy.random` and Python's `random` module.

## CEC configurations

| Config        |  dim | Functions                | Budget per run |
|---------------|-----:|--------------------------|---------------:|
| CEC2017-50D   |   50 | F1, F3–F30 (F2 excluded) |     50,000 FEs |
| CEC2017-100D  |  100 | F1, F3–F30 (F2 excluded) |     50,000 FEs |
| CEC2020-20D   |   20 | F1–F10                   |     50,000 FEs |
| CEC2021-20D   |   20 | F1–F10                   |     50,000 FEs |
| CEC2022-20D   |   20 | F1–F12                   |     50,000 FEs |

All configurations: 30 independent runs; run `k` is seeded with `k`.

## Citation

If you use this code, please cite:

> Nemertea Optimization: a single-parameter bio-inspired metaheuristic
> for global optimization and discrete structural design

Code: Qaraad, M. (2026). NO-Optimizer. Zenodo.
https://doi.org/10.5281/zenodo.25500003

Data: Qaraad, M. (2026). Nemertea Optimization (NO) and ten baselines on
CEC2017, CEC2020, CEC2021 and CEC2022 [Dataset]. Zenodo.
https://doi.org/10.5281/zenodo.25500230

## License

MIT — see LICENSE.
