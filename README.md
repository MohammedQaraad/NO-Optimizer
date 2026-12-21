# NO — Nemertea Optimization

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

## CEC configurations

| Config        |  dim | Functions                | Budget per run |
|---------------|-----:|--------------------------|---------------:|
| CEC2017-50D   |   50 | F1, F3–F30 (F2 excluded) |     50,000 FEs |
| CEC2017-100D  |  100 | F1, F3–F30 (F2 excluded) |     50,000 FEs |
| CEC2020-20D   |   20 | F1–F10                   |     50,000 FEs |
| CEC2021-20D   |   20 | F1–F10                   |     50,000 FEs |
| CEC2022-20D   |   20 | F1–F12                   |     50,000 FEs |

All configurations: 30 independent runs, seeds set by run index.

## Citation

If you use this code, please cite:

> Nemertea Optimization: a single-parameter bio-inspired metaheuristic
> for global optimization and discrete structural design

## License

MIT — see LICENSE.
