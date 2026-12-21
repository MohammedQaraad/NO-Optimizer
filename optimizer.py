# -*- coding: utf-8 -*-
"""
Created on Tue May 17 15:50:25 2016

@author: hossam

Refactored: the CEC suite is selected at runtime via `params['CECType']`
(or via the `cec_type` keyword argument of `run`). No more uncomment /
re-comment of the if/elif ladder to switch between CEC2017, 2019, 2020,
2021, 2022.
"""
from pathlib import Path
import numpy as np
import random
import opfunu
import csv
import time
import warnings
import os
import numpy
import optimizers.MPA as mpa
import optimizers.RIME_ as rime_
import optimizers.HHO_ as hho_
import optimizers.INFO_ as info_
import optimizers.RUN_ as run_
import optimizers.JADE_ as jade_
import optimizers.SHADE_ as shade_
import optimizers.L_SHADE_ as l_shade_
import optimizers.SADE_ as sade_
import optimizers.SRA as sra
import optimizers.NO as no

import benchmarks
import plot_convergence as conv_plot
import plot_boxplot as box_plot

warnings.simplefilter(action="ignore")


# ---------------------------------------------------------------------------
# CEC suite → opfunu problem object
# ---------------------------------------------------------------------------

_SUPPORTED_YEARS = ("2017", "2019", "2020", "2021", "2022")

# CEC2019 fixes the dimension of some functions; the caller-supplied `dim`
# is overridden for those entries.
_CEC2019_DIM = {"f1": 9, "f2": 16, "f3": 18}


def _make_problem(function_name, dim, cec_type):
    """Return an opfunu problem instance for (function_name, dim, cec_type).

    Parameters
    ----------
    function_name : str
        Function identifier as used by the CEC loader, e.g. "f1", "f10".
    dim : int
        Problem dimension. Ignored for the CEC2019 functions that have a
        fixed dimensionality (f1, f2, f3).
    cec_type : str
        Suite identifier. Accepted forms: "CEC2017", "cec2017", "cec-2017",
        "CEC_2017", etc. — the normalisation below strips case, "-" and "_".
    """
    if cec_type is None:
        raise ValueError(
            "cec_type is None; pass params['CECType'] or cec_type='cec2017'."
        )
    norm = cec_type.lower().replace("-", "").replace("_", "")
    year = norm[-4:]
    if year not in _SUPPORTED_YEARS:
        raise ValueError(
            f"Unsupported CEC suite: {cec_type!r}. "
            f"Supported: {', '.join('CEC' + y for y in _SUPPORTED_YEARS)}."
        )

    if year == "2019":
        dim = _CEC2019_DIM.get(function_name, 10)

    num = function_name.lstrip("fF")  # "1", "10", "29"
    cls_name = f"F{num}{year}"        # "F12017", "F102017", "F292017"
    cls = getattr(opfunu.cec_based, cls_name, None)
    if cls is None:
        raise ValueError(
            f"Function {function_name!r} is not defined in CEC{year}."
        )
    return cls(ndim=dim)


# ---------------------------------------------------------------------------
# Optimizer dispatch table
# ---------------------------------------------------------------------------
# Every optimizer name appearing in the user's `optimizer` list must have an
# entry here. If you add a new optimizer to the list, add both an import at
# the top of this file and an entry below.
_DISPATCH = {
    "MPA":      mpa.MPA,
    "RIME_":    rime_.RIME_,
    "HHO_":     hho_.HHO_,
    "INFO_":    info_.INFO_,
    "RUN_":     run_.RUN_,
    "JADE_":    jade_.JADE_,
    "SHADE_":   shade_.SHADE_,
    "L_SHADE_": l_shade_.L_SHADE_,
    "SADE_":    sade_.SADE_,
    "SRA":      sra.SRA,
    "NO":       no.NO,
}


def selector(algo, func_details, popSize, Iter, dimension, cec_type):
    function_name = str(func_details[0])
    lb = func_details[1]
    ub = func_details[2]

    problem = _make_problem(function_name, dimension, cec_type)

    if algo not in _DISPATCH:
        raise KeyError(
            f"Optimizer {algo!r} is not registered. "
            f"Registered: {sorted(_DISPATCH)}. "
            f"Add `import optimizers.{algo} as ...` and an entry to "
            f"_DISPATCH in optimizer.py."
        )
    return _DISPATCH[algo](problem, lb, ub, dimension, popSize, Iter, function_name)


def run(optimizer, objectivefunc, NumOfRuns, params, export_flags, dim,
        cec_type=None):
    """
    Main interface of the framework for running the experiments.

    Parameters
    ----------
    optimizer : list of str
        Names of the optimizers to run (must be keys of _DISPATCH).
    objectivefunc : list of str
        Function identifiers, e.g. ["f1", ..., "f10"].
    NumOfRuns : int
        Number of independent runs.
    params : dict
        General parameters. Must contain:
            "PopulationSize" : int
            "Iterations"     : int
        Optional (recommended):
            "CECType"        : str, e.g. "cec2017", "cec2020", "cec2021",
                               "cec2022". Used if `cec_type` kwarg is None.
    export_flags : dict
        Boolean flags: "Export_avg", "Export_details",
        "Export_convergence", "Export_boxplot".
    dim : int
        Problem dimension.
    cec_type : str, optional
        Suite identifier. If None, falls back to params['CECType'].
        If both are None, defaults to "cec2021".

    Returns
    -------
    None
    """
    # Resolve the CEC suite: kwarg > params > default.
    if cec_type is None:
        cec_type = params.get("CECType", "cec2021")
    print(f"Running CEC suite: {cec_type}  (dim={dim})")

    PopulationSize = params["PopulationSize"]
    Iterations = params["Iterations"]

    Export = export_flags["Export_avg"]
    Export_details = export_flags["Export_details"]
    Export_convergence = export_flags["Export_convergence"]
    Export_boxplot = export_flags["Export_boxplot"]

    Flag = False
    Flag_details = False

    CnvgHeader = [f"Iter{l + 1}" for l in range(Iterations)]

    results_directory = time.strftime("%Y-%m-%d-%H-%M-%S") + "/"
    Path(results_directory).mkdir(parents=True, exist_ok=True)

    for i in range(len(optimizer)):
        for j in range(len(objectivefunc)):
            convergence = [0] * NumOfRuns
            executionTime = [0] * NumOfRuns
            for k in range(NumOfRuns):
                func_details = benchmarks.getFunctionDetails(objectivefunc[j])
                np.random.seed(k)  # run index k -> seed k (reproducible runs)
                random.seed(k)     # also seeds Python's random module (used by MPA, SRA)
                x = selector(optimizer[i], func_details,
                             PopulationSize, Iterations, dim, cec_type)
                convergence[k] = x.convergence
                optimizerName = x.optimizer
                objfname = x.objfname

                if Export_details:
                    ExportToFile = results_directory + "experiment_details.csv"
                    with open(ExportToFile, "a", newline="\n") as out:
                        writer = csv.writer(out, delimiter=",")
                        if not Flag_details:
                            header = numpy.concatenate(
                                [["Optimizer", "objfname", "ExecutionTime"],
                                 CnvgHeader]
                            )
                            writer.writerow(header)
                            Flag_details = True
                        executionTime[k] = x.executionTime
                        a = numpy.concatenate(
                            [[x.optimizer, x.objfname, x.executionTime],
                             x.convergence]
                        )
                        writer.writerow(a)

            if Export:
                ExportToFile = results_directory + "experiment.csv"
                with open(ExportToFile, "a", newline="\n") as out:
                    writer = csv.writer(out, delimiter=",")
                    if not Flag:
                        header = numpy.concatenate(
                            [["Optimizer", "objfname", "ExecutionTime"],
                             CnvgHeader]
                        )
                        writer.writerow(header)
                        Flag = True
                    avgExecutionTime = float(
                        "%0.2f" % (sum(executionTime) / NumOfRuns)
                    )
                    avgConvergence = numpy.around(
                        numpy.mean(convergence, axis=0, dtype=numpy.float64),
                        decimals=2,
                    ).tolist()
                    a = numpy.concatenate(
                        [[optimizerName, objfname, avgExecutionTime],
                         avgConvergence]
                    )
                    writer.writerow(a)

    if Export_convergence:
        conv_plot.run(results_directory, optimizer, objectivefunc, Iterations)
    if Export_boxplot:
        box_plot.run(results_directory, optimizer, objectivefunc, Iterations)

    if not Flag:
        print(
            "No optimizer or cost function is selected. "
            "Check the lists of available optimizers and cost functions."
        )

    print("Execution completed")