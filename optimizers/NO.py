# -*- coding: utf-8 -*-
"""
Nemertea Optimization (NO)  -  v2, lean and greedy
===================================================
Bio-inspired metaheuristic based on the predatory behaviour of ribbon worms.

Each worm alternates between two states:

  TAXIS (search)   : chemotaxis  = drift toward a better worm (the "plume")
                                   + persistence of the last successful move
                     mechanotaxis = self-adapting local probing (1/5-rule)
  STRIKE (trigger) : fires when a worm has stagnated for S_c steps.
                     Ballistic leap toward gBest, length depends on the
                     worm's normalized fitness, then stylet-precision refinement.
                     Miss -> proboscis retraction: escape jump, search resumes.

Only ONE user parameter is left: S_c (stagnation threshold).
Everything else is self-adapting or derived from the search space.

Cost: about 1 function evaluation per worm per iteration
(the original needed 2*dim + 1).
"""

import numpy
from solution import solution
import time


def NO(objf, lb, ub, dim, PopSize, iters, function_name):

    S_c = 5                     # the only parameter: stagnation threshold

    # ── Initialization ─────────────────────────────────────────
    s = solution()
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    lb_arr = numpy.array(lb, dtype=float)
    ub_arr = numpy.array(ub, dtype=float)
    scale = ub_arr - lb_arr

    pos = lb_arr + numpy.random.rand(PopSize, dim) * scale
    fitness = numpy.array([objf.evaluate(pos[i, :]) for i in range(PopSize)])

    sigma = numpy.full(PopSize, 0.2)          # per-worm step size (fraction of domain)
    last_step = numpy.zeros((PopSize, dim))   # last successful move (momentum)
    stagn = numpy.zeros(PopSize, dtype=int)

    i_best = int(numpy.argmin(fitness))
    gBest = pos[i_best, :].copy()
    gBestScore = fitness[i_best]
    convergence_curve = numpy.zeros(iters)

    print('NO is optimizing  "' + function_name + '"')
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # ── Main loop ──────────────────────────────────────────────
    for t in range(iters):

        order = numpy.argsort(fitness)                 # rank 0 = best
        rank = numpy.empty(PopSize, dtype=int)
        rank[order] = numpy.arange(PopSize)
        f_best, f_worst = fitness[order[0]], fitness[order[-1]]
        f_norm = (fitness - f_best) / (f_worst - f_best + 1e-300)

        for i in range(PopSize):

            is_leader = (rank[i] == 0)

            if stagn[i] >= S_c and not is_leader:
                # ============ STRIKE ============
                diff = gBest - pos[i, :]
                lam = numpy.random.rand() * (1.0 + f_norm[i])   # worse worm -> longer leap
                x_s = pos[i, :] + lam * diff
                # stylet precision: step shrinks automatically with distance to prey
                x_s = x_s + 0.1 * numpy.abs(diff) * numpy.random.randn(dim) * (1.0 - f_norm[i] + 0.1)
                x_s = numpy.clip(x_s, lb_arr, ub_arr)
                f_s = objf.evaluate(x_s)

                if f_s < fitness[i]:                       # capture
                    last_step[i] = x_s - pos[i, :]
                    pos[i, :], fitness[i] = x_s, f_s
                    stagn[i] = 0
                else:                                      # miss: retract + escape
                    x_e = numpy.clip(pos[i, :] + 0.5 * numpy.abs(diff) * numpy.random.randn(dim),
                                     lb_arr, ub_arr)
                    pos[i, :], fitness[i] = x_e, objf.evaluate(x_e)
                    last_step[i] = 0.0
                    sigma[i] = max(sigma[i], 1e-3)
                    stagn[i] = 0
            else:
                # ============ TAXIS ============
                probing = is_leader or numpy.random.rand() < 0.5
                if probing:
                    # mechanotaxis: tactile probing of a few coordinates around the worm
                    mask = numpy.random.rand(dim) < max(1.0 / dim, numpy.random.rand())
                    x_n = pos[i, :] + mask * sigma[i] * scale * numpy.random.randn(dim)
                else:
                    # chemotaxis: drift toward a better worm + persistence + neighbour contact
                    k = order[numpy.random.randint(0, rank[i])]
                    a, b = numpy.random.randint(0, PopSize, 2)
                    x_n = (pos[i, :] + numpy.random.rand(dim) * (pos[k, :] - pos[i, :])
                           + numpy.random.rand() * last_step[i]
                           + numpy.random.rand() * (pos[a, :] - pos[b, :]))
                x_n = numpy.clip(x_n, lb_arr, ub_arr)
                f_n = objf.evaluate(x_n)

                if f_n < fitness[i]:                       # greedy acceptance
                    last_step[i] = x_n - pos[i, :]
                    pos[i, :], fitness[i] = x_n, f_n
                    stagn[i] = 0
                    if probing:
                        sigma[i] = min(sigma[i] * 1.5, 0.5)    # 1/5-rule: widen
                else:
                    last_step[i] *= 0.5
                    stagn[i] += 1
                    if probing:
                        sigma[i] = max(sigma[i] * 0.9, 1e-15)  # 1/5-rule: narrow

            if fitness[i] < gBestScore:
                gBestScore = fitness[i]
                gBest = pos[i, :].copy()

        convergence_curve[t] = gBestScore

    # ── Wrap up ────────────────────────────────────────────────
    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = convergence_curve
    s.optimizer = "NO"
    s.objfname = function_name
    s.bestIndividual = gBest
    s.best = gBestScore
    return s
