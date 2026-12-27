# -*- coding: utf-8 -*-
"""
NO and its ablation variants under an exact evaluation budget.

The variant "NO" reproduces ``optimizers/NO.py`` of the NO-Optimizer
repository draw for draw (the implementation used for the Section 4 results):
with ``budget=None`` and the same seed it returns the same best value and the
same convergence curve (checked by ``run_ablation_main_protocol.py --stage
check``). The other variants change one mechanism each:

    NO                   as in Section 4 (no restart)
    NO-noStrike          trigger never fires: taxis only (Eqs. 4-7)
    NO-randomTrigger     a non-leader worm strikes with fixed probability p
                         per iteration, p matched to the strike frequency of NO
    NO-scheduleTrigger   time-driven trigger: probability 2 p (FE / budget),
                         same mean frequency as NO but driven by the clock
    NO-noEscape          a missed strike is retracted without the escape jump
                         (worm stays, no extra evaluation)
    NO+restart           NO plus the diversity-aware restart of Section 3.6
                         (Div_min = 1e-3, K = 10, N_inj = max(1, N // 10))

All variants keep the leader exclusion and the strike operator (Eq. 10)
unchanged unless stated. ``budget`` stops the run exactly when the given
number of objective evaluations has been spent, including escape jumps and
restarts, so every variant receives the same number of evaluations.
"""

import time

import numpy

VARIANTS = ("NO", "NO-noStrike", "NO-randomTrigger", "NO-scheduleTrigger",
            "NO-noEscape", "NO+restart")


class _BudgetExhausted(Exception):
    pass


class _Counter:
    def __init__(self, objf, budget):
        self.objf, self.budget, self.n = objf, budget, 0

    def evaluate(self, x):
        if self.budget is not None and self.n >= self.budget:
            raise _BudgetExhausted
        self.n += 1
        return self.objf.evaluate(x)


def _diversity(pos, scale):
    """Eq. (13): mean absolute deviation from the median, per range."""
    med = numpy.median(pos, axis=0)
    return float(numpy.mean(numpy.mean(numpy.abs(med - pos), axis=0) / scale))


def NO_variant(objf, lb, ub, dim, PopSize, variant="NO", budget=None,
               iters=None, S_c=5, p_trigger=None, Div_min=1e-3, K_restart=10):
    """Run one NO variant. Give ``budget`` (exact FE cap) or ``iters``.

    Returns a dict with best, curve (best value after each iteration),
    nfe, iterations and operator counters.
    """
    if variant not in VARIANTS:
        raise ValueError("unknown variant %r" % variant)
    if variant in ("NO-randomTrigger", "NO-scheduleTrigger") and p_trigger is None:
        raise ValueError("%s needs p_trigger" % variant)
    if budget is None and iters is None:
        raise ValueError("give budget or iters")
    max_iters = iters if iters is not None else 10 ** 9
    f = _Counter(objf, budget)
    cnt = dict(strikes=0, hits=0, misses=0, escapes=0, restarts=0,
               strike_gain=0.0, taxis_gain=0.0)

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    lb_arr = numpy.array(lb, dtype=float)
    ub_arr = numpy.array(ub, dtype=float)
    scale = ub_arr - lb_arr

    t0 = time.time()
    curve = []
    pos = lb_arr + numpy.random.rand(PopSize, dim) * scale
    fitness = numpy.empty(PopSize)
    gBestScore, gBest = numpy.inf, None
    t = 0
    try:
        for i in range(PopSize):
            fitness[i] = f.evaluate(pos[i, :])
            if fitness[i] < gBestScore:
                gBestScore, gBest = fitness[i], pos[i, :].copy()
        sigma = numpy.full(PopSize, 0.2)
        last_step = numpy.zeros((PopSize, dim))
        stagn = numpy.zeros(PopSize, dtype=int)
        i_best = int(numpy.argmin(fitness))
        gBest, gBestScore = pos[i_best, :].copy(), fitness[i_best]
        low_div = 0

        while t < max_iters:
            order = numpy.argsort(fitness)
            rank = numpy.empty(PopSize, dtype=int)
            rank[order] = numpy.arange(PopSize)
            f_best, f_worst = fitness[order[0]], fitness[order[-1]]
            f_norm = (fitness - f_best) / (f_worst - f_best + 1e-300)

            for i in range(PopSize):
                is_leader = (rank[i] == 0)
                # ---- Eq. (9) and its ablations
                if variant == "NO-noStrike":
                    fire = False
                elif variant == "NO-randomTrigger":
                    fire = (not is_leader) and numpy.random.rand() < p_trigger
                elif variant == "NO-scheduleTrigger":
                    frac = f.n / budget if budget else t / max_iters
                    fire = (not is_leader) and numpy.random.rand() < min(1.0, 2.0 * p_trigger * frac)
                else:
                    fire = stagn[i] >= S_c and not is_leader

                if fire:
                    cnt["strikes"] += 1
                    diff = gBest - pos[i, :]
                    lam = numpy.random.rand() * (1.0 + f_norm[i])
                    x_s = pos[i, :] + lam * diff
                    x_s = x_s + 0.1 * numpy.abs(diff) * numpy.random.randn(dim) * (1.0 - f_norm[i] + 0.1)
                    x_s = numpy.clip(x_s, lb_arr, ub_arr)
                    f_s = f.evaluate(x_s)
                    if f_s < fitness[i]:
                        cnt["hits"] += 1
                        cnt["strike_gain"] += fitness[i] - f_s
                        last_step[i] = x_s - pos[i, :]
                        pos[i, :], fitness[i] = x_s, f_s
                        stagn[i] = 0
                    else:
                        cnt["misses"] += 1
                        if variant == "NO-noEscape":
                            last_step[i] = 0.0
                            stagn[i] = 0
                        else:
                            x_e = numpy.clip(pos[i, :] + 0.5 * numpy.abs(diff) * numpy.random.randn(dim),
                                             lb_arr, ub_arr)
                            cnt["escapes"] += 1
                            pos[i, :], fitness[i] = x_e, f.evaluate(x_e)
                            last_step[i] = 0.0
                            sigma[i] = max(sigma[i], 1e-3)
                            stagn[i] = 0
                else:
                    probing = is_leader or numpy.random.rand() < 0.5
                    if probing:
                        mask = numpy.random.rand(dim) < max(1.0 / dim, numpy.random.rand())
                        x_n = pos[i, :] + mask * sigma[i] * scale * numpy.random.randn(dim)
                    else:
                        k = order[numpy.random.randint(0, rank[i])]
                        a, b = numpy.random.randint(0, PopSize, 2)
                        x_n = (pos[i, :] + numpy.random.rand(dim) * (pos[k, :] - pos[i, :])
                               + numpy.random.rand() * last_step[i]
                               + numpy.random.rand() * (pos[a, :] - pos[b, :]))
                    x_n = numpy.clip(x_n, lb_arr, ub_arr)
                    f_n = f.evaluate(x_n)
                    if f_n < fitness[i]:
                        cnt["taxis_gain"] += fitness[i] - f_n
                        last_step[i] = x_n - pos[i, :]
                        pos[i, :], fitness[i] = x_n, f_n
                        stagn[i] = 0
                        if probing:
                            sigma[i] = min(sigma[i] * 1.5, 0.5)
                    else:
                        last_step[i] *= 0.5
                        stagn[i] += 1
                        if probing:
                            sigma[i] = max(sigma[i] * 0.9, 1e-15)

                if fitness[i] < gBestScore:
                    gBestScore = fitness[i]
                    gBest = pos[i, :].copy()

            if variant == "NO+restart":
                div = _diversity(pos, scale)
                low_div = low_div + 1 if div < Div_min else 0
                if low_div >= K_restart:
                    cnt["restarts"] += 1
                    for idx in order[::-1][:max(1, PopSize // 10)]:
                        pos[idx, :] = lb_arr + numpy.random.rand(dim) * scale
                        fitness[idx] = f.evaluate(pos[idx, :])
                        sigma[idx], last_step[idx], stagn[idx] = 0.2, 0.0, 0
                        if fitness[idx] < gBestScore:
                            gBestScore, gBest = fitness[idx], pos[idx, :].copy()
                    low_div = 0
            curve.append(gBestScore)
            t += 1
    except _BudgetExhausted:
        curve.append(gBestScore)      # partial last iteration
    return dict(best=float(gBestScore), x=gBest, curve=numpy.array(curve),
                nfe=f.n, iterations=t, seconds=time.time() - t0, **cnt)
