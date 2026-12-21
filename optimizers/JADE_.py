# -*- coding: utf-8 -*-
"""
Created on Sun May 15 22:37:00 2016

@author: Hossam Faris
"""

import random
import numpy
import numpy as np
import math
from solution import solution
import time
from numpy import abs, zeros, log10, where, arctanh, tanh
from numpy.random import uniform, standard_cauchy
from mealpy import FloatVar, DE, Optimizer

def JADE_(fobj, lb, ub, dim, SearchAgents_no, Tmax,function_name):

    p1 = {
    "bounds": FloatVar(lb=fobj.lb, ub=fobj.ub),
    "obj_func": fobj.evaluate,
    "minmax": "min",
    "name": function_name,
    "log_to": None,
    "save_population": True
    }
    print('Original JADE is optimizing  "' + function_name + '"')
    s = solution()
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    
    optimizer  = DE.JADE(epoch=Tmax, pop_size=SearchAgents_no, miu_f = 0.5, miu_cr = 0.5, pt = 0.1, ap = 0.1)
    g_best = optimizer.solve(p1)
    # Convergence_curve = np.zeros(Tmax)
    # Convergence_curve[iters] = optimizer.history.list_global_best_fit
            #t += 1
#             if t >= Tmax:
#                 break

    #return Sun_Score, Sun_Pos, Convergence_curve


    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = optimizer.history.list_global_best_fit
    s.optimizer = "JADE"
    s.objfname = function_name
    s.BestX = g_best.solution
    return s

