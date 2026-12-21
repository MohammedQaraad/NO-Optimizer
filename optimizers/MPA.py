# -*- coding: utf-8 -*-
"""
Created on Tue Dec 19 23:10:02 2023

@author: Dr. Nazar
"""
from solution import solution
import time
import random
import numpy as np
import math
def MPA(objf,lb,ub,dim,SearchAgents_no,Max_iter,function_name):
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    # Initialize the positions of search agents
    Prey = np.zeros((SearchAgents_no, dim))
    for i in range(dim):
        Prey[:, i] = np.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]
        
    Top_predator_pos = np.zeros(dim)
    Top_predator_fit = np.inf

    Convergence_curve = np.zeros(Max_iter)
    stepsize = np.zeros((SearchAgents_no, dim))
    fitness = np.full((SearchAgents_no, 1), np.inf)

    
    Iter = 0
    FADs = 0.2
    P = 0.5
    s = solution()

    print('MPA is optimizing  "' + function_name + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    
    while Iter < Max_iter:
        # Detecting top predator
        for i in range(Prey.shape[0]):
            # Check if moths go out of the search spaceand bring it back
            for j in range(dim):
                Prey[i, j] = np.clip(Prey[i, j], lb[j], ub[j])
            fitness[i, 0] = objf.evaluate(Prey[i, :])

            if fitness[i, 0] < Top_predator_fit:
                Top_predator_fit = fitness[i, 0]
                Top_predator_pos = Prey[i, :]

        # Marine Memory saving
        if Iter == 0:
            fit_old = fitness
            Prey_old = Prey

        Inx = fit_old < fitness
        Indx = np.tile(Inx, (1, dim))
        Prey = Indx * Prey_old + ~Indx * Prey
        fitness = Inx * fit_old + ~Inx * fitness

        fit_old = fitness
        Prey_old = Prey

        Elite = np.tile(Top_predator_pos, (SearchAgents_no, 1))
        CF = (1 - Iter / Max_iter) ** (2 * Iter / Max_iter)

        RB = np.random.randn(SearchAgents_no, dim)
        for i in range(Prey.shape[0]):
            RL = 0.05 * Levy(dim)
            for j in range(Prey.shape[1]):
                R = random.uniform(0,1)
                # Phase 1
                if Iter < Max_iter / 3:
                    stepsize[i, j] = RB[i, j] * (Elite[i, j] - RB[i, j] * Prey[i, j])
                    Prey[i, j] = Prey[i, j] + P * R * stepsize[i, j]
                # Phase 2
                elif Iter > Max_iter / 3 and Iter < 2 * Max_iter / 3:
                    if i > Prey.shape[0] / 2:
                        stepsize[i, j] = RB[i, j] * (RB[i, j] * Elite[i, j] - Prey[i, j])
                        Prey[i, j] = Elite[i, j] + P * CF * stepsize[i, j]
                    else:
                        stepsize[i, j] = RL[j] * (Elite[i, j] - RL[j] * Prey[i, j])
                        Prey[i, j] = Prey[i, j] + P * R * stepsize[i, j]
                # Phase 3
                else:
                    stepsize[i, j] = RL[j] * (RL[j] * Elite[i, j] - Prey[i, j])
                    Prey[i, j] = Elite[i, j] + P * CF * stepsize[i, j]

        
            if Iter == 0:
                fit_old = fitness
                Prey_old = Prey

            Inx = fit_old < fitness
            Indx = np.tile(Inx, (1, dim))
            Prey = Indx * Prey_old + ~Indx * Prey
            fitness = Inx * fit_old + ~Inx * fitness

            fit_old = fitness
            Prey_old = Prey
        # Eddy formation and FADs effect
            U1 = np.random.rand(SearchAgents_no, dim)
            U =np.where(U1 > 0.2, 1, 0)
            # Check if moths go out of the search spaceand bring it back
            for j in range(dim):
                r = np.random.rand()
                if r<0.2:
                   Prey[i,j] = Prey[i,j] + CF * ((lb[j] + np.random.rand() * (ub[j] - lb[j])) * U[i,j])
          
                else:
                   r1 = np.random.rand()
                   # select 3 random solution except current solution
                   ids_except_current = [_ for _ in range(SearchAgents_no) if _ != i]
                   id_1, id_2= random.sample(ids_except_current, 2)

                   stepsize[i,j] = (FADs * (1 - r1) + r1) * (Prey[id_1, j] - Prey[id_2, j])
                   Prey[i,j]= Prey[i,j] + stepsize[i,j]
                

        Iter = Iter + 1
        Convergence_curve[Iter - 1] = Top_predator_fit
#         if Iter % 1 == 0:
#             print(["At iteration " + str(Iter) + " the best fitness is " + str(Top_predator_fit)])
    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = Convergence_curve
    s.optimizer = "MPA"
    s.objfname = function_name
    
    
    
    
    return s



def Levy(dim):
    beta=1.5
    sigma=(math.gamma(1+beta)*math.sin(math.pi*beta/2)/(math.gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta) 
    u= 0.01*np.random.randn(dim)*sigma
    v = np.random.randn(dim)
    zz = np.power(np.absolute(v),(1/beta))
    step = np.divide(u,zz)
    return step