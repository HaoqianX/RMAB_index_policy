import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import networkx as nx
from scipy.optimize import linear_sum_assignment
from PerAgentMDP import *
from MultiAgentMDP import *



if __name__ == '__main__':
    def get_transition_prob_multi(p, S, A):
        """
        :param p: 一个agent使用一个channel instance
        :param S:
        :param A:
        :return:  一个transition_prob的tensor
        """
        transition_prob = np.zeros((A + 1, S, S))
        transition_prob[:, 0, 1] = 1
        """
                 a = 0  |           a = 1      |           a = 2              |  a
        p_{s, s+1} = 1  |  p_{s, s+1} = 1 - p  |  p_{s, s+1} = (1 - p)^2      | p_{s, s+1} = (1 - p)^a
          p_{s, 1} = 0  |    p_{s, 1} = p      |    p_{s, 1} = 1 - (1 - p)^2  | p_{s, 1} = 1 - (1 - p)^a
        """
        for s in range(1, S):
            for a in range(A + 1):
                transition_prob[a, s, min(s + 1, S - 1)] = pow(1 - p, a)
                transition_prob[a, s, 1] = 1 - pow(1 - p, a)

        return transition_prob


    def cost_func_multi(state, action):
        """
        :param state:
        :param action:
        :return:
        """
        if state >= 6:
            return pow(5, state - 4)
        return state


    N = 50
    A = 2  # 表示的是action从0到3共4个状态
    S = 8  # 表示的是state从0到S-1共S个状态
    C = 15
    G = 5
    beta = 0.7
    agent_type = [25, 10, 5, 5, 5]  # 与N保持一致
    p_type = [0.5, 0.55, 0.6, 0.65, 0.7]  # 与agant_type保持一致

    multi_agent_mdp = MultiAgentMDP(num_types=1, constraints=C)
    start = 1
    for i, group_size in enumerate(agent_type):
        end = start + group_size
        transition_prob = get_transition_prob_multi(p_type[i], S, A)
        for n in range(start, end):
            # agent = PerAgentMDP.factory_method(a=0, b=1, transition_prob=transition_prob, cost_func=cost_func, initial_state=0)
            agent = PerAgentMDP.factory_method(a=0, b=0, transition_prob=transition_prob, cost_func=cost_func_multi, initial_state=0, beta = beta)
            multi_agent_mdp.add_agent(agent, n)

        start = end

    for s in range(1, S):
        print(multi_agent_mdp.agents[49].get_index_method1(s))

    lamb = 175

    # gamma, f_star, pi_star = multi_agent_mdp.agents[49].value_iteration_average(lamb=lamb)
    f_star, pi_star = multi_agent_mdp.agents[49].value_iteration_discount(lamb=lamb)
    # print(gamma)
    print(f_star)
    print(pi_star)

    V_temp = np.zeros((A + 1, S))
    for s in range(1, S):
        for u in range(A + 1):
            # V_temp[u, s] = cost_func(s, u) + lamb * u + np.dot(transition_prob[u, s, :], f_star)
            V_temp[u, s] = cost_func_multi(s, u) + lamb * u + beta * np.dot(transition_prob[u, s, :], f_star)

    print(V_temp)



