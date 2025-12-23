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
import ast

if __name__ == "__main__":
    def get_transition_prob(p, S, A):
        """
        :param p: 一个agent使用一个channel instance
        :param S:
        :param A:
        :return:  一个transition_prob的tensor
        """
        transition_prob = np.zeros((2, S, S))
        transition_prob[:, 0, 1] = 1



    def cost_func(state, action):
        """
        :param state:
        :param action:
        :return:
        """



    df = pd.read_csv('cost_5_9_30_3_1.csv')

    # 取出第22列（索引为20），并从第2行到第51行
    column_22 = df.iloc[0:50, 21]  # iloc[行索引, 列索引]

    # 假设每个元素是一个二元组 (s, a)，我们只需要取出 s
    # 使用列表推导式来获取每个二元组的第一个元素 (s)
    s_values = [ast.literal_eval(item)[0] for item in column_22]
    index_values = []


    N = 50
    A = 3  # 表示的是action从0到3共4个状态
    S = 9  # 表示的是state从1到S-1共S-1个状态
    C = 30
    G = 5
    agent_type = [25, 5, 10, 5, 5]  # 与N保持一致
    p_type = [0.5, 0.55, 0.6, 0.65, 0.7]  # 与agant_type保持一致

    multi_agent_mdp = MultiAgentMDP(num_types=1, constraints=C)
    start = 1
    for i, group_size in enumerate(agent_type):
        end = start + group_size
        transition_prob = get_transition_prob(p_type[i], S, A)
        for n in range(start, end):
            agent = PerAgentMDP.factory_method(a=0, b=1, transition_prob=transition_prob, cost_func=cost_func, initial_state=s_values[n-1])
            index = agent.get_index_method1(agent.state).tolist()
            index_values.append(index)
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
    print(index_values)
