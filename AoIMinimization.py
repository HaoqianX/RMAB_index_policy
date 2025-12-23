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

if __name__ == "__main__":
    def get_transition_prob(p, S, A):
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
                transition_prob[a, s, min(s+1, S-1)] = pow(1 - p, a)
                transition_prob[a, s, 1] = 1 - pow(1 - p, a)

        return transition_prob

    def cost_func(state, action):
        """
        :param state:
        :param action:
        :return:
        """
        if state <= 5:
            return state
        else:
            return 200


    N = 50
    A = 3  # 表示的是action从0到3共4个状态
    S = 9  # 表示的是state从1到S-1共S-1个状态
    C = 30
    G = 5
    beta = 0.7
    agent_type = [25, 5, 10, 5, 5]  # 与N保持一致
    p_type = [0.5, 0.55, 0.6, 0.65, 0.7]  # 与agant_type保持一致

    multi_agent_mdp = MultiAgentMDP(num_types=1, constraints=C)
    start = 1
    for i, group_size in enumerate(agent_type):
        end = start + group_size
        transition_prob = get_transition_prob(p_type[i], S, A)
        for n in range(start, end):
            agent = PerAgentMDP.factory_method(a = 0, b = 1, transition_prob = transition_prob, cost_func = cost_func, initial_state = 1)
            multi_agent_mdp.add_agent(agent, n)

        start = end

    stage = 30
    stage_cost = np.zeros(stage)
    table = {n: [] for n in range(1, N+1)}  # 为了记录(state, action)在每一个stage的二元组
    for t in range(stage):
        multi_agent_mdp.decision_making_homo_method1()
        for n, agent in multi_agent_mdp.agents.items():
            state = agent.state
            action = agent.action
            table[n].append((state, action))

        # count_A = sum(1 for (n, a), value in decision.items() if a == A and value == 1)    # 看看使用multiaction的agent情况
        average_cost = multi_agent_mdp.update_states()
        stage_cost[t] = average_cost
        # print(f"stage: {t}, count: {count_A}")
        print(f"stage: {t}")

    with open(f'cost_5_{S}_{C}_{A}_2.csv', 'w', newline='') as file:
        writer = csv.writer(file)

        # 写表头，包含所有 agent 的名称，列出 'Stage 1', 'Stage 2', ...作为表头
        header = ['Stage'] + [f'Stage {t + 1}' for t in range(stage)]  # Stage 1, Stage 2, ...
        writer.writerow(header)

        # 每个 agent 的数据按列写入
        for n in range(1, N + 1):
            row = [f'Agent {n}']  # 第一列是 agent 的编号
            for t in range(stage):
                row.append(table[n][t])  # 每个 agent 在 t 时刻的 (state, action)
            writer.writerow(row)





    x = np.arange(stage)

    plt.plot(x, stage_cost, linestyle='-', color='k', label="A = 3")

    # plt.title("折线图示例")
    plt.xlabel("Epochs")
    plt.ylabel("Average Cost")

    # 设置横坐标的显示间隔为50
    plt.xticks(np.arange(0, stage, 5))  # 从0开始，每隔50显示一个坐标

    plt.legend()
    # plt.grid(True)
    plt.savefig(f'cost_5_{S}_{C}_{A}_2.png')
    plt.show()
    np.save(f'cost_5_{S}_{C}_{A}_2.npy', stage_cost)
    np.savetxt(f'cost_5_{S}_{C}_{A}_2.txt', stage_cost)









