import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment
import pulp
from PerAgentMDP import *

class MultiAgentMDP:
    def __init__(self, num_types, constraints):
        """
        初始化 MultiAgentMDP 类
        :param num_types: 总共有多少个type of resource
        :param constraints: 每一个action的限制条件
        """
        self.num_types = num_types
        self.C = constraints    # 如果num_types大于1，则constraints是一个1维有constraints个元素的数组
        self.agents = {}  # 用于存储所有 PerAgentMDP 对象，键为 agent_id，值为 PerAgentMDP 实例
        self.num_agents = 0  # 记录当前有多少个 PerAgentMDP 对象
        # self.decision = {}  # 记录当前的巨册变量
        self.average_cost = 0   # 记录当前的average_cost(average for N)
        self.stage = 0   # 记录当前的轮数

    def add_agent(self, agent, agent_key):
        """
        添加一个 PerAgentMDP 对象
        :param agent: PerAgentMDP 实例
        :param agent_key: 键，agent的唯一标识符
        """
        if not isinstance(agent, PerAgentMDP):
            raise ValueError("Instance error: you must add PerAgentMDP instances!")

        if self.num_types == 1 and not any(isinstance(agent, cls) for cls in (HomoDiscountMDP, HomoAverageMDP)):
            raise ValueError("Please use homogeneous agent system")

        if self.num_types > 1 and not any(isinstance(agent, cls) for cls in (HeteroSingleActionDiscountMDP, HeteroSingleActionAverageMDP, HeteroMultiActionDiscountMDP, HeteroMultiActionAverageMDP)):
            raise ValueError("Please use heterogeneous agent system")

        if agent_key in self.agents:
            raise ValueError(f"agent_key {agent_key} already exists")

        self.agents[agent_key] = agent  # 添加
        self.num_agents += 1  # 更新 PerAgentMDP 对象的数量

    def remove_agent(self, agent_key):
        """
        移除一个 PerAgentMDP 对象
        :param agent_key: 要移除的智能体的标识符
        """
        if agent_key not in self.agents:
            raise ValueError(f"agent_key {agent_key} does not exist")

        del self.agents[agent_key]
        self.num_agents -= 1

    def get_agent(self, agent_key):
        """
        获取一个 PerAgentMDP 对象
        :param agent_key: 智能体的标识符
        :return: PerAgentMDP 实例
        """
        return self.agents.get(agent_key)

    def get_all_agents(self):
        """
        获取所有 PerAgentMDP 对象
        :return: 所有 PerAgentMDP 实例的列表
        """
        return list(self.agents.values())

    def get_num_agents(self):
        """
        获取当前有多少个 PerAgentMDP 对象
        :return: PerAgentMDP 对象的数量
        """
        return self.num_agents

    def decision_making_homo_method1(self):
        """
        使用 PuLP 解决integer programming的问题
        当A=1时，则变为max weight matching问题，用scipy去解决
        :return: 决策变量 x_{na}
        问题描述： max_{x} \sum_{n=1}^{N}\sum_{a=0}^{A} w_{na} x_{na}
                 s.t.  \sum_{a=0}^{A} x_{na} = 1, \forall n
                       \sum_{n=1}^{N}\sum_{a=0}^{A} x_{na} \times a <= C
                       x_{na} \in \{0, 1\}, \forall n, a   (binary variable)
        """
        N = self.num_agents    # 有多少个agent
        A = next(iter(self.agents.values())).A  # 从第一个 agent 中获取A等于多少

        # 权重 w_{na} 是一个字典
        w = {}
        for n, (agent_key, agent) in enumerate(self.agents.items()):
            state = agent.state  # 获取当前状态
            index = agent.get_index_method1(state)  # 调用 get_index_method1 方法，传入 state
            for a in range(A + 1):
                w[(n + 1, a)] = index[a]    # (n, a)是键

        prob = pulp.LpProblem("Integer Programming", pulp.LpMaximize)

        # x为决策变量
        x = pulp.LpVariable.dicts("x", ((n, a) for n in range(1, N + 1) for a in range(A + 1)), cat="Binary")

        # 目标函数 \sum_{n=1}^{N}\sum_{a=0}^{A} w_{na} x_{na}
        prob += pulp.lpSum(w[(n, a)] * x[(n, a)] for n in range(1, N + 1) for a in range(A + 1))

        # 约束条件：\sum_{a=0}^{A} x_{na} = 1, \forall n
        for n in range(1, N + 1):
            prob += pulp.lpSum(
                x[(n, a)]
                for a in range(A + 1)
            ) == 1

        # 约束条件：\sum_{n=1}^{N}\sum_{a=0}^{A} x_{na} \times a <= C
        prob += pulp.lpSum(
            x[(n, a)] * a
            for n in range(1, N+1)
            for a in range(A + 1)
        ) <= self.C

        prob.solve()
        # optimal_value = pulp.value(prob.objective)
        decision = {}
        for n in range(1, N + 1):
            for a in range(A + 1):
                decision[(n, a)] = pulp.value(x[(n, a)])

        for n, agent in self.agents.items():
            # 确定第n个agent选择的动作a
            action = next(a for a in range(agent.A + 1) if decision[(n, a)] == 1.0)
            agent.action = action
        return decision

    def update_states(self):
        """
        :param decision: 是一个字典，decision_making_homo_method1的返回值
        :return: 返回到目前位止的average cost(average for stages and agents)
        """
        total_cost = 0
        for n, agent in self.agents.items():

            # 先计算cost # 这是我的设定
            cost = agent.get_cost_tillnow(agent.action)
            total_cost += cost

            # 更新agent状态
            agent.update_state(agent.action)

        self.average_cost = total_cost / self.num_agents
        return self.average_cost







if __name__ == "__main__":
    def transition_prob_generator(A, S):
        tensor = np.random.rand(A + 1, S, S)
        for i in range(A + 1):
            tensor[i] = tensor[i] / tensor[i].sum(axis=1, keepdims=True)
        return tensor

    def cost_func(state, action):
        return state

    N = 10
    A = 1
    S = 3
    C = 3
    stage = 20
    transition_prob = transition_prob_generator(A, S)
    # 建立multi_agent_mdp
    multi_agent_mdp = MultiAgentMDP(num_types=A, constraints=C)
    for n in range(1, N+1):
        agent = PerAgentMDP.factory_method(a=0, b=0, transition_prob=transition_prob, cost_func=cost_func, initial_state=n%S, beta=0.8)
        multi_agent_mdp.add_agent(agent, n)

    for t in range(stage):
        decision = multi_agent_mdp.decision_making_homo_method1()
        multi_agent_mdp.update_states(decision)
















