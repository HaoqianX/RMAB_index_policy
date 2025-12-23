import numpy as np
import pandas as pd
import math

class PerAgentMDP:
    def __init__(self, a, b, transition_prob, cost_func, initial_state):
        """
        :param a: 决定是homo还是hetero
        :param b: 决定是discount还是average
        :param transition_prob: 一个tensor，维度是(action_num, state_num, state_num)
        :param reward_func: 一个function，参数是(state, action)，它只作为第一项。
        :param initial_state: 这个per_agent的初始state
        """
        self.a = a
        self.b = b
        self.S = transition_prob.shape[1]    # num_state
        self.A = transition_prob.shape[0] - 1    # action_num
        self.transition_prob = transition_prob    # a tensor
        self.cost_func = cost_func    # a function
        self.state = initial_state     # a value
        self.action = 0    # a value or a tensor（取决于是homo还是hetero）  # 后续的代码中我并没有用这个属性，而是作为了参数
        self.cost = 0    # a value that computes the total everage/discount cost till the current stage
        self.stage = 0    # 当前这个PerAgentMDP实例在哪个stage

    def __str__(self):
        return f"PerAgentMDP(a={self.a}, b={self.b})"

    @staticmethod
    def factory_method(a, b, **kwargs):   # 用于生成子类
        if a == 0 and b == 0:
            return HomoDiscountMDP(a, b, **kwargs)
        elif a == 0 and b == 1:
            return HomoAverageMDP(a, b, **kwargs)       # 此处遗留hetero的情况
        else:
            raise ValueError("Invalid combination of 'a' and 'b'")


    def update_state(self, action):
        transition_prob = self.transition_prob[action, self.state, :]
        next_state = np.random.choice(len(transition_prob), p=transition_prob)
        self.stage += 1
        self.state = next_state

    def get_state(self):
        return self.state

    def update_stage(self):
        return self.stage



class HomoDiscountMDP(PerAgentMDP):
    def __init__(self, a, b, transition_prob, cost_func, initial_state, beta):
        super().__init__(a, b, transition_prob, cost_func, initial_state)
        self.beta = beta
        self.V_star = np.ones(self.S)     # 是否要作为一个属性，我们待定
        self.pi_star = np.ones(self.S)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b})"

    def get_cost(self, action):
        return self.cost_func(self.state, action)

    def get_cost_tillnow(self, action):
        self.cost += (1 - self.beta) * self.get_cost(action) * pow(self.beta, self.stage)
        return self.cost

    def value_iteration_discount(self, lamb, itr_number = 50):
        V_temp = np.zeros((self.A + 1, self.S))

        for itr in range(itr_number):
            # Iterating over each state except the last one
            for s in range(1, self.S):
                for u in range(self.A + 1):
                    V_temp[u, s] = self.cost_func(s, u) + lamb * u + self.beta * np.dot(self.transition_prob[u, s, :], self.V_star)
            for s in range(1, self.S):
                self.V_star[s] = np.min(V_temp[:, s])
                self.pi_star[s] = np.argmin(V_temp[:, s])

        return self.V_star, self.pi_star

    def verify_indexability_numerical_method1(self, lamb_grid):     # 检查是否满足indexability的必要条件
        """
        :return: sign = -1表示
        """
        length = len(lamb_grid)
        pi_grid = np.zeros((self.S, length))
        sign = -1

        for i in range(length):
            _, pi_grid[:, i] = self.value_iteration_discount(lamb_grid[i])

        for s in range(1, self.S):
            for q in range(length - 1):
                if pi_grid[s, q] < pi_grid[s, q + 1]:
                    sign = 1

        return sign, pd.DataFrame(pi_grid)

    def binary_search_method1(self, state, action):   # 此处action需要大于1
        """
        二分查找最大的 lamb，使得 self.pi_star[state] == action
        :param state: 状态
        :param action: 动作
        :return: 最大的 lamb
        """
        precise_level = 1e-2      # 精度
        left = 0  # lamb 的最小值
        right = 5000  # lamb 的最大值（在不同的应用下要改这个值！！！）

        while right - left > precise_level:
            mid = (left + right) / 2
            self.value_iteration_discount(mid)  # 更新 self.V_star 和 self.pi_star

            if self.pi_star[state] == action:
                left = mid
            else:
                right = mid

        return left

    def get_index_method1(self, state):  # 当前状态下不同action的index
        """
        假设A=11
        第零步：按照binary search的计算结果大致像这样：
                    null,  k(s, 2),   null,  k(s, 4),  null,   k(s, 6),  null,    null,   k(s, 9), null, null
        第一步变为：j(s, 2), j(s, 2), j(s, 4), j(s, 4), j(s, 6), j(s, 6), j(s, 9), j(s, 9), j(s, 9),  0,    0     # 其中j(s, 10)和j(s, 11)都是0
        第二部变为: i(s, 1)=j(s, 2)
                  i(s, 2)=j(s, 2) + j(s, 2)
                  i(s, 3)=j(s, 2) + j(s, 2) + j(s, 4)
                  i(s, 4)=j(s, 2) + j(s, 2) + j(s, 4) + j(s, 4)
                  ...
                  i(s, 11)=j(s, 2) + j(s, 2) + j(s, 4) + j(s, 4) + j(s, 6) + j(s, 6) + j(s, 9) + j(s, 9) + j(s, 9) + 0 + 0
        """
        kndex = np.zeros(self.A + 1)
        index = np.zeros(self.A + 1)
        for u in range(1, self.A + 1):
            kndex[u] = self.binary_search_method1(state, u)    # 此处让index[0]=0了 # 第零步

        jndex = kndex

        for u in range(self.A - 1, 0, -1):    # 第一步
            if kndex[u] == 0:
                jndex[u] = jndex[u + 1]
        for u in range(1, self.A + 1):    # 第二步
            for i in range(1, u + 1):
                if kndex[u] != 0:
                    index[u] += jndex[i]      # 这里需要注意：此处一层循环就可以完成，但为了写的清楚一点，用两层循环代替
        """
        这里需要注意的是：在A=1（即homogeneous，适用于最普通的Whittle index）的场景下，该函数仍然是正确的。这保证了homo_single_action和homo_multi_action的一致性
        """
        return index

class HomoAverageMDP(PerAgentMDP):
    def __init__(self, a, b, transition_prob, cost_func, initial_state):
        super().__init__(a, b, transition_prob, cost_func, initial_state)
        self.f_star = np.ones(self.S)
        self.pi_star = np.ones(self.S)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b})"

    def get_cost(self, action):
        return self.cost_func(self.state, action)

    def get_cost_tillnow(self, action):
        """
        使用增量更新的方式：
        average cost a, total cost C, this stage cost c.
        a = C/t
        C <- C + c
        a <- (C + c)/(t + 1) = (at + c)/(t + 1) = t/(t+1)*a + 1/(t+1)*c
        """
        self.cost = self.stage / (self.stage + 1) * self.cost + 1/(self.stage + 1) * self.get_cost(action)
        return self.cost

    def value_iteration_average(self, lamb, itr_number = 50):
        # 使用的是relative value iteration
        V_temp = np.zeros((self.A + 1 , self.S))

        for itr in range(itr_number):
            for s in range(1, self.S):
                for u in range(self.A + 1):
                    V_temp[u, s] = self.cost_func(s, u) + lamb * u + np.dot(self.transition_prob[u, s, :], self.f_star)
            for s in range(1, self.S):
                self.f_star[s] = np.min(V_temp[:, s]) - np.min(V_temp[:, 1])
                self.pi_star[s] = np.argmin(V_temp[:, s])
            self.gamma = np.min(V_temp[:, 1])

        return self.gamma, self.f_star, self.pi_star

    def binary_search_method1(self, state, action, precise_level = 1e-2):   # 此处action需要大于1
        """
        二分查找最大的 lamb，使得 self.pi_star[state] == action
        :param state: 状态
        :param action: 动作
        :param precise_level: 精度
        :return: 最大的 lamb
        """
        left = 0  # lamb 的最小值
        right = 10000  # lamb 的最大值（在不同的应用下要改这个值！！！）

        while right - left > precise_level:
            mid = (left + right) / 2
            self.value_iteration_average(mid)  # 更新 self.V_star 和 self.pi_star

            if self.pi_star[state] == action:
                left = mid
            else:
                right = mid

        return left

    def get_index_method1(self, state):  # 当前状态下不同action的index
        """
        假设A=11
        第零步：按照binary search的计算结果大致像这样：
                    null,  j(s, 2),   null,  j(s, 4),  null,   j(s, 6),  null,    null,   j(s, 9), null, null
        第一步变为：j(s, 2), j(s, 2), j(s, 4), j(s, 4), j(s, 6), j(s, 6), j(s, 9), j(s, 9), j(s, 9),  0,    0     # 其中j(s, 10)和j(s, 11)都是0
        第二部变为: i(s, 1)=j(s, 2)
                  i(s, 2)=j(s, 2) + j(s, 2)
                  i(s, 3)=j(s, 2) + j(s, 2) + j(s, 4)
                  i(s, 4)=j(s, 2) + j(s, 2) + j(s, 4) + j(s, 4)
                  ...
                  i(s, 11)=j(s, 2) + j(s, 2) + j(s, 4) + j(s, 4) + j(s, 6) + j(s, 6) + j(s, 9) + j(s, 9) + j(s, 9) + 0 + 0
        """
        kndex = np.zeros(self.A + 1)
        index = np.zeros(self.A + 1)
        for u in range(1, self.A + 1):
            kndex[u] = self.binary_search_method1(state, u)  # 此处让index[0]=0了 # 第零步

        jndex = kndex

        for u in range(self.A - 1, 0, -1):  # 第一步
            if kndex[u] == 0:
                jndex[u] = jndex[u + 1]
        for u in range(1, self.A + 1):  # 第二步
            for i in range(1, u + 1):
                if kndex[u] != 0:
                    index[u] += jndex[i]  # 这里需要注意：此处一层循环就可以完成，但为了写的清楚一点，用两层循环代替

        """
        这里需要注意的是：在A=1（即homogeneous，适用于最普通的Whittle index）的场景下，该函数仍然是正确的。这保证了homo_single_action和homo_multi_action的一致性
        """
        return index


class HeteroSingleActionDiscountMDP(PerAgentMDP):
    def __init__(self, a, b, c):
        super().__init__(a, b, c)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

class HeteroSingleActionAverageMDP(PerAgentMDP):
    def __init__(self, a, b, c):
        super().__init__(a, b, c)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

class HeteroMultiActionDiscountMDP(PerAgentMDP):
    def __init__(self, a, b, c):
        super().__init__(a, b, c)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

class HeteroMultiActionAverageMDP(PerAgentMDP):
    def __init__(self, a, b, c):
        super().__init__(a, b, c)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"
