# 2024/11/12
import numpy as np
import pandas as pd

import numpy as np
import pandas as pd
import random

class PerAgentMDP:
    """
    Parameters:
        - a: homogeneous 0 or heterogeneous 1
        - b: single action 0 or multi action 1
        - c: discount 0 or average 1
    """

    def __init__(self, a, b, c):
        self.a = a
        self.b = b
        self.c = c

    def __str__(self):
        return f"PerAgentMDP(a={self.a}, b={self.b})"

    @staticmethod
    def factory_method(a, b, c, **kwargs):   # 用于生成子类
        if a == 0 and b == 0 and c == 0:
            return HomoSingleActionDiscountMDP(a, b, c, **kwargs)
        elif a == 0 and b == 0 and c == 1:
            return HomoSingleActionAverageMDP(a, b, c, **kwargs)
        elif a == 0 and b == 1 and c == 0:
            return HomoMultiActionDiscountMDP(a, b, c, **kwargs)
        elif a == 0 and b == 1 and c == 1:
            return HomoMultiActionAverageMDP(a, b, c, **kwargs)
        elif a == 1 and b == 0 and c == 0:
            return HeteroSingleActionDiscountMDP(a, b, c, **kwargs)
        elif a == 1 and b == 0 and c == 1:
            return HeteroSingleActionAverageMDP(a, b, c, **kwargs)
        elif a == 1 and b == 1 and c == 0:
            return HeteroMultiActionDiscountMDP(a, b, c, **kwargs)
        elif a == 1 and b == 1 and c == 1:
            return HeteroMultiActionAverageMDP(a, b, c, **kwargs)
        else:
            raise ValueError("Invalid combination of 'a' and 'b'")

class HomoSingleActionDiscountMDP(PerAgentMDP):
    def __init__(self, a, b, c, beta, transition_tensor, cost_tensor):
        super().__init__(a, b, c)
        self.beta = beta
        self.p = transition_tensor   # 2*state_number*state_number
        self.l = cost_tensor   # 2*state_number
        self.state = transition_tensor.shape[1]
        self.V_star = np.ones(self.state)
        self.pi_star = np.ones(self.state)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

    def value_iteration_homo_singleaction_discount(self, lamb):
        V_temp = np.zeros((2, self.state))
        itr_number = 1000

        for itr in range(itr_number):
            # Iterating over each state except the last one
            for s in range(self.state):
                for u in range(2):
                    vt = 0
                    for s_prime in range(self.state):
                        vt += self.p[u, s, s_prime] * self.V_star[s_prime]

                    V_temp[u, s] = self.l[u, s] + lamb * u + self.beta * vt

                self.V_star[s] = np.min(V_temp[:, s])
                self.pi_star[s] = np.argmin(V_temp[:, s])

        return self.V_star, self.pi_star

    def verify_indexability_numerical(self, lamb_grid):
        length = len(lamb_grid)
        pi_grid = np.zeros((self.state, length))

        for i in range(length):
            _, pi_grid[:, i] = self.value_iteration_homo_singleaction_discount(lamb_grid[i])

        return pd.DataFrame(pi_grid)


class HomoSingleActionAverageMDP(PerAgentMDP):
    # 假设每一个state都是recurrent state，且我们假设f(1)=0
    def __init__(self, a, b, c, transition_tensor, cost_tensor):
        super().__init__(a, b, c)
        self.p = transition_tensor  # 2*state_number*state_number
        self.l = cost_tensor  # 2*state_number
        self.state = transition_tensor.shape[1]
        self.f_star = np.ones(self.state)    # V_star[1] = 0
        self.gamma = 0
        self.pi_star = np.ones(self.state)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

    def value_iteration_homo_singleaction_average(self, lamb):
        # 使用的是relative value iteration
        V_tmp = np.zeros((2, self.state))
        itr_number = 1000

        for itr in range(itr_number):
            for s in range(self.state):
                for u in range(2):
                    vt = 0
                    for s_prime in range(self.state):
                        vt += self.p[u, s, s_prime] * self.f_star[s_prime]

                    V_tmp[u, s] = self.l[u, s] + lamb * u + vt

                self.f_star[s] = np.min(V_tmp[:, s]) - np.min(V_tmp[:, 1])
                self.pi_star[s] = np.argmin(V_tmp[:, s])
            self.gamma = np.min(V_tmp[:, 1])

        return self.gamma, self.f_star, self.pi_star

    def verify_indexability_numerical(self, lamb_grid):
        length = len(lamb_grid)
        pi_grid = np.zeros((self.state, length))
        sign = -1

        for i in range(length):
            _, _, pi_grid[:, i] = self.value_iteration_homo_singleaction_average(lamb_grid[i])

        for s in range(self.state):
            for q in range(length-1):
                if pi_grid[s, q] < pi_grid[s, q+1]:
                    sign = 1

        return sign, pd.DataFrame(pi_grid)


class HomoMultiActionDiscountMDP(PerAgentMDP):
    def __init__(self, a, b, c, beta, transition_tensor, cost_tensor):
        super().__init__(a, b, c)
        self.beta = beta
        self.p = transition_tensor  # 2*state_number*state_number
        self.l = cost_tensor  # 2*state_number
        self.K = transition_tensor.shape[0]-1  # 每种channel instance的限制数量
        self.state = transition_tensor.shape[1]
        self.V_star = np.ones(self.state)
        self.pi_star = np.ones(self.state)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

    def value_iteration_homo_multiaction_discount(self, lamb):
        V_temp = np.zeros((self.K+1, self.state))
        itr_number = 1000

        for itr in range(itr_number):
            # Iterating over each state except the last one
            for s in range(self.state):
                for u in range(self.K+1):
                    vt = 0
                    for s_prime in range(self.state):
                        vt += self.p[u, s, s_prime] * self.V_star[s_prime]

                    V_temp[u, s] = self.l[u, s] + lamb * u + self.beta * vt

                self.V_star[s] = np.min(V_temp[:, s])
                self.pi_star[s] = np.argmin(V_temp[:, s])

        return self.V_star, self.pi_star

    def verify_indexability_numerical_method1(self, lamb_grid):
        length = len(lamb_grid)
        pi_grid = np.zeros((self.state, length))
        sign = -1

        for i in range(length):
            _, pi_grid[:, i] = self.value_iteration_homo_multiaction_discount(lamb_grid[i])

        for s in range(self.state):
            for q in range(length-1):
                if pi_grid[s, q] < pi_grid[s, q+1]:
                    sign = 1

        return sign, pd.DataFrame(pi_grid)

    def value_iteration_homo_multiaction_2_hetero(self, k, lamb_1, lamb_2):
        dualcost_vector = np.ones(self.K + 1)
        V_star = np.zeros(self.state)
        pi_star = np.zeros(self.state)

        for i in range(self.K + 1):
            dualcost_vector[i] = i * lamb_1
        dualcost_vector[k] = lamb_2

        V_temp = np.zeros((self.K + 1, self.state))
        itr_number = 200
        for itr in range(itr_number):
            # Iterating over each state except the last one
            for s in range(self.state):
                for u in range(self.K + 1):
                    vt = 0
                    for s_prime in range(self.state):
                        vt += self.p[u, s, s_prime] * V_star[s_prime]

                    V_temp[u, s] = self.l[u, s] + dualcost_vector[u] + self.beta * vt

                V_star[s] = np.min(V_temp[:, s])
                pi_star[s] = np.argmin(V_temp[:, s])

        return V_star, pi_star


    def verify_indexability_numerical_method2(self, lamb_grid):
        length = len(lamb_grid)
        for i in range(length):
            for k in range(1, self.K+1):
                pi_grid = np.zeros((self.state, length))
                for j in range(length):
                    _, pi_grid[:, i] = self.value_iteration_homo_multiaction_2_hetero(k, lamb_grid[i], lamb_grid[j])

                # 检查是否没有满足indexability,如果有则输出k, lamb_grid[i]下的policy table
                for s in range(self.state):
                    for q in range(length-1):
                        if pi_grid[s, q] != k and pi_grid[s, q+1] == k:
                            return k, lamb_grid[i], pd.DataFrame(pi_grid)

        return -1, -1, pd.DataFrame(np.zeros((self.state, length)))


class HomoMultiActionAverageMDP(PerAgentMDP):
    def __init__(self, a, b, c, transition_tensor, cost_tensor):
        super().__init__(a, b, c)
        self.p = transition_tensor  # 2*state_number*state_number
        self.l = cost_tensor  # 2*state_number
        self.state = transition_tensor.shape[1]
        self.K = transition_tensor.shape[0] - 1  # 每种channel instance的限制数量
        self.f_star = np.ones(self.state)  # f_star[1] = 0
        self.gamma = 0
        self.pi_star = np.ones(self.state)

    def __str__(self):
        return f"HomoSingleActionDiscountMDP(a={self.a}, b={self.b}, c={self.c})"

    def value_iteration_homo_multiaction_average(self, lamb):
        # 使用的是relative value iteration
        V_tmp = np.zeros((self.K+1, self.state))
        itr_number = 1000

        for itr in range(itr_number):
            for s in range(self.state):
                for u in range(self.K+1):
                    vt = 0
                    for s_prime in range(self.state):
                        vt += self.p[u, s, s_prime] * self.f_star[s_prime]

                    V_tmp[u, s] = self.l[u, s] + lamb * u + vt

                self.f_star[s] = np.min(V_tmp[:, s]) - np.min(V_tmp[:, 1])
                self.pi_star[s] = np.argmin(V_tmp[:, s])
            self.gamma = np.min(V_tmp[:, 1])

        return self.gamma, self.f_star, self.pi_star

    def verify_indexability_numerical_method1(self, lamb_grid):   # 必要性条件
        length = len(lamb_grid)
        pi_grid = np.zeros((self.state, length))
        sign = -1

        for i in range(length):
            _, _, pi_grid[:, i] = self.value_iteration_homo_multiaction_average(lamb_grid[i])

        for s in range(self.state):
            for q in range(length - 1):
                if pi_grid[s, q] < pi_grid[s, q + 1]:
                    sign = 1

        return sign, pd.DataFrame(pi_grid)

    def verify_indexability_theoretical_method1(self, lamb_grid):   # 充分性条件
        return 0



    def value_iteration_homo_multiaction_2_hetero(self, k, lamb_1, lamb_2):
        dualcost_vector = np.ones(self.K + 1)
        f_star = np.zeros(self.state)
        pi_star = np.zeros(self.state)
        gamma = 0

        for i in range(self.K + 1):
            dualcost_vector[i] = i * lamb_1
        dualcost_vector[k] = lamb_2

        V_temp = np.zeros((self.K + 1, self.state))
        itr_number = 200
        for itr in range(itr_number):
            # Iterating over each state except the last one
            for s in range(self.state):
                for u in range(self.K + 1):
                    vt = 0
                    for s_prime in range(self.state):
                        vt += self.p[u, s, s_prime] * f_star[s_prime]

                    V_temp[u, s] = self.l[u, s] + dualcost_vector[u] + vt

                f_star[s] = np.min(V_temp[:, s]) - np.min(V_temp[:, 1])
                pi_star[s] = np.argmin(V_temp[:, s])
            gamma = np.min(V_temp[:, 1])

        return f_star, pi_star

    def verify_indexability_numerical_method2(self, lamb_grid):
        length = len(lamb_grid)
        for i in range(length):
            for k in range(1, self.K+1):
                pi_grid = np.zeros((self.state, length))
                for j in range(length):
                    _, pi_grid[:, i] = self.value_iteration_homo_multiaction_2_hetero(k, lamb_grid[i], lamb_grid[j])

                # 检查是否没有满足indexability,如果有则输出k, lamb_grid[i]下的policy table
                for s in range(self.state):
                    for q in range(length-1):
                        if pi_grid[s, q] != k and pi_grid[s, q+1] == k:
                            return k, lamb_grid[i], pd.DataFrame(pi_grid)

        return -1, -1, pd.DataFrame(np.zeros((self.state, length)))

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




def transition_prob_generator(K,S):
    tensor = np.random.rand(K, S, S)
    for i in range(K):
        tensor[i] = tensor[i] / tensor[i].sum(axis=1, keepdims=True)
    return tensor
def cost_generator(K,S):
    return np.random.rand(K, S)


beta = 0.99
K = 2
S = 3
transition_tensor = transition_prob_generator(K,S)
cost_tensor = cost_generator(K,S)


lamb_grid = np.arange(0, 1, 0.05)
# mdp1 = PerAgentMDP.factory_method(0, 0, 0, beta=beta, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
# result1 = mdp1.verify_indexability_numerical(lamb_grid)
# mdp2 = PerAgentMDP.factory_method(0, 0, 1, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
# result2 = mdp2.verify_indexability_numerical(lamb_grid)
# mdp3 = PerAgentMDP.factory_method(0, 1, 0, beta=beta, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
# result_31 = mdp3.verify_indexability_numerical_method1(lamb_grid)
# result_32 = mdp3.verify_indexability_numerical_method2(lamb_grid)
# mdp4 = PerAgentMDP.factory_method(0, 1, 1, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
# result_41 = mdp4.verify_indexability_numerical_method1(lamb_grid)
# result_42 = mdp4.verify_indexability_numerical_method2(lamb_grid)

# sign1, sign2 = -1, -1
times = 0
# while sign1 == -1 or sign2 != -1:   # -1意味着满足indexability
#     transition_tensor = transition_prob_generator(K, S)
#     cost_tensor = cost_generator(K, S)
#     mdp3 = PerAgentMDP.factory_method(0, 1, 0, beta=beta, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
#     sign1, frame_31 = mdp3.verify_indexability_numerical_method1(lamb_grid)
#     sign2, _, frame_32 = mdp3.verify_indexability_numerical_method2(lamb_grid)
#     times += 1

# while sign1 == -1 or sign2 != -1:   # -1意味着满足indexability
#    transition_tensor = transition_prob_generator(K, S)
#    cost_tensor = cost_generator(K, S)
#    mdp4 = PerAgentMDP.factory_method(0, 1, 1, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
#    sign1, frame_41 = mdp4.verify_indexability_numerical_method1(lamb_grid)
#    sign2, _, frame_42 = mdp4.verify_indexability_numerical_method2(lamb_grid)
#    times += 1
sign = -1
while sign == -1:
    print(times)
    transition_tensor = transition_prob_generator(K, S)
    cost_tensor = cost_generator(K, S)
    mdp2 = PerAgentMDP.factory_method(0, 0, 1, transition_tensor=transition_tensor, cost_tensor=cost_tensor)
    sign, frame_2 = mdp2.verify_indexability_numerical(lamb_grid)
    times += 1

print("Hello world")

