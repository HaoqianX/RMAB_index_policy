import numpy as np

def generate_random_MDP(num_states):
    """
    per-agent MDP
    action a in {0,1}
    """
    r0 = np.random.rand(num_states)          # passive reward in [0,1]
    r1 = np.random.rand(num_states)          # active reward in [0,1]

    P0 = np.random.rand(num_states, num_states)
    P1 = np.random.rand(num_states, num_states)
    P0 /= P0.sum(axis=1, keepdims=True)
    P1 /= P1.sum(axis=1, keepdims=True)

    return r0, r1, P0, P1

def relative_value_iteration(
    c0, c1, P0, P1,
    lam,
    tol=1e-6,
    max_iter=10_000,
    ref_state=0
):
    """
    Relative Value Iteration for average-cost MDP with subsidy lambda.

    Action 0 (passive): cost = c0[s] - lam
    Action 1 (active):  cost = c1[s]

    Returns:
        h : relative value (bias), normalized so that h[ref_state] = 0
    """
    n = len(c0)
    h = np.zeros(n)

    for _ in range(max_iter):
        h_new = np.zeros(n)

        # ----- Bellman update (unnormalized) -----
        Q = np.zeros(n)
        for s in range(n):
            q0 = c0[s] - lam + P0[s] @ h   # passive
            q1 = c1[s] + P1[s] @ h         # active
            Q[s] = min(q0, q1)

        # ----- normalization (reference state) -----
        ref_val = Q[ref_state]
        h_new = Q - ref_val

        # ----- convergence check -----
        if np.max(np.abs(h_new - h)) < tol:
            return h_new

        h = h_new

    raise RuntimeError("Relative value iteration did not converge")

def action_advantage_at_state(s, c0, c1, P0, P1, h, lam):
    """
    Advantage = Q0 - Q1
    >0 : passive better
    <0 : active better
    """
    q0 = c0[s] - lam + P0[s] @ h
    q1 = c1[s] + P1[s] @ h
    return q0 - q1



def whittle_index_interval(
    s,
    c0, c1, P0, P1,
    lam_low,
    lam_high,
    eps=1e-4,
    rvi_tol=1e-6
):
    """
    Try to find index interval for state s.

    Returns:
        (lam_l, lam_h, status)

    status:
        "bracketed"   : index in (lam_l, lam_h)
        "always_active"
        "always_passive"
    """
    h_low = relative_value_iteration(c0, c1, P0, P1, lam_low, tol=rvi_tol)
    adv_low = action_advantage_at_state(s, c0, c1, P0, P1, h_low, lam_low)

    h_high = relative_value_iteration(c0, c1, P0, P1, lam_high, tol=rvi_tol)
    adv_high = action_advantage_at_state(s, c0, c1, P0, P1, h_high, lam_high)

    # ---------- classification ----------
    if adv_low < 0 and adv_high < 0:
        return lam_low, lam_high, "always_active"

    if adv_low > 0 and adv_high > 0:
        return lam_low, lam_high, "always_passive"

    # ---------- bisection ----------
    while lam_high - lam_low > eps:
        lam_mid = 0.5 * (lam_low + lam_high)
        h_mid = relative_value_iteration(c0, c1, P0, P1, lam_mid, tol=rvi_tol)
        adv_mid = action_advantage_at_state(s, c0, c1, P0, P1, h_mid, lam_mid)

        if adv_mid > 0:
            lam_high = lam_mid
        else:
            lam_low = lam_mid

    return lam_low, lam_high, "bracketed"



def average_cost_of_policy(r0, r1, P0, P1, active_states):
    """
    给定一个 deterministic policy（哪些 state active）
    计算 long-run average cost
    """
    n = len(r0)
    P = np.zeros((n, n))
    r = np.zeros(n)

    for s in range(n):
        if s in active_states:
            P[s] = P1[s]
            r[s] = r1[s]
        else:
            P[s] = P0[s]
            r[s] = r0[s]

    # 求平稳分布
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1))
    d = np.real(eigvecs[:, idx])
    d = d / d.sum()

    return float(np.dot(d, r))


def find_counterexample(
    num_states_min=3,
    num_states_max=10,
    epsilon_index=1e-4,
    cost_gap_threshold=1e-2,
    lam_low=0.0,
    lam_high=10.0
):
    while True:
        num_states = np.random.randint(num_states_min, num_states_max + 1)
        c0, c1, P0, P1 = generate_random_MDP(num_states)

        # ---------- 计算每个 state 的 index 区间 ----------
        W_interval = []
        W_hat = np.zeros(num_states)

        for s in range(num_states):
            lam_l, lam_u = whittle_index_interval(
                s,
                c0, c1, P0, P1,
                lam_low=lam_low,
                lam_high=lam_high,
                eps=epsilon_index
            )
            W_interval.append((lam_l, lam_u))
            W_hat[s] = 0.5 * (lam_l + lam_u)   # 区间中点

        # ---------- 搜索 index 几乎不可区分的 pair ----------
        for i in range(num_states):
            for j in range(i + 1, num_states):
                if abs(W_hat[i] - W_hat[j]) <= epsilon_index:

                    avg_i = average_cost_of_policy(
                        c0, c1, P0, P1, active_states=[i]
                    )
                    avg_j = average_cost_of_policy(
                        c0, c1, P0, P1, active_states=[j]
                    )

                    gap = abs(avg_i - avg_j)

                    if gap >= cost_gap_threshold:
                        print("====== 找到反例 ======")
                        print(f"num_states = {num_states}")
                        print(f"states = {i}, {j}")
                        print(f"W_interval[i] = {W_interval[i]}")
                        print(f"W_interval[j] = {W_interval[j]}")
                        print(f"W_hat[i], W_hat[j] = {W_hat[i]:.6f}, {W_hat[j]:.6f}")
                        print(f"avg_cost(i active) = {avg_i:.6f}")
                        print(f"avg_cost(j active) = {avg_j:.6f}")
                        print(f"gap = {gap:.6f}")
                        return

find_counterexample()


