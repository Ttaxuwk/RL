"""对比教材公式（理论值）vs 代码估计（采样值）

教材定义: ρ = (1-γ) Σ_t γ^t · P_t^π(s) · π(a|s)
代码估计: ρ̂ = (1-γ) Σ_t γ^t · O_t / N_t   ← 条件概率版

P_t^π(s) 用矩阵幂直接算,这是理论值.
"""
import numpy as np
import sys
sys.path.insert(0, ".")
from MDP import S, A, P_mdp, Pi_1, Pi_2, sample, GAMMA

# ============================================================
# 1. 从字典 P_mdp 和策略字典构造 P^π 矩阵 (n x n)
#    P^π[i][j] = Σ_a π(a|s_i) · P(s_i, a, s_j)
# ============================================================
def build_transition_matrix(P_dict, Pi, states, actions):
    """构造策略诱导的状态转移矩阵 P^π"""
    n = len(states)
    idx = {s: i for i, s in enumerate(states)}
    P_pi = np.zeros((n, n))
    for s in states:
        i = idx[s]
        for a in actions:
            pi_s_a = Pi.get(f"{s}-{a}", 0)
            if pi_s_a == 0:
                continue
            for s_next in states:
                p = P_dict.get(f"{s}-{a}-{s_next}", 0)
                P_pi[i, idx[s_next]] += pi_s_a * p
    return P_pi


# ============================================================
# 2. 理论公式: P_t^π(s) = e_i^T · (P^π)^t, e_i 是初始状态分布
#    这里初始状态在 s1~s4 均匀,所以初始分布 p0 = [0.25, 0.25, 0.25, 0.25, 0]
#    ρ = (1-γ) Σ_t γ^t · (p0 · (P^π)^t)[s] · π(a|s)
# ============================================================
def occupancy_theoretical(P_pi, pi_dict, states, initial_dist, s_target, a_target, gamma, max_t=200):
    """用矩阵幂计算理论 occupancy"""
    idx = {s: i for i, s in enumerate(states)}
    i_s = idx[s_target]
    pi_a_given_s = pi_dict.get(f"{s_target}-{a_target}", 0)

    rho = 0.0
    p = initial_dist.copy()  # p 是行向量,表示当前时刻各状态概率
    for t in range(max_t):
        # P_t^π(s) 就是 p 在 s 处的值
        rho += gamma ** t * p[i_s] * pi_a_given_s
        # 推进到下一时刻
        p = p @ P_pi
        # 终止态 s5 是吸收态, p[i_s5] 之后会越来越大,其他状态越来越小
        # 当 p 在目标状态 s4 上的概率接近 0 时就可以停
        if p[i_s] < 1e-10 and t > 50:
            break
    return (1 - gamma) * rho


# ============================================================
# 3. 代码里的估计器(条件概率版)
# ============================================================
def occupancy_code(episodes, s, a, timestep_max, gamma):
    total_times = np.zeros(timestep_max)
    occur_times = np.zeros(timestep_max)
    for episode in episodes:
        for t, (s_t, a_t, _, _) in enumerate(episode):
            total_times[t] += 1
            if s_t == s and a_t == a:
                occur_times[t] += 1
    rho = 0.0
    for t in range(timestep_max):
        if total_times[t]:
            rho += gamma ** t * occur_times[t] / total_times[t]
    return (1 - gamma) * rho


def occupancy_code_joint(episodes, s, a, timestep_max, gamma):
    """分子/分母固定为总轨迹数 N,对应理论联合概率 P(s_t=s,a_t=a)"""
    N = len(episodes)
    occur_times = np.zeros(timestep_max)
    for episode in episodes:
        for t, (s_t, a_t, _, _) in enumerate(episode):
            if s_t == s and a_t == a:
                occur_times[t] += 1
    rho = 0.0
    for t in range(timestep_max):
        rho += gamma ** t * occur_times[t] / N
    return (1 - gamma) * rho


if __name__ == "__main__":
    np.random.seed(0)
    timestep_max = 1000
    N_ep = 1000

    # 初始状态分布: s1~s4 均匀 (sample 里的 np.random.randint(len(S)-1))
    initial_dist = np.array([0.25, 0.25, 0.25, 0.25, 0.0])

    s_target, a_target = "s4", "概率前往"

    print("=" * 70)
    print("对比教材定义 vs 代码估计")
    print("教材定义: ρ = (1-γ) Σ_t γ^t · P_t^π(s) · π(a|s)")
    print(f"目标: ({s_target}, {a_target})")
    print(f"π(a|s) = Pi['{s_target}-{a_target}']")
    print()

    for pi_name, pi_dict in [("Pi_1", Pi_1), ("Pi_2", Pi_2)]:
        P_pi = build_transition_matrix(P_mdp, pi_dict, S, A)

        # 理论值
        rho_theory = occupancy_theoretical(
            P_pi, pi_dict, S, initial_dist, s_target, a_target, GAMMA
        )

        # 采样估计
        episodes = sample((S, A, P_mdp, {}, GAMMA), pi_dict, timestep_max, N_ep)
        # sample 函数的 R 参数不用,传空字典即可
        rho_code = occupancy_code(episodes, s_target, a_target, timestep_max, GAMMA)
        rho_joint = occupancy_code_joint(episodes, s_target, a_target, timestep_max, GAMMA)

        print(f"{pi_name}:")
        print(f"  理论值 (教材公式,矩阵幂)          = {rho_theory:.4f}")
        print(f"  代码值 (条件概率 O_t/N_t)         = {rho_code:.4f}")
        print(f"  代码值 (联合概率 O_t/N)           = {rho_joint:.4f}")
        print(f"  相对误差 (条件概率版 vs 理论)      = {abs(rho_code-rho_theory)/rho_theory*100:.2f}%")
        print(f"  相对误差 (联合概率版 vs 理论)      = {abs(rho_joint-rho_theory)/rho_theory*100:.2f}%")
        print()

    # 看 P_t^π(s4) 随 t 衰减,解释为什么差别大
    print("P_t^π(s4) 随 t 衰减 (Pi_1):")
    P_pi_1 = build_transition_matrix(P_mdp, Pi_1, S, A)
    p = initial_dist.copy()
    for t in [0, 1, 2, 3, 5, 10, 20]:
        print(f"  t={t:3d}: P_t(s4) = {p[3]:.4f},  P_t(s5) = {p[4]:.4f}")
        p = p @ P_pi_1
