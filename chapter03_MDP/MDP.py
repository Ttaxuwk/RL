"""第3章 马尔可夫决策过程

三部分:
1. MRP: 折扣回报、贝尔曼方程闭式解
2. MDP: 轨迹采样、蒙特卡洛估计状态价值
3. 占用度量: 按时刻统计状态-动作分布,再做折扣加权
"""
import numpy as np

GAMMA = 0.5

# ============================================================
# 1. MRP: 转移矩阵 + 奖励向量
#    变量加 _mrp 后缀,避免与下面 MDP 的字典转移函数重名
# ============================================================
P_mrp = np.array([
    [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.6, 0.0, 0.4],
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.7],
    [0.0, 0.2, 0.3, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
])
R_mrp = [-1, -2, -2, 10, 1, 0]


def compute_return(chain, rewards, gamma):
    """有限轨迹的折扣回报,从后往前递推 G = r + gamma * G
    chain 使用 1-based 状态编号,与教材示例一致"""
    G = 0
    for i in reversed(range(len(chain))):
        G = gamma * G + rewards[chain[i] - 1]
    return G


def bellman_closed_form(P, rewards, gamma):
    """V = (I - gamma * P)^{-1} R,用 solve 比 inv 更稳定"""
    n = P.shape[0]
    R = np.asarray(rewards, dtype=float).reshape(n, 1)
    return np.linalg.solve(np.eye(n) - gamma * P, R)


# ============================================================
# 2. MDP: 状态、动作、转移函数、奖励函数
#    这里的 P 是字典,key 为 "状态-动作-下一状态",不再是矩阵
# ============================================================
S = ["s1", "s2", "s3", "s4", "s5"]
A = ["保持s1", "前往s1", "前往s2", "前往s3", "前往s4", "前往s5", "概率前往"]

P_mdp = {
    "s1-保持s1-s1": 1.0,
    "s1-前往s2-s2": 1.0,
    "s2-前往s1-s1": 1.0,
    "s2-前往s3-s3": 1.0,
    "s3-前往s4-s4": 1.0,
    "s3-前往s5-s5": 1.0,
    "s4-前往s5-s5": 1.0,
    "s4-概率前往-s2": 0.2,
    "s4-概率前往-s3": 0.4,
    "s4-概率前往-s4": 0.4,
}
R_mdp = {
    "s1-保持s1": -1,
    "s1-前往s2": 0,
    "s2-前往s1": -1,
    "s2-前往s3": -2,
    "s3-前往s4": -2,
    "s3-前往s5": 0,
    "s4-前往s5": 10,
    "s4-概率前往": 1,
}

MDP = (S, A, P_mdp, R_mdp, GAMMA)

# 两个待比较的策略
Pi_1 = {
    "s1-保持s1": 0.5, "s1-前往s2": 0.5,
    "s2-前往s1": 0.5, "s2-前往s3": 0.5,
    "s3-前往s4": 0.5, "s3-前往s5": 0.5,
    "s4-前往s5": 0.5, "s4-概率前往": 0.5,
}
Pi_2 = {
    "s1-保持s1": 0.6, "s1-前往s2": 0.4,
    "s2-前往s1": 0.3, "s2-前往s3": 0.7,
    "s3-前往s4": 0.5, "s3-前往s5": 0.5,
    "s4-前往s5": 0.1, "s4-概率前往": 0.9,
}


def join(str1, str2):
    """用 '-' 连接,作为 P_mdp / R_mdp 的 key"""
    return str1 + '-' + str2


def sample(MDP, Pi, timestep_max, number):
    """按策略 Pi 采样 number 条轨迹,每条最长 timestep_max 步,到达 s5 终止"""
    S, A, P, R, gamma = MDP
    episodes = []
    for _ in range(number):
        episode = []
        timestep = 0
        s = S[np.random.randint(len(S) - 1)]  # 初始状态在 s1~s4 中均匀随机
        while s != "s5" and timestep < timestep_max:
            timestep += 1
            # 按策略概率抽动作:累积概率超过随机数即命中
            rand, temp = np.random.rand(), 0
            for a_opt in A:
                temp += Pi.get(join(s, a_opt), 0)
                if temp > rand:
                    a = a_opt
                    r = R.get(join(s, a), 0)
                    break
            # 按转移概率抽下一状态
            rand, temp = np.random.rand(), 0
            for s_opt in S:
                temp += P.get(join(join(s, a), s_opt), 0)
                if temp > rand:
                    s_next = s_opt
                    break
            episode.append((s, a, r, s_next))
            s = s_next
        episodes.append(episode)
    return episodes


def mc_value(episodes, V, N, gamma):
    """每次访问蒙特卡洛:从后往前算 G,再用增量平均更新 V"""
    for episode in episodes:
        G = 0
        for i in range(len(episode) - 1, -1, -1):
            (s, a, r, s_next) = episode[i]
            G = r + gamma * G
            N[s] += 1
            V[s] += (G - V[s]) / N[s]


# ============================================================
# 3. 占用度量
#    rho(s,a) = (1 - gamma) * sum_t gamma^t * P(s_t=s, a_t=a)
# ============================================================
def occupancy(episodes, s, a, timestep_max, gamma):
    """用采样估计 (s, a) 的占用度量

    total_times[t]: 所有轨迹里第 t 步仍有记录的条数,作为分母
                    (轨迹长短不一,短轨迹在后期时刻没有数据)
    occur_times[t]: 其中第 t 步恰好处于 (s, a) 的条数,作为分子
    两者相除得到时刻 t 的经验分布,再按 gamma^t 加权求和
    """
    rho = 0.0
    total_times = np.zeros(timestep_max)
    occur_times = np.zeros(timestep_max)

    for episode in episodes:
        for t, (s_t, a_t, _, _) in enumerate(episode):
            total_times[t] += 1
            if s_t == s and a_t == a:
                occur_times[t] += 1

    # 注意:求和必须在所有 episode 统计完之后做
    for t in range(timestep_max):
        if total_times[t]:
            rho += gamma ** t * occur_times[t] / total_times[t]
    return (1 - gamma) * rho


if __name__ == "__main__":
    np.random.seed(0)

    print("=== 1. MRP ===")
    chain = [1, 2, 3, 6]
    print("折扣回报:", compute_return(chain, R_mrp, GAMMA))
    print("贝尔曼闭式解 V:", bellman_closed_form(P_mrp, R_mrp, GAMMA).ravel())

    print("\n=== 2. 采样与蒙特卡洛 ===")
    episodes = sample(MDP, Pi_1, 20, 5)
    print("第一条序列:", episodes[0])
    episodes = sample(MDP, Pi_1, 20, 1000)
    V = {s: 0.0 for s in S}
    N = {s: 0 for s in S}
    mc_value(episodes, V, N, GAMMA)
    print("MC 状态价值:", {k: round(v, 4) for k, v in V.items()})

    print("\n=== 3. 占用度量 ===")
    timestep_max = 1000
    episodes_1 = sample(MDP, Pi_1, timestep_max, 1000)
    episodes_2 = sample(MDP, Pi_2, timestep_max, 1000)
    rho_1 = occupancy(episodes_1, "s4", "概率前往", timestep_max, GAMMA)
    rho_2 = occupancy(episodes_2, "s4", "概率前往", timestep_max, GAMMA)
    print(f"Pi_1 的 rho(s4, 概率前往) = {rho_1:.4f}")
    print(f"Pi_2 的 rho(s4, 概率前往) = {rho_2:.4f}")
