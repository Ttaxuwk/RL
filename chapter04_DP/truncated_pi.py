"""截断策略迭代

策略迭代 = 评估到收敛 → 提升 → 重复
价值迭代 = 评估 1 轮   → 提升 → 重复（提升被折叠进 max 里）
截断策略迭代 = 评估 k 轮 → 提升 → 重复

观察 k 从 1 增大时，外层轮数如何下降、总评估轮数如何变化。
"""
import copy
from pathlib import Path

import matplotlib.pyplot as plt

from DP import CliffWalkingEnv, ValueIteration, print_agent

FIGURE_DIR = Path(__file__).parent / "figure"

# macOS 下让 matplotlib 能正常显示中文
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "STHeiti"]
plt.rcParams["axes.unicode_minus"] = False


class TruncatedPolicyIteration:
    def __init__(self, env, theta, gamma, max_sweeps=1):
        self.env = env
        self.v = [0.0] * (env.nrow * env.ncol)
        self.pi = [[0.25, 0.25, 0.25, 0.25] for _ in range(env.nrow * env.ncol)]
        self.theta = theta
        self.gamma = gamma
        self.max_sweeps = max_sweeps
        self.outer_rounds = 0    # 外层迭代轮数
        self.total_sweeps = 0    # 累计评估轮数

    def compute_qsa(self, s, a):
        qsa = 0
        for p, next_state, r, done in self.env.P[s][a]:
            qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
        return qsa

    def policy_evaluation_truncated(self):
        """固定只做 max_sweeps 轮，不判断是否收敛"""
        n = self.env.nrow * self.env.ncol
        for _ in range(self.max_sweeps):
            new_v = [0.0] * n
            for s in range(n):
                new_v[s] = sum(self.pi[s][a] * self.compute_qsa(s, a) for a in range(4))
            self.v = new_v
            self.total_sweeps += 1

    def policy_improvement(self):
        for s in range(self.env.nrow * self.env.ncol):
            qsa_list = [self.compute_qsa(s, a) for a in range(4)]
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]
        return self.pi

    def policy_iteration(self):
        while True:
            self.outer_rounds += 1
            self.policy_evaluation_truncated()
            old_pi = copy.deepcopy(self.pi)
            if self.policy_improvement() == old_pi:
                break
        return self.pi

    def evaluate_to_convergence(self):
        """把当前策略完整评估到收敛，用来检查策略的"真实"价值"""
        v_backup = copy.deepcopy(self.v)
        n = self.env.nrow * self.env.ncol
        sweeps = 0
        while True:
            max_diff = 0.0
            new_v = [0.0] * n
            for s in range(n):
                new_v[s] = sum(self.pi[s][a] * self.compute_qsa(s, a) for a in range(4))
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            self.v = new_v
            sweeps += 1
            if max_diff < self.theta:
                break
        v_true = copy.deepcopy(self.v)
        self.v = v_backup
        return v_true, sweeps


def run_experiment():
    env = CliffWalkingEnv()
    theta, gamma = 0.001, 0.9

    # 用价值迭代算出最优价值和最优策略作为基准
    vi = ValueIteration(env, theta, gamma)
    vi.value_iteration()
    v_opt = list(vi.v)
    pi_opt = copy.deepcopy(vi.pi)

    ks = [1, 2, 3, 5, 10, 20, 50, 100, 1000]
    rows = []
    print(f"{'k':>6} {'外层轮数':>10} {'累计评估轮数':>14} {'V(s0)':>9} {'完整评估V(s0)':>14} {'策略最优?':>10}")
    for k in ks:
        agent = TruncatedPolicyIteration(env, theta, gamma, max_sweeps=k)
        agent.policy_iteration()
        v_true, extra = agent.evaluate_to_convergence()
        same_pi = agent.pi == pi_opt
        rows.append((k, agent.outer_rounds, agent.total_sweeps, agent.v[0], v_true[0], extra, same_pi))
        print(f"{k:>6} {agent.outer_rounds:>10} {agent.total_sweeps:>14} "
              f"{agent.v[0]:>9.2f} {v_true[0]:>14.2f} {'是' if same_pi else '否':>10}")

    # 画图
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ks_plot = [r[0] for r in rows]
    ax1.plot(ks_plot, [r[1] for r in rows], "o-", label="外层迭代轮数", color="#2E86AB")
    ax1.set_xscale("log")
    ax1.set_xlabel("每次策略提升前的评估轮数 k (log)")
    ax1.set_ylabel("外层迭代轮数", color="#2E86AB")
    ax1.tick_params(axis="y", labelcolor="#2E86AB")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(ks_plot, [r[2] for r in rows], "s--", label="累计评估轮数", color="#C0392B")
    ax2.set_ylabel("累计评估轮数", color="#C0392B")
    ax2.tick_params(axis="y", labelcolor="#C0392B")

    plt.title("截断策略迭代：k 越大外层越少，但总评估量相当")
    fig.tight_layout()
    out = FIGURE_DIR / "truncated_policy_iteration.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n图已保存: {out}")

    # 展示 k=1 与 k=1000 的结果差异
    print("\n=== k=1（等价于价值迭代）===")
    a1 = TruncatedPolicyIteration(env, theta, gamma, max_sweeps=1)
    a1.policy_iteration()
    print_agent(a1, ["^", "v", "<", ">"], list(range(37, 47)), [47])

    print("\n=== k=1000（等价于策略迭代）===")
    a2 = TruncatedPolicyIteration(env, theta, gamma, max_sweeps=1000)
    a2.policy_iteration()
    print_agent(a2, ["^", "v", "<", ">"], list(range(37, 47)), [47])


if __name__ == "__main__":
    run_experiment()
