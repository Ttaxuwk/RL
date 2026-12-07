import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from tqdm import tqdm  # tqdm是显示循环进度条的库

"""第5章 时序差分：悬崖漫步上的 Sarsa、n 步 Sarsa 与 Q-learning

Sarsa（统一版）：n=1 退化为标准 Sarsa，n>1 为 n 步 Sarsa（延迟更新）；
Q-learning：     与 Sarsa 仅自举项不同——max_a Q(s',a) 替代 Q(s',a')，
                 因此收敛到贝尔曼最优方程 Q*，是 off-policy 的。
"""


FIGURE_DIR = Path(__file__).parent / "figure"


class CliffWalkingEnv:
    """4 行 12 列的悬崖漫步环境，右下角是终点，左下角一行是悬崖"""

    def __init__(self, ncol, nrow):
        self.nrow = nrow
        self.ncol = ncol
        self.x = 0  # 记录当前智能体位置的横坐标
        self.y = self.nrow - 1  # 记录当前智能体位置的纵坐标

    def step(self, action):  # 外部调用这个函数来改变当前位置
        # 4种动作, change[0]:上, change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        self.x = min(self.ncol - 1, max(0, self.x + change[action][0]))
        self.y = min(self.nrow - 1, max(0, self.y + change[action][1]))
        next_state = self.y * self.ncol + self.x
        reward = -1
        done = False
        if self.y == self.nrow - 1 and self.x > 0:  # 下一个位置在悬崖或者目标
            done = True
            if self.x != self.ncol - 1:
                reward = -100
        return next_state, reward, done

    def reset(self):  # 回归初始状态,坐标轴原点在左上角
        self.x = 0
        self.y = self.nrow - 1
        return self.y * self.ncol + self.x


class Sarsa:
    """统一的 n 步 Sarsa：n=1 等价于标准 Sarsa，n>1 为 n 步 Sarsa"""

    def __init__(self, ncol, nrow, epsilon, alpha, gamma, n=1, n_action=4):
        self.n = n
        self.n_action = n_action
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 形状 (状态数, 动作数)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        # n 步缓存：滑动窗口，保存最近 (state, action, reward)
        self.state_list = []
        self.action_list = []
        self.reward_list = []

    def take_action(self, state):
        """epsilon-greedy 采样动作"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_action)
        return np.argmax(self.Q_table[state])

    def best_action(self, state):
        """打印策略用：并列最优动作均标 1"""
        Q_max = np.max(self.Q_table[state])
        return [1 if self.Q_table[state][i] == Q_max else 0
                for i in range(self.n_action)]

    def update(self, s0, a0, r, s1, a1, done):
        """每个环境步调用一次；缓存凑满 n 步时，回写最早的那个 (s, a)"""
        self.state_list.append(s0)
        self.action_list.append(a0)
        self.reward_list.append(r)
        if len(self.state_list) == self.n:
            bootstrap = 0 if done else self.Q_table[s1, a1]  # 终止态无自举
            self._update_oldest(bootstrap)
            # 只有更新发生时才弹出最早的一格（滑动窗口）；
            # 若无条件弹出，缓存永远攒不满 n 步，n>1 时将不发生任何更新
            self.state_list.pop(0)
            self.action_list.pop(0)
            self.reward_list.pop(0)

    def flush(self):
        """episode 结束后清空缓存：剩余转移的自举项为零（已到终止态）"""
        while self.state_list:
            self._update_oldest(0)
            self.state_list.pop(0)
            self.action_list.pop(0)
            self.reward_list.pop(0)

    def _update_oldest(self, bootstrap):
        """G = r_0 + γr_1 + ... + γ^(n-1) r_(n-1) + γ^n·bootstrap，更新最早的 (s,a)"""
        G = bootstrap
        for r in reversed(self.reward_list):
            G = self.gamma * G + r
        s0, a0 = self.state_list[0], self.action_list[0]
        self.Q_table[s0, a0] += self.alpha * (G - self.Q_table[s0, a0])

def run_td(env, agent, num_episodes=500):
    """在悬崖漫步上运行 TD 控制算法（Sarsa 与 Q-learning 共用），返回每条序列的（未折扣）回报"""
    return_list = []
    for i in range(10):  # 显示10个进度条
        with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
                episode_return = 0
                state = env.reset()
                action = agent.take_action(state)
                done = False
                while not done:
                    next_state, reward, done = env.step(action)
                    next_action = agent.take_action(next_state)
                    episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                    agent.update(state, action, reward, next_state, next_action, done)
                    state, action = next_state, next_action
                agent.flush()  # 清空 n 步缓存中剩余的转移
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                    pbar.set_postfix({
                        'episode':
                        '%d' % (num_episodes / 10 * i + i_episode + 1),
                        'return':
                        '%.3f' % np.mean(return_list[-10:])
                    })
                pbar.update(1)
    return return_list

#Q-learning算法，注意到这里需要使用的是bellman最优方程
class QLearning:
    """ Q-learning算法 """
    def __init__(self, ncol, nrow, epsilon, alpha, gamma, n_action=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 初始化Q(s,a)表格
        self.n_action = n_action  # 动作个数
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略中的参数

    def take_action(self, state):  #选取下一步的操作
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def best_action(self, state):  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_action)]
        for i in range(self.n_action):
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, s0, a0, r, s1, a1=None, done=None):
        # 与 Sarsa 唯一的实质区别：自举项取 max 而不是实际执行的 a1。
        # a1 / done 不参与更新——Q-learning 评估的是贪心策略，
        # 与"实际接下来走了哪步"无关，这就是它 off-policy 的根源。
        # 本环境中终止态 Q 恒为 0，无需 done 判断
        td_error = r + self.gamma * self.Q_table[s1].max() - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error

    def flush(self):
        """Q-learning 每步立即更新，没有缓存需要清理（仅为与 Sarsa 共用训练循环）"""
        pass

def moving_average(data, window=10):
    return [np.mean(data[max(0, i - window + 1): i + 1]) for i in range(len(data))]


def print_policy(agent, title):
    """打印贪心策略网格：悬崖行 37~46 用 ****，终点 47 用 EEEE"""
    action_meaning = ["^", "v", "<", ">"]  # 0上 1下 2左 3右
    print(f"\n{title} 学到的贪心策略：")
    for i in range(4):
        for j in range(12):
            s = i * 12 + j
            if i == 3 and 0 < j < 11:
                print("****", end=" ")
            elif i == 3 and j == 11:
                print("EEEE", end=" ")
            else:
                a = agent.best_action(s)
                print("".join(action_meaning[k] if a[k] else "o" for k in range(4)), end=" ")
        print()


if __name__ == "__main__":
    ncol, nrow = 12, 4
    env = CliffWalkingEnv(ncol, nrow)
    epsilon, alpha, gamma = 0.1, 0.1, 0.9
    num_episodes = 500

    agents = {
        "Sarsa (n=1)": Sarsa(ncol, nrow, epsilon, alpha, gamma, n=1),
        "Q-learning": QLearning(ncol, nrow, epsilon, alpha, gamma),
    }

    plt.figure(figsize=(8, 5))
    for name, agent in agents.items():
        np.random.seed(0)  # 同一随机流起步
        return_list = run_td(env, agent, num_episodes)
        episodes = list(range(len(return_list)))
        plt.plot(episodes, return_list, alpha=0.25)  # 原始回报
        plt.plot(episodes, moving_average(return_list, 10), label=name)
        print(f"{name} 最后50回合平均回报: {np.mean(return_list[-50:]):.1f}")
        print_policy(agent, name)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('Sarsa vs Q-learning on Cliff Walking')
    plt.legend()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURE_DIR / "sarsa_qlearning_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
