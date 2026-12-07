import copy
import numpy as np
import gymnasium
"""第4章 动态规划：悬崖漫步上的策略迭代"""


class CliffWalkingEnv:
    """4 行 12 列的悬崖漫步环境，右下角是终点，左下角一行是悬崖"""

    def __init__(self, ncol=12, nrow=4):
        self.ncol = ncol
        self.nrow = nrow
        self.P = self.createP()  # 转移函数，P[state][action] = [(prob, next_state, reward, done), ...]

    def createP(self):
        P = [[[] for _ in range(4)] for _ in range(self.nrow * self.ncol)]
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]  # 上 下 左 右
        for i in range(self.nrow):
            for j in range(self.ncol):
                for a in range(4):
                    # 悬崖上的格子无论怎么走都停在原地，且视为终止
                    if i == self.nrow - 1 and j > 0:
                        P[i * self.ncol + j][a] = [(1, i * self.ncol + j, 0, True)]
                        continue
                    next_x = min(self.ncol - 1, max(0, j + change[a][0]))
                    next_y = min(self.nrow - 1, max(0, i + change[a][1]))
                    next_state = next_y * self.ncol + next_x
                    reward = -1
                    done = False
                    if next_y == self.nrow - 1 and next_x > 0:
                        done = True
                        if next_x != self.ncol - 1:
                            reward = -100
                    P[i * self.ncol + j][a] = [(1, next_state, reward, done)]
        return P

class PolicyIteration:
    def __init__(self, env, theta, gamma):
        self.env = env
        self.v = [0] * (self.env.nrow * self.env.ncol)
        self.pi = [[0.25, 0.25, 0.25, 0.25] for _ in range(self.env.nrow * self.env.ncol)]
        self.theta = theta
        self.gamma = gamma

    def compute_qsa(self, s, a):
        """给定状态动作，按贝尔曼期望方程算 Q(s,a)"""
        qsa = 0
        for p, next_state, r, done in self.env.P[s][a]:
            qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
        return qsa

    def policy_evaluation(self):
        cnt = 1
        while True:
            max_diff = 0
            new_v = [0] * (self.env.nrow * self.env.ncol)
            for s in range(self.env.nrow * self.env.ncol):
                qsa_list = []
                for a in range(4):
                    qsa_list.append(self.pi[s][a] * self.compute_qsa(s, a))
                #key step:这里我们运用了加权平均数，这代表我们积累的是期望
                new_v[s] = sum(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            # 整轮算完再同步替换，否则就是异步更新
            self.v = new_v
            if max_diff < self.theta:
                break
            cnt += 1
        print(f"策略评估迭代 {cnt} 轮后收敛")

    def policy_improvement(self):
        for s in range(self.env.nrow * self.env.ncol):
            qsa_list = [self.compute_qsa(s, a) for a in range(4)]
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)
            # 并列最优的动作均分概率
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]
        print("策略提升完成")
        return self.pi

    def policy_iteration(self):
        round_ = 0
        while True:
            round_ += 1
            print(f"----- 第 {round_} 轮策略迭代 -----")
            self.policy_evaluation()
            old_pi = copy.deepcopy(self.pi)
            new_pi = self.policy_improvement()
            if old_pi == new_pi:
                break


def print_agent(agent, action_meaning, disaster=None, end=None):
    disaster = disaster or []
    end = end or []
    ncol, nrow = agent.env.ncol, agent.env.nrow

    print("状态价值：")
    for i in range(nrow):
        for j in range(ncol):
            print(f"{agent.v[i * ncol + j]:>7.2f}", end=" ")
        print()

    print("策略：")
    for i in range(nrow):
        for j in range(ncol):
            state = i * ncol + j
            if state in disaster:
                print("****", end=" ")
            elif state in end:
                print("EEEE", end=" ")
            else:
                a = agent.pi[state]
                pi_str = ""
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else "o"
                print(pi_str, end=" ")
        print()

class ValueIteration:
    """价值迭代算法"""
    def __init__(self, env, theta, gamma):
        self.env = env
        self.v = [0] * self.env.ncol * self.env.nrow
        self.theta = theta
        self.gamma = gamma
        self.pi = [None for i in range(self.env.ncol * self.env.nrow)]

    def value_iteration(self):
        cnt = 0
        while 1:
            max_diff = 0
            new_v = [0] * self.env.ncol * self.env.nrow
            for s in range(self.env.ncol * self.env.nrow):
                qsa_list = []
                for a in range(4):
                    qsa = 0
                    for res in self.env.P[s][a]:
                        p, next_state, r, done = res
                        qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
                    qsa_list.append(qsa)
                new_v[s] = max(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            self.v = new_v
            if max_diff < self.theta: break
            cnt += 1
        print(f"价值迭代一共进行{cnt}轮")
        self.get_policy()

    def get_policy(self):
        for s in range(self.env.ncol * self.env.nrow):
            qsa_list = []
            for a in range(4):
                qsa = 0
                for res in self.env.P[s][a]:
                    p, next_state, r, done = res
                    qsa += p * (r + self.gamma * self.v[next_state] *(1 - done))
                qsa_list.append(qsa)
            #key step:这里我们用的是最大值，对应贝尔曼最优方程
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]


if __name__ == "__main__":
    # ===== 1. 自定义悬崖漫步：价值迭代 =====
    env = CliffWalkingEnv()
    action_meaning = ["^", "v", "<", ">"]
    theta = 0.001
    gamma = 0.9
    agent = ValueIteration(env, theta, gamma)
    agent.value_iteration()
    # 最后一行的状态编号：37~47，其中 37~46 是悬崖，47 是终点
    print_agent(agent, action_meaning, list(range(37, 47)), [47])

    # ===== 2. 教材 4.3：gymnasium 冰湖 + 策略迭代 =====
    # gymnasium 1.0 起包装层不再转发属性，必须先 unwrapped 才能拿到 P
    fl = gymnasium.make("FrozenLake-v1").unwrapped
    holes, ends = set(), set()
    for s in fl.P:
        for a in fl.P[s]:
            for p, s_next, r, terminated in fl.P[s][a]:
                if r > 0:                                  # 奖励>0 只会指向终点 G
                    ends.add(s_next)
                elif terminated and s_next not in ends:    # 其余 terminated → 洞 H
                    holes.add(s_next)

    # gymnasium 冰湖的动作编号: 0左 1下 2右 3上，与自定义悬崖漫步不同
    fl_action_meaning = ["<", "v", ">", "^"]
    fl_agent = PolicyIteration(fl, theta, gamma)
    fl_agent.policy_iteration()
    print_agent(fl_agent, fl_action_meaning, holes, ends)
