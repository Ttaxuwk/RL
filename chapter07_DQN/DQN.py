"""第7章 DQN：CartPole 上的深度 Q 网络

与教材代码的差异：改用 gymnasium 接口（reset/step 返回 5 元组）
"""
import collections
import random
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

FIGURE_DIR = Path(__file__).parent / "figure"
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "STHeiti"]
plt.rcParams["axes.unicode_minus"] = False


class ReplayBuffer:
    """固定容量的经验回放池，满了以后自动丢弃最旧的一条"""

    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done

    def size(self):
        return len(self.buffer)


class Qnet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class DQN:
    def __init__(self, state_dim, hidden_dim, action_dim, learning_rate,
                 gamma, epsilon, target_update, device):
        self.action_dim = action_dim
        self.q_net = Qnet(state_dim, hidden_dim, action_dim).to(device)
        self.target_q_net = Qnet(state_dim, hidden_dim, action_dim).to(device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update = target_update
        self.count = 0
        self.device = device

    def take_action(self, state):
        # epsilon-贪心：以 epsilon 概率随机探索
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        return self.q_net(state).argmax(dim=1).item()

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        # gather 的索引必须是 int64 且与 Q 值同维（[B, 1]）
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # 取出 batch 中每个样本实际动作对应的 Q 值
        q_values = self.q_net(states).gather(1, actions)
        # 目标网络评估下一状态的最大 Q 值，不参与梯度
        max_next_q_values = self.target_q_net(next_states).max(dim=1)[0].view(-1, 1)
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)

        dqn_loss = F.mse_loss(q_values, q_targets)
        self.optimizer.zero_grad()
        dqn_loss.backward()
        self.optimizer.step()

        # 硬更新：每隔 target_update 步把在线网络的参数整体复制给目标网络
        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.count += 1


def moving_average(a, window=10):
    return np.convolve(a, np.ones(window) / window, mode="valid")


def main():
    lr = 2e-3
    num_episodes = 500
    hidden_dim = 128
    gamma = 0.98
    epsilon = 0.01
    target_update = 10
    buffer_size = 10000
    minimal_size = 500
    batch_size = 64
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    env = gym.make("CartPole-v1")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    replay_buffer = ReplayBuffer(buffer_size)
    agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
                target_update, device)

    return_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):
                episode_return = 0
                state, _ = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    replay_buffer.add(state, action, reward, next_state, done)
                    state = next_state
                    episode_return += reward
                    # buffer 里数据足够多才开始训练
                    if replay_buffer.size() > minimal_size:
                        b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                        transition_dict = {
                            'states': b_s,
                            'actions': b_a,
                            'next_states': b_ns,
                            'rewards': b_r,
                            'dones': b_d,
                        }
                        agent.update(transition_dict)
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:
                    pbar.set_postfix({
                        'episode': '%d' % (num_episodes / 10 * i + i_episode + 1),
                        'return': '%.3f' % np.mean(return_list[-10:]),
                    })
                pbar.update(1)

    # 画图并保存
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    episodes_list = list(range(len(return_list)))
    ma = moving_average(return_list, 9)
    plt.figure(figsize=(8, 4.5))
    plt.plot(episodes_list, return_list, alpha=0.35, label="每回合回报")
    # 滑动平均比原始序列短 window-1 个点，x 轴要同步截断
    plt.plot(episodes_list[len(return_list) - len(ma):], ma, label="9 回合滑动平均")
    plt.xlabel("回合")
    plt.ylabel("回报")
    plt.title("DQN on CartPole-v1")
    plt.legend()
    out = FIGURE_DIR / "dqn_cartpole.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n图已保存: {out}")
    print(f"最后 10 回合平均回报: {np.mean(return_list[-10:]):.2f}")


if __name__ == "__main__":
    main()
