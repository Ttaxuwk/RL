# 强化学习手写实现

按照《动手学强化学习》（https://hrl.boyuai.com/）的章节顺序，从零手写经典强化学习算法，并配套实验脚本与结果图。

## 目录结构

```
RL/
├── chapter02_bandit/       # 第 2 章 多臂老虎机
│   ├── bandit.py           # 环境与算法实现
│   ├── run_bandit.py       # 命令行实验入口
│   └── figure/             # 实验输出图
└── .gitignore
```

后续章节按 `chapter03_mdp/`、`chapter04_dp/` 继续添加。

## 环境

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

## 第 2 章：多臂老虎机

### 已实现

| 类 | 说明 |
|---|---|
| `BernoulliBandit` | K 臂伯努利老虎机，奖励 0/1 |
| `Solver` | 算法基类，负责计数与累积懊悔记录 |
| `EpsilonGreedy` | 固定 ε 的 ε-贪心，乐观初始化 `init_prob=1.0` |
| `DecayingEpsilonGreedy` | ε 按 `1/t` 反比例衰减 |
| `UCB` | 上置信界，`coef * sqrt(ln t / 2N)` |
| `ThompsonSampling` | Beta 后验采样，概率匹配 |

### 运行

```bash
cd chapter02_bandit

# 单个算法
python run_bandit.py --algos ucb

# 多个算法对比
python run_bandit.py --algos epsilon,decay,ucb,ts --filename compare_all.png

# epsilon 扫描
python run_bandit.py --algos epsilon --eps 0.01,0.1,0.5
```

可选参数：`--steps`、`--seed`、`--arms`、`--coef`、`--filename`。图片自动保存到 `figure/`。

### 实验结果（5000 步，10 臂）

| 算法 | 累积懊悔 |
|---|---|
| ε = 0.0001 | 5.89 |
| ε = 0.01 | 28.90 ~ 920.81（随种子大幅波动） |
| ε = 0.1 | 223.03 |
| ε = 0.25 | 530.56 |
| ε = 0.5 | 987.41 |
| DecayingEpsilonGreedy | 9.33 ~ 1622.18（随种子大幅波动） |
| UCB (coef=1) | 75.40 ~ 89.24 |
| ThompsonSampling | 65.96 ~ 69.66 |

### 观察结论

- 固定 ε 的累积懊悔近似**线性增长**，斜率随 ε 增大而增大。
- `1/t` 衰减 ε 探索总量仅约 `ln(T)`，头几步没试到最优臂就会永久卡住，**方差极大**。
- UCB 与 Thompson Sampling 都接近**次线性**，其中 TS 零超参数、实践中最省心。
- 单种子结果不足以比较算法，需多种子取均值。
