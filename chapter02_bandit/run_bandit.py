"""多臂老虎机实验入口：可选地运行一个或多个算法并绘图。

用法示例：
    python run_bandit.py --algos ucb
    python run_bandit.py --algos epsilon,decay
    python run_bandit.py --algos all --steps 5000
    python run_bandit.py --algos epsilon --eps 0.01,0.1,0.5 --filename sweep.png
"""
import argparse

import numpy as np

from bandit import (
    FIGURE_DIR,
    BernoulliBandit,
    DecayingEpsilonGreedy,
    EpsilonGreedy,
    ThompsonSampling,
    UCB,
    plot_results,
)

ALL_ALGOS = ["epsilon", "decay", "ucb", "ts"]


def parse_algo_arg(algos):
    if algos.strip() == "all":
        return ALL_ALGOS
    names = [name.strip() for name in algos.split(",") if name.strip()]
    unknown = [name for name in names if name not in ALL_ALGOS]
    if unknown:
        raise SystemExit(f"未知算法: {unknown}，可选: {ALL_ALGOS} 或 all")
    return names


def build_solvers(names, bandit, args):
    """按算法名构造 solver，返回 (solver, 图例名) 列表。"""
    solvers, labels = [], []
    for name in names:
        if name == "epsilon":
            # 允许 --eps 传入多个值，得到一组固定 epsilon 对照曲线
            for eps in args.eps_list:
                solvers.append(EpsilonGreedy(bandit, epsilon=eps))
                labels.append(f"epsilon={eps}")
        elif name == "decay":
            solvers.append(DecayingEpsilonGreedy(bandit))
            labels.append("DecayingEpsilonGreedy")
        elif name == "ucb":
            solvers.append(UCB(bandit, coef=args.coef))
            labels.append(f"UCB(coef={args.coef})")
        elif name == "ts":
            solvers.append(ThompsonSampling(bandit))
            labels.append("ThompsonSampling")
    return solvers, labels


def main():
    parser = argparse.ArgumentParser(description="多臂老虎机算法运行与绘图")
    parser.add_argument("--algos", default="ucb",
                        help="逗号分隔的算法名: epsilon,decay,ucb，或 all")
    parser.add_argument("--steps", type=int, default=5000, help="每个算法的运行步数")
    parser.add_argument("--eps", default="0.01",
                        help="epsilon-greedy 的 epsilon，可逗号分隔多个值")
    parser.add_argument("--coef", type=float, default=1.0, help="UCB 的探索系数")
    parser.add_argument("--seed", type=int, default=1, help="随机种子")
    parser.add_argument("--arms", type=int, default=10, help="老虎机臂数")
    parser.add_argument("--filename", default=None, help="图片文件名，默认按算法名生成")
    args = parser.parse_args()

    names = parse_algo_arg(args.algos)
    args.eps_list = [float(value) for value in args.eps.split(",")]

    np.random.seed(args.seed)
    bandit = BernoulliBandit(args.arms)
    print(f"{args.arms} 臂伯努利老虎机，最优臂={bandit.best_idx}，"
          f"p={bandit.best_prob:.4f}")

    solvers, labels = build_solvers(names, bandit, args)
    for solver, label in zip(solvers, labels):
        solver.run(args.steps)
        print(f"{label:24s} 累积懊悔 = {solver.regret:.4f}")

    filename = args.filename or ("regret_" + "_".join(names) + ".png")
    plot_results(solvers, labels, filename=filename)
    print(f"图片已保存: {FIGURE_DIR / filename}")


if __name__ == "__main__":
    main()
