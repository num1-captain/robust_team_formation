# -*- coding: utf-8 -*-
"""
分支限界正确性验证与近似比统计
==============================

两个实验：

1. **正确性**：在极小规模上暴力枚举全部 2^N 个候选人子集，
   与分支限界的最优值逐一对比。必须完全一致，否则说明剪枝把最优解剪掉了。

2. **近似比**：在中小规模上，用分支限界求出的最优值作分母，
   算基础贪心、改进贪心各自的实测近似比（成本 / 最优成本）。
"""

import itertools
import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.generator import generate_instance
from src.instance import apply_alpha
from src.greedy import greedy_team
from src.greedy_robust import greedy_robust_team
from src.branch_bound import solve_branch_bound


def brute_force(inst):
    """枚举全部子集，返回 (最优成本, 最优团队)。仅用于极小规模校验。"""
    n = inst.n
    req = {k: inst.req.get(k, 1) for k in inst.task}
    task_set = set(inst.task)

    best = math.inf
    best_team = []

    # 每个人对任务的技能贡献，预先算好
    contrib = [set(inst.skills[i]) & task_set for i in range(n)]

    for mask in range(1, 1 << n):
        cost = 0.0
        for i in range(n):
            if mask >> i & 1:
                cost += inst.cost[i]
                if cost >= best:
                    break
        if cost >= best:
            continue

        cov = {k: 0 for k in inst.task}
        for i in range(n):
            if mask >> i & 1:
                for k in contrib[i]:
                    cov[k] += 1
        if all(cov[k] >= req[k] for k in inst.task):
            best = cost
            best_team = [i for i in range(n) if mask >> i & 1]

    return best, best_team


def test_correctness():
    print("=" * 78)
    print("实验一　分支限界 vs 暴力枚举（必须完全一致）")
    print("=" * 78)
    print(f"{'实例':<22}{'alpha':>6}{'N':>5}{'暴力最优':>12}"
          f"{'分支限界':>12}{'节点数':>8}{'结果':>8}")
    print("-" * 78)

    ok_all = True
    for seed in [1, 2, 3]:
        inst = generate_instance(f"tiny_{seed}", n=13, m=16, zipf_s=0.8,
                                 avg_skills=4, task_size=7, task_mode="mixed",
                                 seed=seed)
        for a in [0.0, 0.5, 1.0]:
            apply_alpha(inst, a)
            bf_cost, _ = brute_force(inst)
            bb = solve_branch_bound(inst, time_limit=60)

            same = abs(bf_cost - bb.cost) < 1e-6
            ok_all &= same
            print(f"{inst.name:<22}{a:>6.1f}{inst.n:>5}"
                  f"{bf_cost:>12.1f}{bb.cost:>12.1f}"
                  f"{bb.nodes:>8}{'✓ 一致' if same else '✗ 不一致':>8}")

    print("-" * 78)
    print("结论：" + ("全部一致，分支限界未丢失最优解"
                     if ok_all else "存在不一致，需要检查剪枝逻辑"))
    return ok_all


def test_approx_ratio():
    print()
    print("=" * 78)
    print("实验二　实测近似比（成本 / 最优成本，越接近 1 越好）")
    print("=" * 78)
    print(f"{'N':>6}{'alpha':>7}{'最优':>11}{'基础贪心':>11}{'比值':>8}"
          f"{'改进贪心':>11}{'比值':>8}{'最优性':>8}")
    print("-" * 78)

    ratios = {"base": [], "imp": []}

    for n in [30, 40, 50]:
        for a in [0.0, 0.5, 1.0]:
            worst_gap = 0.0
            best_cost_sum = 0.0
            base_sum = 0.0
            imp_sum = 0.0
            all_opt = True

            for seed in [1, 2, 3]:
                inst = generate_instance(f"s{n}_s{seed}", n=n, m=40,
                                         zipf_s=1.0, avg_skills=10,
                                         task_size=12, task_mode="mixed",
                                         seed=seed)
                apply_alpha(inst, a)

                bb = solve_branch_bound(inst, time_limit=120)
                b = greedy_team(inst)
                f = greedy_robust_team(inst)

                all_opt &= bb.proved_optimal
                best_cost_sum += bb.cost
                base_sum += b.cost
                imp_sum += f.cost

                ratios["base"].append(b.cost / bb.cost)
                ratios["imp"].append(f.cost / bb.cost)

            opt = best_cost_sum / 3
            bs = base_sum / 3
            fs = imp_sum / 3
            print(f"{n:>6}{a:>7.1f}{opt:>11.1f}{bs:>11.1f}{bs/opt:>8.3f}"
                  f"{fs:>11.1f}{fs/opt:>8.3f}"
                  f"{'最优' if all_opt else '未证明':>8}")

    print("-" * 78)
    print(f"基础贪心平均近似比 {sum(ratios['base'])/len(ratios['base']):.4f}　"
          f"最大 {max(ratios['base']):.4f}")
    print(f"改进贪心平均近似比 {sum(ratios['imp'])/len(ratios['imp']):.4f}　"
          f"最大 {max(ratios['imp']):.4f}")


def test_scaling():
    """分支限界的适用边界。

    分两段看：
    (a) 小规模：能否证明最优，节点数多少；
    (b) 标准配置 N=1000：限时 30 秒还能不能收敛，与贪心比如何。

    单个实例的节点数波动很大——若根节点下界恰好等于贪心解，
    一次比较就结束（1 个节点）；若卡在某种权衡结构上，则百万节点出不来。
    所以小规模部分报“3 个种子里证明最优的个数”。
    """
    print()
    print("=" * 78)
    print("实验三(a)　小规模精确性（每档 3 个种子，time_limit = 15s）")
    print("=" * 78)
    print(f"{'N':>6}{'证明最优':>10}{'中位节点数':>14}{'中位耗时(s)':>13}")
    print("-" * 78)

    for n in [20, 50, 100, 150]:
        ok = 0
        nodes_l, time_l = [], []
        for seed in [1, 2, 3]:
            inst = generate_instance(f"scale_{n}_{seed}", n=n, m=60,
                                     zipf_s=1.0, avg_skills=12,
                                     task_size=12, task_mode="mixed",
                                     seed=seed)
            apply_alpha(inst, 1.0)
            bb = solve_branch_bound(inst, time_limit=15)
            if bb.proved_optimal and not bb.timed_out:
                ok += 1
            nodes_l.append(bb.nodes)
            time_l.append(bb.elapsed)

        print(f"{n:>6}{ok:>7}/3{sorted(nodes_l)[1]:>14,}"
              f"{sorted(time_l)[1]:>13.2f}")

    print()
    print("=" * 78)
    print("实验三(b)　标准配置 N=1000 下的表现（time_limit = 30s）")
    print("=" * 78)
    print(f"{'alpha':>7}{'基础贪心':>12}{'改进贪心':>12}{'分支限界':>12}"
          f"{'较贪心':>9}{'节点数':>12}{'耗时':>9}{'状态':>8}")
    print("-" * 78)

    for a in [0.5, 1.0]:
        inst = generate_instance("std_1000", n=1000, m=500, zipf_s=1.0,
                                 avg_skills=20, task_size=20,
                                 task_mode="mixed", seed=1)
        apply_alpha(inst, a)

        b = greedy_team(inst)
        f = greedy_robust_team(inst)
        bb = solve_branch_bound(inst, time_limit=30)

        delta = (bb.cost - f.cost) / f.cost * 100
        state = "超时" if bb.timed_out else (
            "证明最优" if bb.proved_optimal else "未证明")
        print(f"{a:>7.1f}{b.cost:>12.1f}{f.cost:>12.1f}{bb.cost:>12.1f}"
              f"{delta:>8.1f}%{bb.nodes:>12,}{bb.elapsed:>8.1f}s"
              f"{state:>8}")


if __name__ == "__main__":
    ok = test_correctness()
    test_approx_ratio()
    test_scaling()
    sys.exit(0 if ok else 1)
