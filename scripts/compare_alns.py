# -*- coding: utf-8 -*-
"""
ALNS 效果验证
=============

实验一：小规模上以分支限界最优值为基准，看 ALNS 能否达到最优
实验二：标准规模 N=1000 上，看 ALNS 能否超过改进贪心
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.generator import generate_instance
from src.instance import apply_alpha
from src.greedy import greedy_team
from src.greedy_robust import greedy_robust_team
from src.branch_bound import solve_branch_bound
from src.alns import alns_team


def test_small():
    print("=" * 76)
    print("实验一　小规模：ALNS vs 分支限界最优")
    print("=" * 76)
    print(f"{'N':>5}{'alpha':>7}{'最优':>10}{'改进贪心':>11}{'比值':>8}"
          f"{'ALNS':>10}{'比值':>8}{'达到最优':>9}")
    print("-" * 76)

    hit = 0
    total = 0

    for n in [30, 40, 50]:
        for a in [0.0, 0.5, 1.0]:
            for seed in [1, 2]:
                inst = generate_instance(f"t{n}_{seed}", n=n, m=40, zipf_s=1.0,
                                         avg_skills=10, task_size=12,
                                         task_mode="mixed", seed=seed)
                apply_alpha(inst, a)

                bb = solve_branch_bound(inst, time_limit=60)
                f = greedy_robust_team(inst)
                al = alns_team(inst, max_iter=150, time_limit=20, seed=seed)

                total += 1
                if al.cost <= bb.cost + 1e-6:
                    hit += 1

                print(f"{n:>5}{a:>7.1f}{bb.cost:>10.1f}{f.cost:>11.1f}"
                      f"{f.cost/bb.cost:>8.3f}{al.cost:>10.1f}"
                      f"{al.cost/bb.cost:>8.3f}"
                      f"{'✓' if al.cost <= bb.cost + 1e-6 else '×':>9}")

    print("-" * 76)
    print(f"ALNS 达到最优的实例：{hit}/{total}")


def test_large():
    print()
    print("=" * 76)
    print("实验二　标准规模 N=1000：ALNS vs 贪心族")
    print("=" * 76)
    print(f"{'alpha':>7}{'基础贪心':>12}{'改进贪心':>12}{'ALNS':>12}"
          f"{'较改进':>9}{'耗时':>9}{'达到最优下界':>13}")
    print("-" * 76)

    for a in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        inst = generate_instance("std", n=1000, m=500, zipf_s=1.0,
                                 avg_skills=20, task_size=20,
                                 task_mode="mixed", seed=42)
        apply_alpha(inst, a)

        b = greedy_team(inst)
        f = greedy_robust_team(inst)
        al = alns_team(inst, max_iter=250, time_limit=40, seed=7)

        d = (al.cost - f.cost) / f.cost * 100
        # 下界用分支限界的根节点界
        bb = solve_branch_bound(inst, time_limit=0.01)
        lb = bb.lower_bound if bb.lower_bound < float("inf") else float("nan")
        gap = (al.cost - lb) / lb * 100 if lb == lb else float("nan")

        print(f"{a:>7.1f}{b.cost:>12.0f}{f.cost:>12.0f}{al.cost:>12.0f}"
              f"{d:>8.1f}%{al.elapsed:>8.1f}s{gap:>12.1f}%")


if __name__ == "__main__":
    test_small()
    test_large()
