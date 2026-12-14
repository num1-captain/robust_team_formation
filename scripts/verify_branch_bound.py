# -*- coding: utf-8 -*-
"""
分支限界正确性校验 + 实测近似比
===============================

两个实验：

1. **正确性**：极小规模上暴力枚举全部候选人组合，与分支限界的最优解逐一对比。
   得分和成本都必须一致——分支限界一旦剪错，返回的就是错误的"最优"，
   后面所有近似比都会跟着失真。

2. **近似比**：中小规模下用分支限界的最优值作分母，
   算基础贪心、改进贪心、ALNS 的成本 / 最优成本。
   得分（满足技能数）必须完全相等，比的是"花的钱"。
"""

import itertools
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.generator import generate_instance
from src.instance import apply_alpha, evaluate
from src.greedy import greedy_team
from src.greedy_robust import improved_greedy
from src.branch_bound import solve_branch_bound
from src.alns import alns_team


def brute_force(inst):
    """枚举所有不超过 h 人的组合，返回得分最高、同分成本最低的解。"""
    best = None
    n, h = inst.n, inst.max_size or inst.n
    for r in range(0, min(h, n) + 1):
        for comb in itertools.combinations(range(n), r):
            s = evaluate(inst, list(comb))
            if best is None:
                best = s
            elif (s.score > best.score + 1e-9
                  or (abs(s.score - best.score) <= 1e-9
                      and s.cost < best.cost - 1e-6)):
                best = s
    return best


def test_correctness():
    print("=" * 88)
    print("实验一　分支限界 vs 暴力枚举（得分与成本都必须一致）")
    print("=" * 88)
    print(f"{'实例':<16}{'alpha':>6}{'N':>4}{'h':>4}"
          f"{'穷举得分':>10}{'B&B得分':>10}{'穷举成本':>11}"
          f"{'B&B成本':>11}{'耗时':>8}{'结果':>8}")
    print("-" * 88)

    ok = True
    for seed in [1, 2, 3]:
        for a in [0.0, 0.5, 1.0]:
            inst = generate_instance(f"tiny{seed}", n=15, m=20, zipf_s=0.9,
                                     avg_skills=6, task_size=8,
                                     task_mode="medium", seed=seed)
            apply_alpha(inst, a)
            inst.max_size = 5

            bf = brute_force(inst)
            bb = solve_branch_bound(inst, time_limit=60)

            same = (abs(bf.score - bb.score) < 1e-6
                    and abs(bf.cost - bb.cost) < 1e-6)
            ok &= same
            print(f"{inst.name:<16}{a:>6.1f}{inst.n:>4}{inst.max_size:>4}"
                  f"{bf.covered:>10}{bb.covered:>10}"
                  f"{bf.cost:>11.1f}{bb.cost:>11.1f}{bb.elapsed:>7.2f}s"
                  f"{'✓ 一致' if same else '✗ 不一致':>8}")

    print("-" * 88)
    print("结论：" + ("全部一致，分支限界未丢失最优解"
                     if ok else "存在不一致，需检查剪枝逻辑"))
    return ok


def test_approx():
    print()
    print("=" * 96)
    print("实验二　算法质量：以分支限界最优得分为基准")
    print("=" * 96)
    print("主指标是得分达成率（算法得分 / 最优得分）——目标是「尽可能多满足技能」，")
    print("得分差得远，方案就没有可比性；成本只在得分相同时才有意义。")
    print("-" * 96)
    print(f"{'N':>5}{'alpha':>7}{'最优得分':>9}{'贪心':>7}{'达成率':>8}"
          f"{'改进':>7}{'达成率':>8}{'ALNS':>7}{'达成率':>8}"
          f"{'最优已证明':>11}")
    print("-" * 96)

    rates = {"greedy": [], "improved": [], "alns": []}
    cost_same = {"greedy": [], "improved": [], "alns": []}
    proved_all = True

    for n, m, ts, h in [(24, 36, 10, 5), (28, 40, 11, 5), (32, 44, 12, 6)]:
        for a in [0.0, 0.5, 1.0]:
            agg = dict(opt=0.0, g=0.0, im=0.0, al=0.0)
            c_opt = c_g = c_im = c_al = 0.0
            k = 3

            for seed in [1, 2, 3]:
                inst = generate_instance(f"ap{n}_{seed}", n=n, m=m,
                                         zipf_s=1.0, avg_skills=12,
                                         task_size=ts, task_mode="medium",
                                         seed=seed)
                apply_alpha(inst, a)
                inst.max_size = h

                bb = solve_branch_bound(inst, time_limit=120)
                g = greedy_team(inst)
                im = improved_greedy(inst)
                a2 = alns_team(inst, max_iter=400, time_limit=25, seed=7)

                agg["opt"] += bb.score
                agg["g"] += g.score
                agg["im"] += im.score
                agg["al"] += a2.score

                c_opt += bb.cost
                c_g += g.cost
                c_im += im.cost
                c_al += a2.cost

                proved_all &= bb.proved
                # 成本只在同一个得分下才可比
                if abs(g.score - bb.score) < 1e-9:
                    cost_same["greedy"].append(g.cost / bb.cost)
                if abs(im.score - bb.score) < 1e-9:
                    cost_same["improved"].append(im.cost / bb.cost)
                if abs(a2.score - bb.score) < 1e-9:
                    cost_same["alns"].append(a2.cost / bb.cost)

            opt = agg["opt"]
            print(f"{n:>5}{a:>7.1f}{opt/k:>9.1f}"
                  f"{agg['g']/k:>7.1f}{agg['g']/opt:>8.3f}"
                  f"{agg['im']/k:>7.1f}{agg['im']/opt:>8.3f}"
                  f"{agg['al']/k:>7.1f}{agg['al']/opt:>8.3f}"
                  f"{'是' if proved_all else '否':>11}")

            rates["greedy"].append(agg["g"] / opt)
            rates["improved"].append(agg["im"] / opt)
            rates["alns"].append(agg["al"] / opt)

    print("-" * 96)
    for key, name in [("greedy", "基础贪心"), ("improved", "改进贪心"),
                      ("alns", "ALNS")]:
        r = rates[key]
        print(f"{name}平均得分达成率 {sum(r)/len(r):.3f}　最低 {min(r):.3f}")
    print()
    print("得分相同时的成本比（越低越省，1.0 即与最优同价）：")
    for key, name in [("greedy", "基础贪心"), ("improved", "改进贪心"),
                      ("alns", "ALNS")]:
        cs = cost_same[key]
        if cs:
            print(f"　{name}：平均 {sum(cs)/len(cs):.3f}　"
                  f"样本 {len(cs)} 个　最高 {max(cs):.3f}")
        else:
            print(f"　{name}：没有得分与最优相同的算例")

    print()
    print("注：得分达成率低于 1 表示该算法满足的技能明显少于最优，"
          "这是比成本更根本的差距")
    print("　　分支限界是否全部证明最优：" + ("是" if proved_all else "否"))


if __name__ == "__main__":
    ok = test_correctness()
    test_approx()
    sys.exit(0 if ok else 1)
