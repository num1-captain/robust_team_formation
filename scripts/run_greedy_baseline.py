# -*- coding: utf-8 -*-
"""
基础贪心 + 传统做法对比
=======================

目的：
1. 验证 α = 0 时两种做法完全一致（此时鲁棒需求退化为普通团队形成）；
2. 观察 α 增大时，“不考虑鲁棒”的传统团队缺口如何扩散——
   这是“为什么需要鲁棒算法”的直接证据；
3. 观察鲁棒贪心的成本随 α 上升的幅度，即“容错的价格”。
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.generator import generate_instance, describe
from src.instance import apply_alpha, evaluate_team
from src.greedy import greedy_team, naive_team


def main():
    N, M = 1000, 500
    inst = generate_instance("syn_n1000", n=N, m=M, zipf_s=1.0,
                             avg_skills=20, task_size=20,
                             task_mode="mixed", seed=42)
    print("实例结构：", describe(inst))
    print()

    print(f"{'alpha':>6}{'需求总数':>9}{'关键技能':>9}"
          f"{'传统-成本':>11}{'传统-人数':>10}{'传统-缺口':>10}"
          f"{'鲁棒-成本':>11}{'鲁棒-人数':>10}{'成本增幅':>10}")
    print("-" * 88)

    base_cost = None
    for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        apply_alpha(inst, a)

        nv = naive_team(inst)
        rb = greedy_team(inst)

        # naive 的可行性按真实 req 判定
        ev = evaluate_team(inst, nv.team)
        gap_cnt = len(ev["shortage"])

        if base_cost is None:
            base_cost = rb.cost
        inc = (rb.cost - base_cost) / base_cost * 100 if base_cost else 0.0

        crit = len(inst.critical_skills(a))
        print(f"{a:>6.1f}{inst.total_req:>9}{crit:>9}"
              f"{nv.cost:>11.0f}{nv.size:>10}{gap_cnt:>10}"
              f"{rb.cost:>11.0f}{rb.size:>10}{inc:>9.1f}%")

    print("-" * 88)
    print("说明：传统-缺口 = 传统团队在真实鲁棒要求下仍未满足的技能个数")
    print("      成本增幅 = 鲁棒贪心成本相对 alpha=0 时的涨幅")

    # α=0 一致性检查
    apply_alpha(inst, 0.0)
    a0_naive = naive_team(inst)
    a0_rob = greedy_team(inst)
    same = (a0_naive.team == a0_rob.team and abs(a0_naive.cost - a0_rob.cost) < 1e-9)
    print(f"\nα=0 时两种做法是否一致：{'是' if same else '否'}"
          f"（传统 {a0_naive.cost:.0f} / 鲁棒 {a0_rob.cost:.0f}）")


if __name__ == "__main__":
    main()
