# -*- coding: utf-8 -*-
"""
改进贪心 vs 基础贪心（多样本统计 + 消融）
==========================================

单实例结果受随机性影响大，这里对多个随机种子取平均。

消融两个后处理步骤：
    use_prune    删冗
    use_replace  局部替换
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.generator import generate_instance
from src.instance import apply_alpha
from src.greedy import greedy_team
from src.greedy_robust import greedy_robust_team

ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SEEDS = [1, 2, 3, 4, 5]

CFG = dict(n=1000, m=500, zipf_s=1.0, avg_skills=20,
           task_size=20, task_mode="mixed")


def main():
    print(f"配置：{CFG}　种子：{SEEDS}")
    print(f"{'alpha':>6}{'基础':>10}{'改进':>10}{'降幅':>8}"
          f"{'仅删冗':>10}{'仅替换':>10}{'无后处理':>10}{'胜出率':>8}")
    print("-" * 82)

    agg = {a: {"base": 0.0, "full": 0.0, "pru": 0.0,
               "rep": 0.0, "none": 0.0, "win": 0} for a in ALPHAS}

    for seed in SEEDS:
        inst = generate_instance(f"syn_{seed}", seed=seed, **CFG)
        for a in ALPHAS:
            apply_alpha(inst, a)
            b = greedy_team(inst)
            f = greedy_robust_team(inst)
            p = greedy_robust_team(inst, use_replace=False)
            r = greedy_robust_team(inst, use_prune=False)
            n0 = greedy_robust_team(inst, use_prune=False, use_replace=False)

            g = agg[a]
            g["base"] += b.cost
            g["full"] += f.cost
            g["pru"] += p.cost
            g["rep"] += r.cost
            g["none"] += n0.cost
            if f.cost < b.cost - 1e-6:
                g["win"] += 1

    k = len(SEEDS)
    tb = tf = 0.0
    for a in ALPHAS:
        g = agg[a]
        base, full = g["base"] / k, g["full"] / k
        imp = (full - base) / base * 100 if base else 0.0
        tb += base
        tf += full
        print(f"{a:>6.1f}{base:>10.0f}{full:>10.0f}{imp:>7.1f}%"
              f"{g['pru']/k:>10.0f}{g['rep']/k:>10.0f}{g['none']/k:>10.0f}"
              f"{g['win']/k*100:>7.0f}%")

    print("-" * 82)
    print(f"合计平均成本：基础 {tb:.0f} → 改进 {tf:.0f}　"
          f"降幅 {(tf-tb)/tb*100:.1f}%")
    print("注：“无后处理”应等于基础贪心，用于确认两者构造逻辑一致")


if __name__ == "__main__":
    main()
