# -*- coding: utf-8 -*-
"""
改进贪心消融实验
================

回答一个问题：改进贪心的收益到底是哪一步带来的？

四个变体：

- **基础**：纯贪心
- **删冗+补齐**：腾出名额再补人，但不做替换
- **仅替换**：只做 1-opt 替换
- **完整**：三步都做

为什么“仅删冗”不单列：删冗本身会让得分下降（人变少了），
必须配合补齐才是一个成立的算法，所以按“删冗+补齐”作为一组。

评价用得分（满足技能数），参数扫描 α = 0.1 … 1.0。
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import ALPHAS, build_instance
from src.greedy import greedy_team
from src.greedy_robust import improved_greedy

SEEDS = [1, 2, 3]
N = 1000


def main():
    probe = build_instance(N, 0.5)
    print(f"N = {N}（候选人 {probe.n}，技能池 {probe.m}，"
          f"任务技能 {len(probe.task)}，人数预算 {probe.max_size}）")
    print(f"种子 {SEEDS}")
    print("=" * 94)
    print(f"{'alpha':>7}{'基础':>8}{'删冗+补齐':>11}{'仅替换':>9}"
          f"{'完整':>8}{'完整较基础':>13}")
    print("-" * 94)

    tot = dict(base=0.0, pf=0.0, sw=0.0, full=0.0)
    win = 0
    total = 0

    for a in ALPHAS:
        acc = dict(base=0.0, pf=0.0, sw=0.0, full=0.0)
        k = len(SEEDS)

        for seed in SEEDS:
            inst = build_instance(N, a, seed)

            base = greedy_team(inst)
            pf = improved_greedy(inst, base=base, use_swap=False)
            sw = improved_greedy(inst, base=base, use_prune=False,
                                 use_fill=False, use_swap=True)
            full = improved_greedy(inst, base=base)

            acc["base"] += base.covered
            acc["pf"] += pf.covered
            acc["sw"] += sw.covered
            acc["full"] += full.covered

            total += 1
            if full.covered > base.covered:
                win += 1

        b = acc["base"] / k
        print(f"{a:>7.1f}{b:>8.1f}{acc['pf']/k:>11.1f}"
              f"{acc['sw']/k:>9.1f}{acc['full']/k:>8.1f}"
              f"{(acc['full']/k - b)/b*100:>12.1f}%")

        for key in tot:
            tot[key] += acc[key]

    n_cases = len(ALPHAS)
    print("-" * 94)
    sb, spf, ssw, sf = (tot[k] / (n_cases * len(SEEDS))
                        for k in ("base", "pf", "sw", "full"))
    print(f"平均满足技能数：基础 {sb:.2f}　删冗+补齐 {spf:.2f}　"
          f"仅替换 {ssw:.2f}　完整 {sf:.2f}")
    print(f"完整 vs 基础：{(sf - sb) / sb * 100:+.1f}%　"
          f"完整严格胜出的算例 {win}/{total}")
    print()
    print("解读方法：")
    print("　· 每步的贡献看它相对基础的增量；增量为 0 说明这一步在该数据上无效")
    print("　· 若「完整」明显高于「删冗+补齐」和「仅替换」，说明两者互补")
    print("　· 若某一步增量为负，说明它有害，报告里应如实说明而不是隐去")


if __name__ == "__main__":
    main()
