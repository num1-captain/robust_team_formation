# -*- coding: utf-8 -*-
"""
数据生成器自检
==============

检查生成的实例是否真的呈现“幂律重尾”的技能分布，
以及在不同 N 下生成耗时是否可接受。

对比 s = 0（均匀，模拟 OR-Library 那类合成实例）与 s = 1.0（重尾）。
若两者分布没有明显区别，说明生成器没有把异质性造出来，
后续算法对比必然又变成“四条线重合”。
"""

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.generator import generate_instance, describe


def main():
    print("=== 技能分布对比：均匀 vs 重尾（N=1000, M=500, avg_skills=20）===")
    print(f"{'zipf_s':>8}{'耗时':>9}{'holder_min':>12}{'p50':>7}"
          f"{'p90':>7}{'max':>8}{'零持有技能':>12}{'任务最小持有':>14}")
    print("-" * 80)

    for s in (0.0, 0.5, 1.0, 1.3):
        t0 = time.time()
        inst = generate_instance(f"syn_s{s}", n=1000, m=500, zipf_s=s,
                                 avg_skills=20, task_size=20, seed=42)
        el = time.time() - t0
        d = describe(inst)
        print(f"{s:>8.1f}{el:>8.2f}s{d['holder_min']:>12}{d['holder_p50']:>7}"
              f"{d['holder_p90']:>7}{d['holder_max']:>8}"
              f"{d['zero_holder_skills']:>12}{d['task_min_holders']:>14}")

    print("\n=== 规模扫描（zipf_s=1.0, M=N/2, avg_skills=20）===")
    print(f"{'N':>7}{'M':>7}{'生成耗时':>11}{'平均技能数':>12}"
          f"{'holder_max':>12}{'零持有':>8}")
    print("-" * 60)
    for n in (1000, 2000, 3000, 5000, 10000):
        t0 = time.time()
        inst = generate_instance(f"syn_n{n}", n=n, m=n // 2, zipf_s=1.0,
                                 avg_skills=20, task_size=20, seed=7)
        el = time.time() - t0
        d = describe(inst)
        print(f"{n:>7}{n//2:>7}{el:>10.2f}s{d['avg_skills']:>12.1f}"
              f"{d['holder_max']:>12}{d['zero_holder_skills']:>8}")

    print("\n=== 极端重尾下的可行性压力测试（s=1.5）===")
    inst = generate_instance("syn_extreme", n=1000, m=500, zipf_s=1.5,
                             avg_skills=20, task_size=20, seed=11)
    d = describe(inst)
    print(d)
    print(f"基础版本可行：{inst.is_feasible()}（α=0 时全部技能只需 1 人）")


if __name__ == "__main__":
    main()
