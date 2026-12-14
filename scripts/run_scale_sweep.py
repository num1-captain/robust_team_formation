# -*- coding: utf-8 -*-
"""
规模扫描主实验
==============

规模梯度 N = 1000 / 2000 / 3000 / 5000 / 10000
鲁棒系数 α = 0.1 … 1.0（十档）
算法：基础贪心、改进贪心、ALNS

不包含分支限界：它在 N ≥ 1000 时跑满时间也无法证明最优（见 README），
把它的超时结果混进规模曲线没有意义。分支限界的精确性另由
`verify_branch_bound.py` 在小规模上单独验证。

输出 results/scale_sweep.csv，供画图使用。

并行说明
--------
每个 (N, α, 种子) 是一个独立任务，用多进程并行。
Windows 下必须把 worker 放在模块顶层，且入口加 __main__ 保护。
"""

import csv
import os
import sys
import time
from multiprocessing import Pool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (SCALES, ALPHAS, ALNS_TIME, ALNS_ITER, ALNS_SEED,
                        build_instance)
from src.greedy import greedy_team
from src.greedy_robust import improved_greedy
from src.alns import alns_team

SEEDS = [1, 2, 3]
OUT_CSV = os.path.join(PROJECT_ROOT, "results", "scale_sweep.csv")


def run_one(job):
    """跑一个 (N, α, 种子) 的全部算法，返回若干行结果。"""
    n, alpha, seed = job
    inst = build_instance(n, alpha, seed)

    rows = []

    t0 = time.time()
    g = greedy_team(inst)
    rows.append(dict(N=n, alpha=alpha, seed=seed, algo="greedy",
                     covered=g.covered, score=g.score, cost=g.cost,
                     size=g.size, elapsed=time.time() - t0,
                     proved=False, task=len(inst.task)))

    t0 = time.time()
    im = improved_greedy(inst, base=g)
    rows.append(dict(N=n, alpha=alpha, seed=seed, algo="improved",
                     covered=im.covered, score=im.score, cost=im.cost,
                     size=im.size, elapsed=time.time() - t0,
                     proved=False, task=len(inst.task)))

    t0 = time.time()
    al = alns_team(inst, max_iter=ALNS_ITER,
                   time_limit=ALNS_TIME[n], seed=ALNS_SEED, init=im)
    rows.append(dict(N=n, alpha=alpha, seed=seed, algo="alns",
                     covered=al.covered, score=al.score, cost=al.cost,
                     size=al.size, elapsed=time.time() - t0,
                     proved=False, task=len(inst.task)))

    return rows


def main():
    jobs = [(n, a, s) for n in SCALES for a in ALPHAS for s in SEEDS]
    total = len(jobs)
    print(f"共 {total} 个任务（{len(SCALES)} 规模 × {len(ALPHAS)} α × "
          f"{len(SEEDS)} 种子）")

    t0 = time.time()
    all_rows = []
    finished = 0

    with Pool(processes=min(6, os.cpu_count() or 1)) as pool:
        for rows in pool.imap_unordered(run_one, jobs):
            all_rows.extend(rows)
            finished += 1
            if finished % 10 == 0 or finished == total:
                el = time.time() - t0
                eta = el / finished * (total - finished)
                print(f"  进度 {finished}/{total}　已用 {el:.0f}s　"
                      f"预计剩余 {eta:.0f}s", flush=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["N", "alpha", "seed", "algo",
                                          "covered", "score", "cost",
                                          "size", "elapsed", "proved",
                                          "task"])
        w.writeheader()
        all_rows.sort(key=lambda r: (r["N"], r["alpha"], r["seed"], r["algo"]))
        w.writerows(all_rows)

    print(f"\n完成，共 {len(all_rows)} 行，已写入 {OUT_CSV}")
    print(f"总耗时 {time.time() - t0:.0f}s")
    summary(all_rows)


def summary(rows):
    """按 (N, α) 求平均，打印一张便于肉眼检查的表。"""
    print()
    print("=" * 88)
    print("四算法 × 规模 × α　平均结果（3 个种子）")
    print("=" * 88)
    print(f"{'N':>6}{'alpha':>7}{'贪心':>8}{'改进':>8}{'ALNS':>8}"
          f"{'ALNS较贪心':>12}{'任务数':>8}")
    print("-" * 88)

    for n in SCALES:
        for a in ALPHAS:
            sel = [r for r in rows if r["N"] == n and abs(r["alpha"] - a) < 1e-9]
            if not sel:
                continue
            g = [r for r in sel if r["algo"] == "greedy"]
            im = [r for r in sel if r["algo"] == "improved"]
            al = [r for r in sel if r["algo"] == "alns"]
            k = len(g)

            mg = sum(r["covered"] for r in g) / k
            mi = sum(r["covered"] for r in im) / k
            ma = sum(r["covered"] for r in al) / k
            d = (ma - mg) / mg * 100 if mg else 0
            print(f"{n:>6}{a:>7.1f}{mg:>8.1f}{mi:>8.1f}{ma:>8.1f}"
                  f"{d:>11.1f}%{g[0]['task']:>8}")


if __name__ == "__main__":
    main()
