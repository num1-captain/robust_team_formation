# -*- coding: utf-8 -*-
"""
真实数据上的双算法对比实验
==========================

只比较两个算法（本实验的分工就是这两种）：

- `alns`         基础 ALNS
- `alns_improved` 改进 ALNS（候选集裁剪 + 自适应破坏规模 + 新增破坏算子 +
                  有界精修 + RRT 接受准则 + 停滞重启）

实验网格
--------
N   = 1000 / 2000 / 3000 / 4000 / 5000   （真实数据只有 5641 人，取到 5000）
α   = 0.1 … 1.0 十档
种子 = 1 … 5

公平性
------
- 两个算法拿**同一个初始解**（改进贪心），初始解只算一次；
- 两个算法给**同样的时间上限**（按规模递增）；
- 两个算法用同一个随机种子；
- 比较规则一致：先比满足技能数，再比成本。

输出
----
results/alns_real.csv
    每个 (N, α, 种子, 算法) 一行。

并行
----
Windows 下多进程要求 worker 在模块顶层，入口加 __main__ 保护。
"""

import csv
import os
import sys
import time
from multiprocessing import Pool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import ALPHAS, REAL_SCALES, REAL_TIME, REAL_SEEDS, build_real
from src.fill import fill
from src.alns import alns_team
from src.alns_improved import alns_improved

OUT_CSV = os.path.join(PROJECT_ROOT, "results", "alns_real.csv")
ALG_SEED = 7


def run_one(job):
    """跑一个 (N, α, 种子) 的两个算法。"""
    n, alpha, seed = job
    inst = build_real(n, alpha, seed)

    # 同一初始解，两个算法共用（公共层的 fill，不依赖任何一方自己的算法）
    t0 = time.time()
    init = fill(inst)
    t_init = time.time() - t0

    rows = []
    for name, fn in (("alns", alns_team), ("alns_improved", alns_improved)):
        t0 = time.time()
        sol = fn(inst, max_iter=10 ** 6, time_limit=REAL_TIME[n],
                 seed=ALG_SEED, init=init)
        if sol.over:
            print(f"[警告] {name} 超出成本预算 N={n} alpha={alpha} seed={seed} "
                  f"cost={sol.cost:.0f} B={inst.budget:.0f}", flush=True)
        rows.append(dict(
            N=n, alpha=alpha, seed=seed, algo=name,
            covered=sol.covered, score=sol.score, cost=sol.cost,
            size=sol.size, elapsed=time.time() - t0,
            iters=sol.steps, task=len(inst.task),
            h=inst.max_size, init_covered=init.covered, init_sec=t_init,
        ))
    return rows


def summary(rows):
    print()
    print("=" * 92)
    print("真实数据（DBLP 5641 人）　基础 ALNS vs 改进 ALNS（多种子平均）")
    print("=" * 92)
    print(f"{'N':>6}{'alpha':>7}{'|T|':>6}{'h':>5}{'基础':>9}{'改进':>9}"
          f"{'提升':>10}{'基础轮数':>10}{'改进轮数':>10}")
    print("-" * 92)

    for n in REAL_SCALES:
        for a in ALPHAS:
            sel = [r for r in rows if r["N"] == n and abs(r["alpha"] - a) < 1e-9]
            if not sel:
                continue
            b = [r for r in sel if r["algo"] == "alns"]
            im = [r for r in sel if r["algo"] == "alns_improved"]
            k = len(b)
            mb = sum(r["covered"] for r in b) / k
            mi = sum(r["covered"] for r in im) / k
            d = (mi - mb) / mb * 100 if mb else 0
            itb = sum(r["iters"] for r in b) / k
            iti = sum(r["iters"] for r in im) / k
            print(f"{n:>6}{a:>7.1f}{b[0]['task']:>6}{b[0]['h']:>5}"
                  f"{mb:>9.1f}{mi:>9.1f}{d:>9.1f}%{itb:>10.0f}{iti:>10.0f}")


def main():
    jobs = [(n, a, s) for n in REAL_SCALES for a in ALPHAS for s in REAL_SEEDS]
    total = len(jobs)
    print(f"共 {total} 个任务（{len(REAL_SCALES)} 规模 × {len(ALPHAS)} α × "
          f"{len(REAL_SEEDS)} 种子），每个任务跑 2 个算法")

    t0 = time.time()
    all_rows, finished = [], 0
    procs = min(8, os.cpu_count() or 1)

    with Pool(processes=procs) as pool:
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
                                          "covered", "score", "cost", "size",
                                          "elapsed", "iters", "task", "h",
                                          "init_covered", "init_sec"])
        w.writeheader()
        all_rows.sort(key=lambda r: (r["N"], r["alpha"], r["seed"], r["algo"]))
        w.writerows(all_rows)

    print(f"\n完成，共 {len(all_rows)} 行，已写入 {OUT_CSV}")
    print(f"总耗时 {time.time() - t0:.0f}s")
    summary(all_rows)


if __name__ == "__main__":
    main()

