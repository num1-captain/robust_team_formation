# -*- coding: utf-8 -*-
"""
消融实验：拆解改进版 ALNS 各改动的独立贡献
==========================================

目的
----
改进版相对基础版有四处改动，但「整体提升 10%」不能说明每处的贡献。
本实验逐个关掉某处改动，看结果掉多少——掉得多说明这处是主力，
掉了没影响说明这处其实没起作用（报告里必须如实写）。

变体
----
- `base`        基础 ALNS（src/alns.py），作为对照基线
- `full`        改进版全部开启
- `-init`       起点不做强化（其余全开）
- `-polish`     关掉轮内强化与收尾强化
- `-clip`       关掉候选集裁剪（修复退回全量扫描）
- `-newops`     关掉两个新增破坏算子（overlap / low_marginal）
- `-multistart` 关掉多起点（重启时只回到历史最优，仍重置温度）
- `clip_only`   只保留候选集裁剪与温度重置，其余改进全关

所有变体共用同一个初始解（公共层 `fill` 的构造解），
所以彼此的差别只来自算法本身，不来自起点好坏。

配置
----
N=3000 上跑 α=1.0（提升最明显）与 α=0.5（基本打平）两档，
每档 5 个种子。α=1.0 用来看「改动在有效区间是否真的起作用」，
α=0.5 用来看「打平的档位上改动是否只是白费功夫」。

输出
----
results/ablation.csv
"""

import csv
import os
import sys
import time
from multiprocessing import Pool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import build_real
from src.fill import fill
from src.alns import alns_team
from src.alns_improved import alns_improved

OUT_CSV = os.path.join(PROJECT_ROOT, "results", "ablation.csv")

N = 3000
ALPHAS = [0.5, 1.0]
SEEDS = [1, 2, 3, 4, 5]
TL = 25
ALG_SEED = 7

VARIANTS = [
    ("base", None),
    ("full", {}),
    ("-init", dict(use_init_intensify=False)),
    ("-polish", dict(use_polish=False)),
    ("-clip", dict(use_clip=False)),
    ("-newops", dict(use_new_ops=False)),
    ("-multistart", dict(use_multistart=False)),
    ("clip_only", dict(use_init_intensify=False, use_polish=False,
                       use_new_ops=False, use_multistart=False)),
]


def run_one(job):
    alpha, seed = job
    inst = build_real(N, alpha, seed)
    init = fill(inst)          # 所有变体共用同一个构造解

    rows = []
    for name, kw in VARIANTS:
        t0 = time.time()
        if kw is None:
            sol = alns_team(inst, max_iter=10 ** 6, time_limit=TL,
                            seed=ALG_SEED, init=init)
        else:
            sol = alns_improved(inst, max_iter=10 ** 6, time_limit=TL,
                                seed=ALG_SEED, init=init, **kw)
        rows.append(dict(N=N, alpha=alpha, seed=seed, variant=name,
                         covered=sol.covered, score=sol.score, cost=sol.cost,
                         size=sol.size, elapsed=time.time() - t0,
                         iters=sol.steps, task=len(inst.task),
                         init_covered=init.covered))
    return rows


def summary(rows):
    print()
    print("=" * 78)
    print(f"消融实验　N={N}　5 种子平均")
    print("=" * 78)
    print(f"{'变体':<14}{'α=0.5':>12}{'α=1.0':>12}{'α=1.0 轮数':>14}")
    print("-" * 78)

    base_by_alpha = {}
    for a in ALPHAS:
        sel = [r for r in rows if r["variant"] == "base" and abs(r["alpha"] - a) < 1e-9]
        base_by_alpha[a] = sum(r["covered"] for r in sel) / len(sel)

    for name, _ in VARIANTS:
        line = f"{name:<14}"
        for a in ALPHAS:
            sel = [r for r in rows if r["variant"] == name and abs(r["alpha"] - a) < 1e-9]
            m = sum(r["covered"] for r in sel) / len(sel)
            line += f"{m:>12.2f}"
        sel = [r for r in rows if r["variant"] == name and abs(r["alpha"] - 1.0) < 1e-9]
        line += f"{sum(r['iters'] for r in sel) / len(sel):>14.0f}"
        print(line)

    print()
    print("相对基础版的差值（正=更好）")
    print("-" * 78)
    print(f"{'变体':<14}{'α=0.5':>12}{'α=1.0':>12}")
    for name, _ in VARIANTS:
        line = f"{name:<14}"
        for a in ALPHAS:
            sel = [r for r in rows if r["variant"] == name and abs(r["alpha"] - a) < 1e-9]
            m = sum(r["covered"] for r in sel) / len(sel)
            d = m - base_by_alpha[a]
            line += f"{d:>+12.2f}"
        print(line)


def main():
    jobs = [(a, s) for a in ALPHAS for s in SEEDS]
    print(f"共 {len(jobs)} 组算例 × {len(VARIANTS)} 个变体，每个变体 {TL}s")

    t0 = time.time()
    all_rows, finished = [], 0
    with Pool(processes=min(8, os.cpu_count() or 1)) as pool:
        for rows in pool.imap_unordered(run_one, jobs):
            all_rows.extend(rows)
            finished += 1
            if finished % 2 == 0 or finished == len(jobs):
                el = time.time() - t0
                print(f"  进度 {finished}/{len(jobs)}　已用 {el:.0f}s", flush=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["N", "alpha", "seed", "variant",
                                          "covered", "score", "cost", "size",
                                          "elapsed", "iters", "task",
                                          "init_covered"])
        w.writeheader()
        all_rows.sort(key=lambda r: (r["alpha"], r["seed"], r["variant"]))
        w.writerows(all_rows)

    print(f"\n完成，共 {len(all_rows)} 行 → {OUT_CSV}")
    print(f"总耗时 {time.time() - t0:.0f}s")
    summary(all_rows)


if __name__ == "__main__":
    main()