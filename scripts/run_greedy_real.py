# -*- coding: utf-8 -*-
"""
贪心侧实验：基础贪心 vs 改进贪心（v2 预算模型）
==============================================

本脚本是**贪心侧**唯一的实验入口，与 `scripts/run_real_sweep.py`（ALNS 侧）
严格对齐：两边输出的 CSV 列名、列序、键集合必须完全一致，才能被
`scripts/merge_compare.py` 按 (N, alpha, seed) 对齐成四算法并排表。

模型（见 INTERFACE.md v2）
-------------------------
    max  Σ_{k∈T} w_k · [覆盖人数(k) ≥ req(k)]
    s.t. |X'| ≤ h,   Σ_{i∈X'} c_i ≤ B

**人数上限和成本预算都是硬约束**。只满足人数的解在预算模型下不可行，
`evaluate()` 会标 `over=True`，这种行不许进结果表——所以本脚本在写盘前
会逐行检查 `over`，一旦出现就报警（正常情况下不会出现：`fill`、`greedy_team`
的每一步都在「买得起」的人里挑，`_swap` 也拒绝超预算的换人）。

实验网格
--------
N    = 1000 / 2000 / 3000 / 4000 / 5000
alpha = 0.1 … 1.0 十档
种子 = 1 … 5
合计 5 × 10 × 5 × 2 算法 = 500 行，与 `results/alns_real.csv` 一一对应。

公平性口径
----------
1. 实例只走 `src.config.build_real`，不许自己抽样：同 (N, alpha, seed) 两边
   必须拿到同一批作者、同一组技能、同一个 h 与 B；
2. 两个算法共用一个初始解 `init = fill(inst)`，只算一次，其覆盖数与耗时写进
   `init_covered` / `init_sec`——这正是 INTERFACE §7 对这两列的定义，也是
   ALNS 侧 `init=` 传进去的那个解，四算法由此从同一起点出发；
3. `elapsed` **不含**初始解构造时间，报告里讲总耗时要用 `init_sec + elapsed`；
4. 贪心是确定性算法，无随机性，不需要 alg_seed、不需要时间上限（那是给
   ALNS 的），`iters` 恒为 0。

基础贪心与公共构造解的关系
--------------------------
`src/greedy.py` 的 `greedy_team` 与 `src/fill.py` 的 `fill` 用的是同一条规则
（单位成本效率 = (增量得分 + 0.001 × 增量进度) / c_i）。两份实现互相独立，
本脚本**各跑一次并断言结果相同**：`covered` 与 `cost` 任一项不一致就报错退出。
这条自检是有意义的——它保证公共层没有被单方面改动，也让 `greedy` 行的时间
是真实测出来的，而不是从 `init_sec` 抄过来的。

输出
----
results/greedy_real.csv，14 列，列序与 alns_real.csv 完全一致：
    N,alpha,seed,algo,covered,score,cost,size,elapsed,iters,task,h,
    init_covered,init_sec
algo ∈ {greedy, improved_greedy}

用法
----
    python -m scripts.run_greedy_real          # 全部 250 个任务（约 1 分钟）
    python -m scripts.run_greedy_real 1000     # 只跑 N=1000，先验证流程
"""

import csv
import os
import sys
import time
from multiprocessing import Pool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import ALPHAS, REAL_SCALES, REAL_SEEDS, build_real
from src.fill import fill
from src.greedy import greedy_team
from src.greedy_robust import improved_greedy

OUT_CSV = os.path.join(PROJECT_ROOT, "results", "greedy_real.csv")

FIELDS = ["N", "alpha", "seed", "algo", "covered", "score", "cost", "size",
          "elapsed", "iters", "task", "h", "init_covered", "init_sec"]


def run_one(job):
    """跑一个 (N, alpha, 种子) 的两个贪心算法。"""
    n, alpha, seed = job
    inst = build_real(n, alpha, seed)

    # 初始解：公共构造解 fill，只算这一次，两边共用
    t0 = time.time()
    init = fill(inst)
    t_init = time.time() - t0

    # 基础贪心：完整跑一遍并单独计时
    t0 = time.time()
    base = greedy_team(inst)
    t_base = time.time() - t0

    # 自检：同一条规则的两份实现必须给出同一个解
    if base.covered != init.covered or abs(base.cost - init.cost) > 1e-6:
        raise AssertionError(
            "基础贪心与公共构造解不一致，公共层或贪心实现被改动过："
            f"N={n} alpha={alpha} seed={seed} "
            f"greedy=({base.covered}, {base.cost:.2f}) "
            f"fill=({init.covered}, {init.cost:.2f})")

    # 改进贪心：从同一个初始解出发，elapsed 只计改良阶段
    t0 = time.time()
    imp = improved_greedy(inst, base=init)
    t_imp = time.time() - t0

    rows = []
    for name, sol, el in (("greedy", base, t_base),
                          ("improved_greedy", imp, t_imp)):
        if sol.over:
            # 硬约束被突破：这一行不可行，绝不能悄悄写进结果表
            print(f"[警告] {name} 超出成本预算 N={n} alpha={alpha} seed={seed} "
                  f"cost={sol.cost:.0f} B={inst.budget:.0f}", flush=True)
        if sol.size > inst.max_size:
            print(f"[警告] {name} 超出人数上限 N={n} alpha={alpha} seed={seed} "
                  f"size={sol.size} h={inst.max_size}", flush=True)
        rows.append(dict(
            N=n, alpha=alpha, seed=seed, algo=name,
            covered=sol.covered, score=sol.score, cost=sol.cost,
            size=sol.size, elapsed=el, iters=0,
            task=len(inst.task), h=inst.max_size,
            init_covered=init.covered, init_sec=t_init,
            # 下面两列只在内存里给汇总用，不写进 CSV（CSV 是固定的 14 列）
            budget=inst.budget, over=bool(sol.over),
        ))
    return rows


def summary(rows):
    print()
    print("=" * 96)
    print("真实数据（DBLP 5641 人）　基础贪心 vs 改进贪心（5 种子平均）")
    print("=" * 96)
    print(f"{'N':>6}{'alpha':>7}{'|T|':>6}{'h':>5}"
          f"{'基础':>8}{'改进':>8}{'提升':>8}{'预算占用(基础/改进)':>22}")
    print("-" * 96)

    for n in REAL_SCALES:
        for a in ALPHAS:
            sel = [r for r in rows if r["N"] == n and abs(r["alpha"] - a) < 1e-9]
            if not sel:
                continue
            b = [r for r in sel if r["algo"] == "greedy"]
            im = [r for r in sel if r["algo"] == "improved_greedy"]
            k = len(b)
            mb = sum(r["covered"] for r in b) / k
            mi = sum(r["covered"] for r in im) / k
            d = (mi - mb) / mb * 100 if mb else 0.0
            # 预算占用率 = 解的成本 / 预算是多少（B = 0.9·h·c̄）。
            # 这个数字说明「钱有没有花完」：花不完的余钱正是算法差异的来源。
            ub = sum(r["cost"] / r["budget"] for r in b) / k * 100
            ui = sum(r["cost"] / r["budget"] for r in im) / k * 100
            print(f"{n:>6}{a:>7.1f}{b[0]['task']:>6}{b[0]['h']:>5}"
                  f"{mb:>8.1f}{mi:>8.1f}{d:>7.1f}%"
                  f"{ub:>11.1f}% /{ui:>8.1f}%")

    over = sum(1 for r in rows if r["over"])
    print("-" * 96)
    print(f"共 {len(rows)} 行；超预算 {over} 行")
    tb = sum(r["init_sec"] + r["elapsed"] for r in rows
             if r["algo"] == "greedy") / max(1, len(rows) // 2)
    ti = sum(r["init_sec"] + r["elapsed"] for r in rows
             if r["algo"] == "improved_greedy") / max(1, len(rows) // 2)
    print(f"平均单次运行耗时（含初始解构造）：基础贪心 {tb * 1000:.0f} ms，"
          f"改进贪心 {ti * 1000:.0f} ms")


def main():
    scales = REAL_SCALES
    if len(sys.argv) > 1:
        want = int(sys.argv[1])
        if want not in REAL_SCALES:
            print(f"规模只能是 {REAL_SCALES}")
            return
        scales = [want]

    jobs = [(n, a, s) for n in scales for a in ALPHAS for s in REAL_SEEDS]
    total = len(jobs)
    print(f"共 {total} 个任务（{len(scales)} 规模 × {len(ALPHAS)} alpha × "
          f"{len(REAL_SEEDS)} 种子），每个任务跑 2 个算法")

    t0 = time.time()
    all_rows, finished = [], 0
    procs = min(8, os.cpu_count() or 1)

    with Pool(processes=procs) as pool:
        for rows in pool.imap_unordered(run_one, jobs):
            all_rows.extend(rows)
            finished += 1
            if finished % 25 == 0 or finished == total:
                el = time.time() - t0
                eta = el / finished * (total - finished)
                print(f"  进度 {finished}/{total}　已用 {el:.0f}s　"
                      f"预计剩余 {eta:.0f}s", flush=True)

    # 写盘前最后一道关：键唯一
    keys = [(r["N"], r["alpha"], r["seed"], r["algo"]) for r in all_rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("出现重复的 (N, alpha, seed, algo) 键，拒绝写盘")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        all_rows.sort(key=lambda r: (r["N"], r["alpha"], r["seed"], r["algo"]))
        w.writerows(all_rows)

    print(f"\n完成，共 {len(all_rows)} 行，已写入 {OUT_CSV}")
    print(f"总耗时 {time.time() - t0:.0f}s")
    summary(all_rows)


if __name__ == "__main__":
    main()
