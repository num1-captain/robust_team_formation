# -*- coding: utf-8 -*-
"""
贪心双算法实验（基础贪心 vs 改进贪心）
=====================================

本脚本与 scripts/run_real_sweep.py（ALNS 那一组）严格对齐，两边结果合并后
才能直接对比，所以下面每一条都不能改。

网格
----
N    = 1000 / 2000 / 3000 / 4000 / 5000
α    = 0.1 … 1.0 十档
种子 = 1 … 5
合计 5 × 10 × 5 × 2 算法 = 500 行，与 real_sweep.csv 行数一一对应。

公平性
------
- 实例统一走 src.config.build_real（内部即 real_data.build_real_instance），
  不许自己写抽样：同 (N, α, seed) 两边必须拿到同一批作者、同一组技能；
- 初始解只算一次（基础贪心），改进贪心通过 base= 接收它，
  与 ALNS 组「初始解只算一次、elapsed 不含初始解」的口径一致；
- 贪心是确定性算法，没有随机性，因此不需要 alg_seed，也不需要时间上限；
- iters 恒为 0，贪心没有「迭代轮数」这个概念；
- init_covered / init_sec 记录喂给算法的初始解，即基础贪心的结果与耗时。

输出
----
results/greedy_real.csv
列与 real_sweep.csv 完全一致：
    N,alpha,seed,algo,covered,score,cost,size,elapsed,iters,task,h,
    init_covered,init_sec
algo ∈ {greedy, improved_greedy}

用法
----
    python scripts/run_greedy_real.py          # 全部 250 个任务
    python scripts/run_greedy_real.py 1000     # 只跑 N=1000，先验证流程
"""

import csv
import os
import sys
import time
from multiprocessing import Pool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import ALPHAS, REAL_SCALES, REAL_SEEDS, build_real

# ---------------- 改成本人实现的位置 ----------------
from src.greedy import greedy_team              # greedy_team(inst) -> TeamSol
from src.greedy_robust import improved_greedy   # improved_greedy(inst, base=...) -> TeamSol
# ---------------------------------------------------

OUT_CSV = os.path.join(PROJECT_ROOT, "results", "greedy_real.csv")

FIELDS = ["N", "alpha", "seed", "algo", "covered", "score", "cost", "size",
          "elapsed", "iters", "task", "h", "init_covered", "init_sec"]


def run_one(job):
    """跑一个 (N, α, 种子) 的两个贪心算法。"""
    n, alpha, seed = job
    inst = build_real(n, alpha, seed)

    # 初始解：基础贪心，只算这一次
    t0 = time.time()
    base = greedy_team(inst)
    t_base = time.time() - t0

    # 改进贪心在其基础上改良，elapsed 只计改良阶段
    t0 = time.time()
    imp = improved_greedy(inst, base=base)
    t_imp = time.time() - t0

    rows = []
    for name, sol, el in (("greedy", base, t_base),
                          ("improved_greedy", imp, t_imp)):
        rows.append(dict(
            N=n, alpha=alpha, seed=seed, algo=name,
            covered=sol.covered, score=sol.score, cost=sol.cost,
            size=sol.size, elapsed=el, iters=0,
            task=len(inst.task), h=inst.max_size,
            init_covered=base.covered, init_sec=t_base,
        ))
    return rows


def summary(rows):
    print()
    print("=" * 88)
    print("真实数据（DBLP 5641 人）　基础贪心 vs 改进贪心（多种子平均）")
    print("=" * 88)
    print(f"{'N':>6}{'alpha':>7}{'|T|':>6}{'h':>5}{'基础':>9}{'改进':>9}{'提升':>10}")
    print("-" * 88)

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
            d = (mi - mb) / mb * 100 if mb else 0
            print(f"{n:>6}{a:>7.1f}{b[0]['task']:>6}{b[0]['h']:>5}"
                  f"{mb:>9.1f}{mi:>9.1f}{d:>9.1f}%")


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
    print(f"共 {total} 个任务（{len(scales)} 规模 × {len(ALPHAS)} α × "
          f"{len(REAL_SEEDS)} 种子），每个任务跑 2 个算法")

    t0 = time.time()
    all_rows, finished = [], 0
    procs = min(8, os.cpu_count() or 1)

    with Pool(procs) as pool:
        for rows in pool.imap_unordered(run_one, jobs):
            all_rows.extend(rows)
            finished += 1
            if finished % 10 == 0 or finished == total:
                el = time.time() - t0
                print(f"  进度 {finished}/{total}　已用 {el:.0f}s　"
                      f"预计剩余 {el / finished * (total - finished):.0f}s",
                      flush=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        all_rows.sort(key=lambda r: (r["N"], r["alpha"], r["seed"], r["algo"]))
        w.writerows(all_rows)

    print(f"\n完成，共 {len(all_rows)} 行，已写入 {OUT_CSV}")
    print(f"总耗时 {time.time() - t0:.0f}s")
    summary(all_rows)


if __name__ == "__main__":
    main()
