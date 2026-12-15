# -*- coding: utf-8 -*-
"""
补充对照：确认提升到底来自「裁剪」还是「重启时重置温度」
========================================================

背景
----
消融跑出一个反直觉结果：只保留裁剪（其余全关）就已经拿到全部提升，
而去掉多起点完全没有影响。这暗示真正的机制不是「换新起点」，
而是「重启时把退火温度重置回 1.0」。

如果这个判断成立，那么：

- 裁剪 + 永不重启（温度一路降到 0，退化为纯爬山）→ 应退化到与基础版相当
- 裁剪 + 定期重启并重置温度          → 应有大幅提升
- 裁剪 + 定期重启但**不**重置温度     → 提升应基本消失

本脚本就跑这三个变体来验证。

用法
----
    python scripts/check_restart.py
"""

import csv
import os
import sys
import time
from multiprocessing import Pool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import build_real
from src.greedy_robust import improved_greedy
from src.alns import alns_team
from src.alns_improved import alns_improved

OUT_CSV = os.path.join(PROJECT_ROOT, "results", "restart_check.csv")

N = 3000
ALPHA = 1.0
SEEDS = [1, 2, 3, 4, 5]
TL = 25
ALG_SEED = 7

# 裁剪后、只保留 SA，把重启/温度策略作为唯一变量
COMMON = dict(use_new_ops=False, use_polish=False, use_multistart=False)


def run_one(seed):
    inst = build_real(N, ALPHA, seed)
    init = improved_greedy(inst)
    rows = []

    s = alns_team(inst, max_iter=10 ** 6, time_limit=TL, seed=ALG_SEED, init=init)
    rows.append(dict(seed=seed, variant="base", covered=s.covered, iters=s.steps))

    # 1) 永不重启：温度一路降到 0，退化为纯爬山
    s = alns_improved(inst, max_iter=10 ** 6, time_limit=TL, seed=ALG_SEED,
                      init=init, stall_restart=10 ** 9, **COMMON)
    rows.append(dict(seed=seed, variant="clip_no_restart", covered=s.covered, iters=s.steps))

    # 2) 定期重启 + 重置温度（当前默认行为）
    s = alns_improved(inst, max_iter=10 ** 6, time_limit=TL, seed=ALG_SEED,
                      init=init, stall_restart=800, **COMMON)
    rows.append(dict(seed=seed, variant="clip_restart_reset", covered=s.covered, iters=s.steps))

    return rows


def main():
    print(f"补充对照：N={N}, α={ALPHA}, {len(SEEDS)} 种子, 每变体 {TL}s")
    t0 = time.time()
    all_rows = []
    with Pool(processes=min(5, os.cpu_count() or 1)) as pool:
        for rows in pool.imap_unordered(run_one, SEEDS):
            all_rows.extend(rows)
            print(f"  完成 {len({r['seed'] for r in all_rows})}/{len(SEEDS)}", flush=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "variant", "covered", "iters"])
        w.writeheader()
        all_rows.sort(key=lambda r: (r["variant"], r["seed"]))
        w.writerows(all_rows)

    print(f"\n完成，{len(all_rows)} 行 → {OUT_CSV}，耗时 {time.time()-t0:.0f}s\n")

    order = ["base", "clip_no_restart", "clip_restart_reset"]
    names = {"base": "基础 ALNS（不裁剪）",
             "clip_no_restart": "裁剪 + 永不重启",
             "clip_restart_reset": "裁剪 + 重启并重置温度"}
    print("=" * 62)
    print(f"{'变体':<24}{'平均得分':>10}{'平均轮数':>10}{'相对基础':>10}")
    print("-" * 62)
    base_vals = [r["covered"] for r in all_rows if r["variant"] == "base"]
    base_mean = sum(base_vals) / len(base_vals)
    for v in order:
        vals = [r["covered"] for r in all_rows if r["variant"] == v]
        its = [r["iters"] for r in all_rows if r["variant"] == v]
        m = sum(vals) / len(vals)
        print(f"{names[v]:<24}{m:>10.2f}{sum(its)/len(its):>10.0f}"
              f"{(m-base_mean)/base_mean*100:>+9.1f}%")


if __name__ == "__main__":
    main()