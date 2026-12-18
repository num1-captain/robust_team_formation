# -*- coding: utf-8 -*-
"""
合并两边的实验结果，做四算法对比
================================

读取：
    results/alns_real.csv      （ALNS 侧：alns / alns_improved）
    results/greedy_real.csv    （贪心侧：greedy / improved_greedy）

按 (N, alpha, seed) 对齐，缺行/多行/重复键直接报错——不做静默补全，
免得两边跑的不是同一个实例却比得很开心。

输出：
    results/compare_all.csv    250 行 × 4 算法并排
    终端打印按 (N, alpha) 平均的对比表
"""

import csv
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALNS_CSV = os.path.join(ROOT, "results", "alns_real.csv")
GREEDY_CSV = os.path.join(ROOT, "results", "greedy_real.csv")
OUT_CSV = os.path.join(ROOT, "results", "compare_all.csv")

ALGOS = ["greedy", "improved_greedy", "alns", "alns_improved"]
FIELDS = ["N", "alpha", "seed", "algo", "covered", "score", "cost", "size",
          "elapsed", "iters", "task", "h", "init_covered", "init_sec"]


def load(path):
    """读一份 CSV，返回 {(N, alpha, seed, algo): row}，并做列校验。"""
    if not os.path.exists(path):
        raise SystemExit(f"缺少文件：{path}")

    out = {}
    # utf-8-sig：Excel 另存或带 BOM 写出的 CSV 也能正确读出首列（否则列名变成 \ufeffN）
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in FIELDS if c not in reader.fieldnames]
        if missing:
            raise SystemExit(f"{path} 缺少列：{missing}")
        for r in reader:
            key = (int(r["N"]), round(float(r["alpha"]), 3), int(r["seed"]),
                   r["algo"])
            if key in out:
                raise SystemExit(f"{path} 出现重复键：{key}")
            out[key] = {k: float(v) if k not in ("algo",) else v
                        for k, v in r.items()}
            out[key]["N"] = int(out[key]["N"])
            out[key]["seed"] = int(out[key]["seed"])
    return out


def main():
    alns = load(ALNS_CSV)
    greedy = load(GREEDY_CSV)
    both = {**alns, **greedy}

    # ---- 键校验：两边必须是同一组 (N, alpha, seed)
    keys_alns = {(k[0], k[1], k[2]) for k in alns}
    keys_greedy = {(k[0], k[1], k[2]) for k in greedy}
    only_alns = sorted(keys_alns - keys_greedy)
    only_greedy = sorted(keys_greedy - keys_alns)
    if only_alns or only_greedy:
        print(f"[错误] 两边实例不一致：只在 ALNS 侧 {len(only_alns)} 个，"
              f"只在贪心侧 {len(only_greedy)} 个")
        for k in only_alns[:5]:
            print(f"   只 ALNS 侧：N={k[0]} alpha={k[1]} seed={k[2]}")
        for k in only_greedy[:5]:
            print(f"   只贪心侧：N={k[0]} alpha={k[1]} seed={k[2]}")
        raise SystemExit(1)

    # ---- 同一实例下 h 与 task 必须一致（防止两边用不同模型/不同数据）
    bad = 0
    for k in sorted(keys_alns):
        for algo in ALGOS:
            if (k[0], k[1], k[2], algo) not in both:
                continue
        hs = {both[(k[0], k[1], k[2], a)]["h"] for a in ALGOS
              if (k[0], k[1], k[2], a) in both}
        ts = {both[(k[0], k[1], k[2], a)]["task"] for a in ALGOS
              if (k[0], k[1], k[2], a) in both}
        if len(hs) > 1 or len(ts) > 1:
            bad += 1
    if bad:
        print(f"[错误] {bad} 组实例的 h 或任务技能数不一致，"
              f"说明两边跑的不是同一份实例")
        raise SystemExit(1)

    # ---- 输出并排表
    rows = []
    for k in sorted(keys_alns):
        n, a, s = k
        row = {"N": n, "alpha": a, "seed": s}
        for algo in ALGOS:
            r = both.get((n, a, s, algo))
            if r is None:
                raise SystemExit(f"缺少 {algo} 的结果：N={n} alpha={a} seed={s}")
            row[f"{algo}_score"] = r["score"]
            row[f"{algo}_cost"] = round(r["cost"], 1)
            row[f"{algo}_elapsed"] = round(r["elapsed"], 3)
            row[f"{algo}_covered"] = int(r["covered"])
        rows.append(row)

    cols = ["N", "alpha", "seed"]
    for algo in ALGOS:
        cols += [f"{algo}_score", f"{algo}_cost", f"{algo}_elapsed"]

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"已写 {OUT_CSV}（{len(rows)} 行）\n")

    # ---- 按 (N, alpha) 平均后打印
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[(r["N"], r["alpha"])]["greedy"].append(r["greedy_score"])
        agg[(r["N"], r["alpha"])]["improved_greedy"].append(r["improved_greedy_score"])
        agg[(r["N"], r["alpha"])]["alns"].append(r["alns_score"])
        agg[(r["N"], r["alpha"])]["alns_improved"].append(r["alns_improved_score"])

    print(f"{'N':>5} {'alpha':>5} | {'greedy':>7} {'imp_grd':>8} "
          f"{'alns':>7} {'alns+':>7} | {'ALNS相对改进贪心':>16}")
    print("-" * 78)
    for (n, a) in sorted(agg):
        d = agg[(n, a)]
        m = {k: sum(v) / len(v) for k, v in d.items()}
        base = m["improved_greedy"]
        gain = (m["alns_improved"] - base) / base * 100 if base else 0.0
        print(f"{n:5d} {a:5.1f} | {m['greedy']:7.1f} {base:8.1f} "
              f"{m['alns']:7.1f} {m['alns_improved']:7.1f} | {gain:+15.1f}%")


if __name__ == "__main__":
    main()
