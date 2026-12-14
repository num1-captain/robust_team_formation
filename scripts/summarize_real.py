# -*- coding: utf-8 -*-
"""从 results/real_sweep.csv 汇总关键结论，供报告引用。"""
import csv, os, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results", "real_sweep.csv")

rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
for r in rows:
    r["N"] = int(r["N"]); r["alpha"] = float(r["alpha"]); r["seed"] = int(r["seed"])
    r["covered"] = int(r["covered"]); r["iters"] = int(r["iters"])
    r["elapsed"] = float(r["elapsed"]); r["cost"] = float(r["cost"])

scales = sorted({r["N"] for r in rows})
alphas = sorted({r["alpha"] for r in rows})

print("=" * 70)
print("一、按 (N, α) 汇总：改进版相对基础版的提升")
print("=" * 70)
gains = []
for n in scales:
    for a in alphas:
        b = [r["covered"] for r in rows if r["N"] == n and r["alpha"] == a and r["algo"] == "alns"]
        m = [r["covered"] for r in rows if r["N"] == n and r["alpha"] == a and r["algo"] == "alns_improved"]
        mb, mm = sum(b) / len(b), sum(m) / len(m)
        g = (mm - mb) / mb * 100
        gains.append(g)
        flag = "  ←" if g >= 5 else ""
        print(f"  N={n:5d} α={a:.1f}  基础={mb:6.1f}  改进={mm:6.1f}  {g:+5.1f}%{flag}")

print()
print("=" * 70)
print("二、总体统计")
print("=" * 70)
print(f"  配置数（N×α）        : {len(gains)}")
print(f"  改进版胜出的配置数   : {sum(1 for g in gains if g > 0.05)}")
print(f"  打平的配置数         : {sum(1 for g in gains if abs(g) <= 0.05)}")
print(f"  变差的配置数         : {sum(1 for g in gains if g < -0.05)}")
print(f"  平均提升             : {sum(gains)/len(gains):+.2f}%")
print(f"  最大提升             : {max(gains):+.1f}%")

print()
print("=" * 70)
print("三、按 α 汇总（α 越大，改进越明显？）")
print("=" * 70)
for a in alphas:
    gs = []
    for n in scales:
        b = [r["covered"] for r in rows if r["N"] == n and r["alpha"] == a and r["algo"] == "alns"]
        m = [r["covered"] for r in rows if r["N"] == n and r["alpha"] == a and r["algo"] == "alns_improved"]
        mb, mm = sum(b) / len(b), sum(m) / len(m)
        gs.append((mm - mb) / mb * 100)
    print(f"  α={a:.1f}  平均提升 {sum(gs)/len(gs):+5.2f}%   "
          f"各规模 {['%+.1f' % g for g in gs]}")

print()
print("=" * 70)
print("四、迭代轮数（同样时间内能跑多少轮）")
print("=" * 70)
for n in scales:
    b = [r["iters"] for r in rows if r["N"] == n and r["algo"] == "alns"]
    m = [r["iters"] for r in rows if r["N"] == n and r["algo"] == "alns_improved"]
    print(f"  N={n:5d}  基础 {sum(b)/len(b):8.0f} 轮   改进 {sum(m)/len(m):8.0f} 轮   "
          f"倍数 {(sum(m)/len(m))/(sum(b)/len(b)):.1f}×")

print()
print("=" * 70)
print("五、逐例胜负（每个 N×α×seed 算例，共 250 组）")
print("=" * 70)
win = tie = lose = 0
for n in scales:
    for a in alphas:
        for s in sorted({r["seed"] for r in rows}):
            b = [r["covered"] for r in rows if r["N"] == n and r["alpha"] == a
                 and r["seed"] == s and r["algo"] == "alns"]
            m = [r["covered"] for r in rows if r["N"] == n and r["alpha"] == a
                 and r["seed"] == s and r["algo"] == "alns_improved"]
            if not b or not m:
                continue
            if m[0] > b[0]: win += 1
            elif m[0] < b[0]: lose += 1
            else: tie += 1
print(f"  改进胜 {win}   平 {tie}   负 {lose}   （共 {win+tie+lose} 组）")