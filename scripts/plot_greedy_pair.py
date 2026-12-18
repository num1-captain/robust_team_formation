# -*- coding: utf-8 -*-
"""
贪心侧对比图（G1–G4）
=====================

只读 results/greedy_real.csv，**不跑任何算法、不重算任何数字**：
图上的每一个点都来自那份 500 行结果，5 个种子先平均再画，
所以和主分支上的表、和掉进 PR 的 CSV 永远对得上。

四张图讲的是同一件事的三层递进
------------------------------
G1 覆盖-α 曲线：形状。左边张开（改进大幅领先），右边两条线重合。
G2 同解计数：把"重合"量化成整数。哪个 α 开始退化，退化了几个实例。
G3 成本-覆盖散点：机制。改进做的事就是"把基础贪心不敢花的余钱花掉"。
G4 耗时（备用）：代价。用 init_sec + elapsed 的口径，避免"改进快 4 倍"的假象。

数据与口径
----------
* 覆盖/成本：直接取 CSV 的 covered / cost；
* 同解：covered、cost、size 三项全相等才算"完全相同的解"；
  只 covered 相等但成本不同，单列成"同覆盖、不同成本"——
  α=0.8 之后这种情况很少但确实存在（改进把成本挪低了却没多覆盖）。
* 耗时：基础贪心的 elapsed 本身已经包含构造（它就是构造），所以总量 = elapsed；
  改进贪心传入了公共初始解，elapsed 只含改良，总量 = init_sec + elapsed。
  两边都**不**重复叠加 init_sec，否则基础贪心会被凭空放大一倍。

配色与字体沿用 scripts/plot_results.py：浅绿 #a5d6a7 / 深绿 #66bb6a，
微软雅黑，淡虚线网格，α 刻度 0.1–1.0，五个规模 1000–5000。
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJECT_ROOT, "results")
FIG = os.path.join(PROJECT_ROOT, "figures")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_BASE, C_IMP = "#a5d6a7", "#66bb6a"
LABEL = {"greedy": "基础贪心", "improved_greedy": "改进贪心"}
STYLE = {"greedy": dict(linestyle="--", marker="o", markersize=4.5, linewidth=1.8),
         "improved_greedy": dict(linestyle="-", marker="s", markersize=4.5, linewidth=2.2)}
COLOR = {"greedy": C_BASE, "improved_greedy": C_IMP}
# 按规模分层的五档绿：小规模浅、大规模深，五档要能一眼分开
SHADES = ["#c5e1a5", "#9ccc65", "#66bb6a", "#388e3c", "#1b5e20"]


def load():
    path = os.path.join(RES, "greedy_real.csv")
    if not os.path.exists(path):
        raise SystemExit(f"缺少 {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(dict)
    for r in rows:
        by[(int(r["N"]), round(float(r["alpha"]), 3), int(r["seed"]))][r["algo"]] = r
    return rows, by


def mean_by(kind, by, field):
    acc = defaultdict(list)
    for (n, a, _s), d in by.items():
        acc[(n, a)].append(float(d[kind][field]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def fig_g1(by):
    scales = sorted({k[0] for k in by})
    alphas = sorted({k[1] for k in by})
    cov = {k: mean_by(k, by, "covered") for k in ("greedy", "improved_greedy")}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()

    for idx, n in enumerate(scales):
        ax = axes[idx]
        ax.axvspan(0.78, 1.02, color=C_IMP, alpha=0.10, linewidth=0, zorder=0)
        for kind in ("greedy", "improved_greedy"):
            ys = [cov[kind][(n, a)] for a in alphas]
            ax.plot(alphas, ys, color=COLOR[kind], label=LABEL[kind], **STYLE[kind])
        ax.set_title(f"N = {n}", fontsize=12)
        ax.set_xlabel("鲁棒系数 α")
        ax.set_ylabel("满足技能数（加权）")
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
        ax.grid(alpha=0.3, linestyle=":")
        if idx == 0:
            ax.legend(fontsize=9, frameon=False, loc="lower left")
            ax.text(0.985, 0.04, "α≥0.8：两线重合", transform=ax.transAxes,
                    rotation=90, ha="right", va="bottom", fontsize=8.5,
                    color="#2e7d32", alpha=0.9)

    ax = axes[len(scales)]
    for t, n in enumerate(scales):
        ys = []
        for a in alphas:
            b = cov["greedy"][(n, a)]
            i = cov["improved_greedy"][(n, a)]
            ys.append((i - b) / b * 100 if b else 0.0)
        ax.plot(alphas, ys, marker="o", markersize=3.2, linewidth=1.8,
                color=SHADES[t], label=f"N={n}")
    ax.axhline(0, color="#9e9e9e", linewidth=0.8)
    ax.axvspan(0.78, 1.02, color=C_IMP, alpha=0.10, linewidth=0, zorder=0)
    ax.set_title("改进相对基础的提升", fontsize=12)
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("提升幅度 (%)")
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    fig.suptitle("基础贪心 vs 改进贪心：覆盖随鲁棒系数的变化（5 种子平均）",
                 fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG, "figg1_greedy_alpha.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("已画", out)


def fig_g2(by):
    alphas = sorted({k[1] for k in by})
    same, samecov = [], []
    for a in alphas:
        ks = [k for k in by if k[1] == a]
        s1 = s2 = 0
        for k in ks:
            g, i = by[k]["greedy"], by[k]["improved_greedy"]
            cov_equal = abs(float(g["covered"]) - float(i["covered"])) < 1e-9
            full = (cov_equal
                    and abs(float(g["cost"]) - float(i["cost"])) < 1e-6
                    and int(g["size"]) == int(i["size"]))
            s1 += full
            s2 += cov_equal and not full
        same.append(s1)
        samecov.append(s2)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(alphas))
    ax.bar(x, same, 0.62, color=C_IMP, edgecolor="white", linewidth=0.9,
           label="完全相同的解（覆盖、成本、人数全同）")
    ax.bar(x, samecov, 0.62, bottom=same, color=C_BASE, edgecolor="white",
           linewidth=0.9, hatch="///", label="覆盖相同但成本不同")

    for xx, s1, s2 in zip(x, same, samecov):
        if s1 + s2:
            ax.text(xx, s1 + s2 + 0.6, str(s1 + s2), ha="center", va="bottom",
                    fontsize=9, color="#2e7d32")

    ax.axhline(25, color="#9e9e9e", linewidth=0.8, linestyle="--")
    ax.text(len(alphas) - 0.4, 25.6, "全部 25 个实例", ha="right", va="bottom",
            fontsize=8, color="#757575")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:.1f}" for a in alphas])
    ax.set_ylim(0, 29)
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("两个算法给出相同结果的实例数（共 25 个）")
    ax.set_title("改进贪心何时退化成基础贪心（25 = 5 规模 × 5 种子）", fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    fig.tight_layout()
    out = os.path.join(FIG, "figg2_same_solution.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("已画", out)
    print("     同解实例数：", dict(zip([f"{a:.1f}" for a in alphas], same)))
    print("     同覆盖不同成本：", dict(zip([f"{a:.1f}" for a in alphas], samecov)))


def fig_g3(by):
    scales = sorted({k[0] for k in by})
    cmap = {n: SHADES[t] for t, n in enumerate(scales)}

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for kind in ("greedy", "improved_greedy"):
        for n in scales:
            xs, ys = [], []
            for (nn, _a, _s), d in by.items():
                if nn == n:
                    xs.append(float(d[kind]["cost"]))
                    ys.append(float(d[kind]["covered"]))
            ax.scatter(xs, ys, s=30, marker="o" if kind == "greedy" else "s",
                       facecolors=cmap[n], edgecolors="white", linewidths=0.6,
                       alpha=0.80 if kind == "greedy" else 0.95, zorder=3)

    for n in scales:
        ax.scatter([], [], s=30, marker="o", facecolors=cmap[n],
                   edgecolors="white", label=f"N={n}")
    leg1 = ax.legend(frameon=False, fontsize=9, title="候选规模", loc="upper left")
    ax.add_artist(leg1)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6,
                      markerfacecolor="#bbbbbb", markeredgecolor="white",
                      label="基础贪心"),
               Line2D([], [], marker="s", linestyle="", markersize=6,
                      markerfacecolor="#666666", markeredgecolor="white",
                      label="改进贪心")]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right",
              title="算法")

    ax.set_xlabel("解的总成本")
    ax.set_ylabel("满足技能数（加权）")
    ax.set_title("成本—覆盖分布：改进贪心把余钱花到了哪里（每点一个实例）",
                 fontsize=13)
    ax.grid(alpha=0.3, linestyle=":")
    fig.tight_layout()
    out = os.path.join(FIG, "figg3_cost_coverage.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("已画", out)


def fig_g4(by):
    scales = sorted({k[0] for k in by})
    base_ms, imp_ms = [], []
    for n in scales:
        ks = [k for k in by if k[0] == n]
        base_ms.append(np.mean([float(by[k]["greedy"]["elapsed"]) for k in ks]) * 1000)
        imp_ms.append(np.mean([float(by[k]["improved_greedy"]["init_sec"])
                               + float(by[k]["improved_greedy"]["elapsed"])
                               for k in ks]) * 1000)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(scales))
    w = 0.34
    ax.bar(x - w / 2, base_ms, w, color=C_BASE, edgecolor="white", linewidth=0.9,
           label="基础贪心")
    ax.bar(x + w / 2, imp_ms, w, color=C_IMP, edgecolor="white", linewidth=0.9,
           label="改进贪心")
    for xx, b, i in zip(x, base_ms, imp_ms):
        ax.text(xx - w / 2, b * 1.08, f"{b:.0f}", ha="center", va="bottom",
                fontsize=7.5, color="#33691e")
        ax.text(xx + w / 2, i * 1.08, f"{i:.0f}（+{(i - b) / b * 100:.0f}%）",
                ha="center", va="bottom", fontsize=7.5, color="#1b5e20")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in scales])
    ax.set_ylabel("单次运行耗时（毫秒，对数轴）")
    ax.set_ylim(min(base_ms) * 0.55, max(imp_ms) * 2.2)
    ax.set_title("改进的代价：几乎为零（含初始解构造，全部 α×种子平均）",
                 fontsize=13)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    fig.text(0.5, 0.004,
             "口径：基础贪心取 elapsed（它本身就是构造）；改进贪心取 init_sec + elapsed；两边都不重复叠加 init_sec",
             ha="center", va="bottom", fontsize=7.8, color="#757575")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    out = os.path.join(FIG, "figg4_time.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("已画", out)
    print("     耗时(ms)：", dict(zip([f"N={n}" for n in scales],
                                    [f"{b:.0f}/{i:.0f}" for b, i in zip(base_ms, imp_ms)])))


def main():
    os.makedirs(FIG, exist_ok=True)
    rows, by = load()
    print(f"读入 {len(rows)} 行，{len(by)} 个实例")
    fig_g1(by)
    fig_g2(by)
    fig_g3(by)
    fig_g4(by)


if __name__ == "__main__":
    main()
