# -*- coding: utf-8 -*-
"""
结果绘图
========

本文件只负责画图，不跑任何算法。所有图都从 CSV 读取数据，
因此重跑实验后直接再执行一次本文件即可刷新全部图。

数据来源
--------
results/compare_all.csv   四算法并排结果（scripts/merge_compare.py 生成）
results/ablation.csv      消融实验（可选，不存在时跳过对应图）

输出（全部在 figures/，该目录不进 git）
--------------------------------------
fig1_coverage_alpha.png   覆盖率-α 曲线（5 个规模子图 + 提升幅度子图）
fig2_gain_heatmap.png     改进 ALNS 相对改进贪心的提升（N×α 热力图）
fig3_cost.png             各算法的成本投入
fig4_time.png             两个 ALNS 的耗时
fig5_ablation.png         消融结果

配色统一绿色系：基线浅、越强越深。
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

ALGOS = ["greedy", "improved_greedy", "alns", "alns_improved"]
LABEL = {
    "greedy": "基础贪心",
    "improved_greedy": "改进贪心",
    "alns": "基础 ALNS",
    "alns_improved": "改进 ALNS",
}
COLOR = {
    "greedy": "#a5d6a7",
    "improved_greedy": "#66bb6a",
    "alns": "#2e7d32",
    "alns_improved": "#1b5e20",
}
STYLE = {
    "greedy": dict(linestyle=":", marker="o", markersize=4, linewidth=1.6),
    "improved_greedy": dict(linestyle="--", marker="s", markersize=4, linewidth=1.6),
    "alns": dict(linestyle="-.", marker="^", markersize=4, linewidth=1.6),
    "alns_improved": dict(linestyle="-", marker="D", markersize=4, linewidth=2.2),
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_compare():
    path = os.path.join(RES, "compare_all.csv")
    if not os.path.exists(path):
        raise SystemExit(f"缺少 {path}，先运行 scripts/merge_compare.py")
    data = {}
    for r in read_csv(path):
        data[(int(r["N"]), round(float(r["alpha"]), 3), int(r["seed"]))] = r
    return data


def avg_by(data, field):
    acc = defaultdict(list)
    for (_n, _a, _s), r in data.items():
        acc[(int(r["N"]), round(float(r["alpha"]), 3))].append(float(r[field]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def fig1(data):
    scales = sorted({k[0] for k in data})
    alphas = sorted({k[1] for k in data})
    gain = {algo: avg_by(data, f"{algo}_score") for algo in ALGOS}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()

    for idx, n in enumerate(scales):
        ax = axes[idx]
        for algo in ALGOS:
            ys = [gain[algo][(n, a)] for a in alphas]
            ax.plot(alphas, ys, color=COLOR[algo], label=LABEL[algo], **STYLE[algo])
        ax.set_title(f"N = {n}", fontsize=12)
        ax.set_xlabel("鲁棒系数 α")
        ax.set_ylabel("满足技能数（加权）")
        ax.grid(alpha=0.3, linestyle=":")
        if idx == 0:
            ax.legend(fontsize=9, frameon=False)

    ax = axes[len(scales)]
    shades6 = ["#c8e6c9", "#a5d6a7", "#66bb6a", "#2e7d32", "#1b5e20"]
    for t, n in enumerate(scales):
        ys = []
        for a in alphas:
            base = gain["improved_greedy"][(n, a)]
            top = gain["alns_improved"][(n, a)]
            ys.append((top - base) / base * 100 if base else 0.0)
        ax.plot(alphas, ys, marker="o", markersize=3, linewidth=1.6,
                color=shades6[t % len(shades6)], label=f"N={n}")
    ax.axhline(0, color="#9e9e9e", linewidth=0.8, linestyle="--")
    ax.set_title("改进 ALNS 相对改进贪心的提升", fontsize=12)
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("提升幅度 (%)")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(fontsize=8, frameon=False)

    for j in range(len(scales) + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("四算法在不同规模与鲁棒要求下的表现（5 种子平均）",
                 fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG, "fig1_coverage_alpha.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已画", out)


def fig2(data):
    scales = sorted({k[0] for k in data})
    alphas = sorted({k[1] for k in data})
    score = {algo: avg_by(data, f"{algo}_score") for algo in ALGOS}
    mat = np.zeros((len(scales), len(alphas)))
    for i, n in enumerate(scales):
        for j, a in enumerate(alphas):
            base = score["improved_greedy"][(n, a)]
            top = score["alns_improved"][(n, a)]
            mat[i, j] = (top - base) / base * 100 if base else 0.0

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(mat, cmap="Greens", aspect="auto", vmin=0)
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:.1f}" for a in alphas])
    ax.set_yticks(range(len(scales)))
    ax.set_yticklabels([str(n) for n in scales])
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("候选人数 N")

    for i in range(len(scales)):
        for j in range(len(alphas)):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center",
                    fontsize=9,
                    color="white" if mat[i, j] > mat.max() * 0.6 else "#1b5e20")

    fig.colorbar(im, ax=ax, label="提升幅度 (%)")
    ax.set_title("改进 ALNS 相对改进贪心的提升（5 种子平均）", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG, "fig2_gain_heatmap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已画", out)


def fig3(data):
    """成本投入：α=0.5 各规模下的平均总成本。"""
    scales = sorted({k[0] for k in data})
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.2
    x = np.arange(len(scales))

    for t, algo in enumerate(ALGOS):
        vals = []
        for n in scales:
            sel = [float(r[f"{algo}_cost"]) for (nn, a, _s), r in data.items()
                   if nn == n and abs(a - 0.5) < 1e-9]
            vals.append(sum(sel) / len(sel))
        ax.bar(x + (t - 1.5) * width, vals, width, label=LABEL[algo],
               color=COLOR[algo], edgecolor="white", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in scales])
    ax.set_ylabel("平均总成本")
    ax.set_title("各算法的成本投入（α = 0.5，5 种子平均）", fontsize=13)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    fig.tight_layout()
    out = os.path.join(FIG, "fig3_cost.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已画", out)


def fig4(data):
    """耗时：两个 ALNS 在各自时间预算下的实际运行时间。"""
    scales = sorted({k[0] for k in data})
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.35
    x = np.arange(len(scales))

    for t, algo in enumerate(["alns", "alns_improved"]):
        vals = []
        for n in scales:
            sel = [float(r[f"{algo}_elapsed"]) for (nn, _a, _s), r in data.items()
                   if nn == n]
            vals.append(sum(sel) / len(sel))
        ax.bar(x + (t - 0.5) * width, vals, width, label=LABEL[algo],
               color=COLOR[algo], edgecolor="white", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in scales])
    ax.set_ylabel("平均运行时间 (秒)")
    ax.set_title("两个 ALNS 的运行时耗（全部 α、5 种子平均）", fontsize=13)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    fig.tight_layout()
    out = os.path.join(FIG, "fig4_time.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已画", out)


def fig5():
    path = os.path.join(RES, "ablation.csv")
    if not os.path.exists(path):
        print("跳过消融图：没有", path)
        return
    rows = read_csv(path)
    alphas = sorted({round(float(r["alpha"]), 3) for r in rows})

    # 固定变体顺序：从基础版出发，逐个加回改动
    order = ["base", "clip_only", "-polish", "-clip", "-newops",
             "-init", "-multistart", "full"]
    seen = {r["variant"] for r in rows}
    variants = [v for v in order if v in seen] + [v for v in seen if v not in order]

    mean = {}
    for v in variants:
        for a in alphas:
            sel = [float(r["score"]) for r in rows
                   if r["variant"] == v and abs(float(r["alpha"]) - a) < 1e-9]
            if sel:
                mean[(v, a)] = sum(sel) / len(sel)

    shades = ["#66bb6a", "#1b5e20", "#a5d6a7", "#2e7d32"]
    x = np.arange(len(variants))
    width = 0.8 / len(alphas)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.2),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # 左：绝对得分
    lo, hi = 1e9, -1e9
    for t, a in enumerate(alphas):
        vals = [mean[(v, a)] for v in variants]
        lo, hi = min(lo, min(vals)), max(hi, max(vals))
        xs = x + (t - (len(alphas) - 1) / 2) * width
        axL.bar(xs, vals, width, label=f"α = {a}",
                color=shades[t % len(shades)], edgecolor="white", linewidth=0.8)
        for xx, vv in zip(xs, vals):
            axL.text(xx, vv + (hi - lo) * 0.012, f"{vv:.1f}", ha="center",
                     va="bottom", fontsize=7.5, color="#333333")
    axL.set_xticks(x)
    axL.set_xticklabels(variants, fontsize=9)
    axL.set_ylabel("满足技能数（加权）")
    axL.set_title("绝对得分（纵轴截断至 %d–%d）" % (int(lo * 0.93), int(hi * 1.06)),
                  fontsize=11)
    axL.set_ylim(lo * 0.93, hi * 1.06)
    axL.legend(frameon=False, fontsize=9)
    axL.grid(axis="y", alpha=0.3, linestyle=":")

    # 右：相对基础版的差值，负值表示比基础版差
    for t, a in enumerate(alphas):
        base = mean[("base", a)]
        vals = [mean[(v, a)] - base for v in variants]
        xs = x + (t - (len(alphas) - 1) / 2) * width
        axR.bar(xs, vals, width, color=shades[t % len(shades)],
                edgecolor="white", linewidth=0.8)
        for xx, vv in zip(xs, vals):
            axR.text(xx, vv + (0.08 if vv >= 0 else -0.08), f"{vv:+.1f}",
                     ha="center", va="bottom" if vv >= 0 else "top",
                     fontsize=7.5, color="#333333")
    axR.axhline(0, color="#555555", linewidth=1)
    axR.set_xticks(x)
    axR.set_xticklabels(variants, fontsize=9)
    axR.set_ylabel("相对基础 ALNS 的差值")
    axR.set_title("各项改动的净贡献", fontsize=11)
    axR.grid(axis="y", alpha=0.3, linestyle=":")

    fig.suptitle("消融实验（N=3000，5 种子平均）", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG, "fig5_ablation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已画", out)


def fig_alns_pair():
    """只看本人负责的两个 ALNS：2×3 版式（5 个规模 + 提升幅度）。

    只依赖 results/alns_real.csv，因此队友的结果未就绪时也能单独出图。
    """
    path = os.path.join(RES, "alns_real.csv")
    if not os.path.exists(path):
        print("跳过两 ALNS 对比图：没有", path)
        return
    rows = read_csv(path)
    scales = sorted({int(r["N"]) for r in rows})
    alphas = sorted({round(float(r["alpha"]), 3) for r in rows})

    acc = defaultdict(list)
    for r in rows:
        acc[(int(r["N"]), round(float(r["alpha"]), 3), r["algo"])].append(
            float(r["score"]))
    mean = {k: sum(v) / len(v) for k, v in acc.items()}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    axes = axes.ravel()
    base_c, imp_c = "#a5d6a7", "#1b5e20"

    for i, n in enumerate(scales[:5]):
        ax = axes[i]
        yb = [mean[(n, a, "alns")] for a in alphas]
        yi = [mean[(n, a, "alns_improved")] for a in alphas]
        ax.plot(alphas, yb, linestyle="--", marker="o", markersize=4.5,
                linewidth=1.8, color=base_c, label="基础 ALNS")
        ax.plot(alphas, yi, linestyle="-", marker="D", markersize=4,
                linewidth=2.2, color=imp_c, label="改进 ALNS")
        ax.set_title(f"N = {n}", fontsize=12)
        ax.set_xlabel("鲁棒系数 α")
        ax.set_ylabel("满足技能数")
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
        ax.grid(alpha=0.3, linestyle=":")

    # 第六格：改进版相对提升
    ax = axes[5]
    shades = ["#c8e6c9", "#a5d6a7", "#81c784", "#4caf50", "#1b5e20"]
    for t, n in enumerate(scales[:5]):
        gain = [(mean[(n, a, "alns_improved")] - mean[(n, a, "alns")])
                / mean[(n, a, "alns")] * 100 for a in alphas]
        ax.plot(alphas, gain, marker="o", markersize=3.5, linewidth=1.8,
                color=shades[t % len(shades)], label=f"N={n}")
    ax.axhline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_title("改进版相对提升", fontsize=12, fontweight="bold")
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("提升幅度（%）")
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(frameon=False, fontsize=8, ncol=2)

    handles = [plt.Line2D([], [], color=base_c, linestyle="--", marker="o",
                          markersize=5, linewidth=1.8, label="基础 ALNS"),
               plt.Line2D([], [], color=imp_c, linestyle="-", marker="D",
                          markersize=5, linewidth=2.2, label="改进 ALNS")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("真实 DBLP 数据：两个 ALNS 在各规模下的覆盖对比（预算约束模型，5 种子平均）",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    out = os.path.join(FIG, "fig1_alns_pair.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已画", out)


def main():
    os.makedirs(FIG, exist_ok=True)

    # 本人负责的两个 ALNS：只依赖 alns_real.csv
    fig_alns_pair()

    # fig1~fig4 需要四算法合并表；贪心侧结果未就绪时只出 fig5，不中断
    if os.path.exists(os.path.join(RES, "compare_all.csv")):
        data = load_compare()
        print(f"读入 {len(data)} 组实例")
        fig1(data)
        fig2(data)
        fig3(data)
        fig4(data)
    else:
        print("跳过 fig1~fig4：缺少 results/compare_all.csv（四算法未合并）")

    fig5()


if __name__ == "__main__":
    main()
