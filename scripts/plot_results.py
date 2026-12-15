# -*- coding: utf-8 -*-
"""
结果绘图
========

本文件只负责画图，不跑任何算法。所有图都从 CSV 读取数据，
因此重跑实验后直接再执行一次本文件即可刷新全部图。

数据来源
--------
results/real_sweep.csv   主实验：5 规模 × 10 档 α × 5 种子 × 2 算法
results/ablation.csv     消融实验（可选，不存在时跳过对应图）

输出
----
figures/
├── fig1_alpha_curves.png   各规模下覆盖率随 α 的变化（核心对比图）
├── fig2_gain_heatmap.png   改进版提升幅度热力图（N × α）
├── fig3_gain_vs_scale.png  提升幅度随规模的变化（按 α 分组）
├── fig4_iterations.png     同样时间内的迭代轮数（速度优势）
└── fig5_ablation.png       消融：各改动的独立贡献

用法
----
    python scripts/plot_results.py
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_CSV = os.path.join(PROJECT_ROOT, "results", "real_sweep.csv")
ABL_CSV = os.path.join(PROJECT_ROOT, "results", "ablation.csv")
RESTART_CSV = os.path.join(PROJECT_ROOT, "results", "restart_check.csv")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

# ---------------------------------------------------------------- 视觉规范
# 绿色系配色：基础版用浅绿（弱化），改进版用深绿（强调）。
# 全篇统一，避免每张图换一套颜色导致报告视觉不连贯。
C_BASE = "#9DBFB0"      # 灰绿：基础 ALNS（弱化，虚线）
C_IMPR = "#14503A"      # 深墨绿：改进 ALNS（强调，实线）
C_ACCENT = "#D98324"    # 橙：用于标注提升幅度
C_GRID = "#DCE6E0"
C_TEXT = "#2B3A33"

LABEL = {"alns": "基础 ALNS", "alns_improved": "改进 ALNS"}

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#9FB3A8",
    "axes.labelcolor": C_TEXT,
    "text.color": C_TEXT,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})


def _clean(ax, grid_axis="y"):
    """统一去掉上右边框、加淡网格。"""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, color=C_GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def load_real():
    """读主实验 CSV，按 (N, α, algo) 求多种子平均。"""
    with open(REAL_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{REAL_CSV} 是空的")

    agg = {}
    for r in rows:
        key = (int(r["N"]), round(float(r["alpha"]), 2), r["algo"])
        agg.setdefault(key, []).append(r)

    data = {}
    for (n, a, algo), rs in agg.items():
        k = len(rs)
        data[(n, a, algo)] = dict(
            covered=sum(int(x["covered"]) for x in rs) / k,
            iters=sum(int(x["iters"]) for x in rs) / k,
            task=int(rs[0]["task"]),
        )
    scales = sorted({k[0] for k in data})
    alphas = sorted({k[1] for k in data})
    return data, scales, alphas


# ---------------------------------------------------------------- 图 1
def fig1_alpha_curves(data, scales, alphas):
    """5 个规模各一个子图：覆盖率随 α 的变化。第 6 格放提升幅度。"""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    axes = axes.ravel()

    for i, n in enumerate(scales):
        ax = axes[i]
        for algo, color, ls, lw in (("alns", C_BASE, "--", 1.8),
                                    ("alns_improved", C_IMPR, "-", 2.2)):
            ys = [data[(n, a, algo)]["covered"] for a in alphas]
            ax.plot(alphas, ys, color=color, lw=lw, ls=ls, marker="o",
                    ms=4.0 if algo == "alns_improved" else 3.4,
                    label=LABEL[algo], zorder=3,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(f"N = {n}", pad=8, fontweight="bold")
        ax.set_xlabel("鲁棒系数 α")
        ax.set_ylabel("满足技能数")
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
        _clean(ax)

    # 第 6 格：提升幅度
    ax = axes[5]
    ramp = ["#CBE0D6", "#9DBFB0", "#4E8E72", "#1F6E4E", C_IMPR]
    for n, color in zip(scales, ramp):
        gains = []
        for a in alphas:
            b = data[(n, a, "alns")]["covered"]
            m = data[(n, a, "alns_improved")]["covered"]
            gains.append((m - b) / b * 100 if b else 0)
        ax.plot(alphas, gains, "o-", color=color, lw=1.9, ms=3.4,
                label=f"N={n}", markeredgecolor="white", markeredgewidth=0.5)
    ax.axhline(0, color="#9FB3A8", lw=0.9, ls="--", zorder=1)
    ax.set_title("改进版相对提升", pad=8, fontweight="bold")
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("提升幅度 (%)")
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    ax.legend(ncol=2, frameon=False, loc="upper left", fontsize=8)
    _clean(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=10.5)
    fig.suptitle("真实 DBLP 数据：两算法在各规模下的覆盖率对比",
                 fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.045, 1, 0.965])
    out = os.path.join(FIG_DIR, "fig1_alpha_curves.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  [ok] {os.path.relpath(out, PROJECT_ROOT)}")


# ---------------------------------------------------------------- 图 2
def fig2_gain_heatmap(data, scales, alphas):
    """提升幅度热力图：行=N，列=α。一眼看出哪里提升大。"""
    mat = np.zeros((len(scales), len(alphas)))
    for i, n in enumerate(scales):
        for j, a in enumerate(alphas):
            b = data[(n, a, "alns")]["covered"]
            m = data[(n, a, "alns_improved")]["covered"]
            mat[i, j] = (m - b) / b * 100 if b else 0

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    im = ax.imshow(mat, cmap="Greens", aspect="auto", vmin=0, vmax=max(mat.max(), 1))

    for i in range(len(scales)):
        for j in range(len(alphas)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > mat.max() * 0.55 else C_TEXT,
                    fontweight="bold" if v >= 5 else "normal")

    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:.1f}" for a in alphas])
    ax.set_yticks(range(len(scales)))
    ax.set_yticklabels([f"N={n}" for n in scales])
    ax.set_xlabel("鲁棒系数 α")
    ax.set_ylabel("规模 N")
    ax.set_title("改进版相对基础版的提升幅度 (%)", pad=12, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(alphas), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(scales), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.6)
    ax.tick_params(which="minor", length=0)

    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
    cb.set_label("提升幅度 (%)", fontsize=9)
    cb.outline.set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_gain_heatmap.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  [ok] {os.path.relpath(out, PROJECT_ROOT)}")


# ---------------------------------------------------------------- 图 3
def fig3_gain_vs_scale(data, scales, alphas):
    """提升幅度随规模的变化，按代表性 α 分组。体现规模效应。"""
    pick = [a for a in (0.1, 0.5, 0.9, 1.0) if a in alphas]
    colors = ["#C9E4D4", "#6FB694", "#2A7A5A", C_IMPR]

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for a, c in zip(pick, colors):
        gains = []
        for n in scales:
            b = data[(n, a, "alns")]["covered"]
            m = data[(n, a, "alns_improved")]["covered"]
            gains.append((m - b) / b * 100 if b else 0)
        ax.plot(scales, gains, "o-", color=c, lw=2.1, ms=6,
                label=f"α = {a:.1f}", markeredgecolor="white", markeredgewidth=1.0,
                zorder=3)

    ax.axhline(0, color="#9FB3A8", lw=0.9, ls="--", zorder=1)
    ax.set_xlabel("候选人数 N")
    ax.set_ylabel("改进版提升幅度 (%)")
    ax.set_title("提升幅度随规模与鲁棒强度的变化", pad=12, fontweight="bold")
    ax.set_xticks(scales)
    ax.legend(frameon=False, loc="upper left")
    _clean(ax)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_gain_vs_scale.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  [ok] {os.path.relpath(out, PROJECT_ROOT)}")


# ---------------------------------------------------------------- 图 4
def fig4_iterations(data, scales, alphas):
    """同样时间内的迭代轮数：双柱 + 倍数标注。

    轮数跨度很大（N=1000 时两万轮、N=5000 时八千轮、基础版只有八百轮），
    线性轴会把小值压成一条线，因此用对数轴。
    """
    base = [np.mean([data[(n, a, "alns")]["iters"] for a in alphas]) for n in scales]
    impr = [np.mean([data[(n, a, "alns_improved")]["iters"] for a in alphas]) for n in scales]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = np.arange(len(scales))
    w = 0.36
    ax.bar(x - w / 2, base, w, color=C_BASE, label="基础 ALNS", zorder=3, bottom=1)
    ax.bar(x + w / 2, impr, w, color=C_IMPR, label="改进 ALNS", zorder=3, bottom=1)

    for xi, b, m in zip(x, base, impr):
        ax.text(xi - w / 2, b * 1.12, f"{b:.0f}", ha="center", va="bottom",
                fontsize=8.2, color=C_TEXT)
        ax.text(xi + w / 2, m * 1.12, f"{m:.0f}", ha="center", va="bottom",
                fontsize=8.2, color=C_TEXT)
        ax.text(xi, max(b, m) * 3.2, f"{m / b:.1f}×", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=C_ACCENT)

    ax.set_yscale("log")
    ax.set_ylim(300, max(impr) * 12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in scales])
    ax.set_ylabel("迭代轮数（对数刻度）")
    ax.set_title("同等时间预算下可完成的迭代轮数", pad=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    _clean(ax)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_iterations.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  [ok] {os.path.relpath(out, PROJECT_ROOT)}")


# ---------------------------------------------------------------- 图 5
def fig5_ablation():
    """消融：左图各改动贡献，右图确认提升的真正来源。

    左图回答「四处改动各自值多少分」，右图回答「分数是从哪来的」。
    右图是关键：裁剪 + 永不重启就已经拿到全部提升，说明收益来自
    「同等时间下收敛得更深」，而不是新算子或重启策略。
    """
    has_abl = os.path.exists(ABL_CSV)
    has_rst = os.path.exists(RESTART_CSV)
    if not (has_abl or has_rst):
        print("  [skip] 没有消融数据，跳过")
        return

    n_panels = int(has_abl) + int(has_rst)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.2))
    if n_panels == 1:
        axes = [axes]

    k = 0
    # ---- 左：各改动贡献
    if has_abl:
        ax = axes[k]; k += 1
        with open(ABL_CSV, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        agg = {}
        for r in rows:
            agg.setdefault((r["variant"], round(float(r["alpha"]), 2)), []).append(int(r["covered"]))
        mean = {key: sum(v) / len(v) for key, v in agg.items()}

        order = ["base", "clip_only", "-multistart", "-polish", "-newops", "full"]
        names = {"base": "基础ALNS", "clip_only": "仅裁剪", "-multistart": "去多起点",
                 "-polish": "去精修", "-newops": "去新算子", "full": "完整改进版"}
        order = [o for o in order if any((o, a) in mean for a in (0.5, 1.0))]
        alphas_here = sorted({key[1] for key in mean})

        x = np.arange(len(order))
        w = 0.8 / max(len(alphas_here), 1)
        palette = {0.5: "#A8D8BF", 1.0: C_IMPR}
        for i, a in enumerate(alphas_here):
            vals = [mean.get((o, a), 0) for o in order]
            pos = x - 0.4 + w / 2 + i * w
            ax.bar(pos, vals, w * 0.92, color=palette.get(a, "#6FB694"),
                   label=f"α = {a:.1f}", zorder=3)
            for p, v in zip(pos, vals):
                ax.text(p, v * 1.005, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7.6, color=C_TEXT)

        ax.set_xticks(x)
        ax.set_xticklabels([names.get(o, o) for o in order], fontsize=8.6, rotation=18)
        ax.set_ylabel("满足技能数（5 种子平均）")
        ax.set_title("(a) 各改动的独立贡献", pad=10, fontweight="bold")
        ax.set_ylim(0, max(mean.values()) * 1.22)
        ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)
        _clean(ax)

    # ---- 右：真正的来源
    if has_rst:
        ax = axes[k]
        with open(RESTART_CSV, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        agg = {}
        for r in rows:
            agg.setdefault(r["variant"], []).append(int(r["covered"]))
        mean = {key: sum(v) / len(v) for key, v in agg.items()}

        order = ["base", "clip_no_restart", "clip_restart_reset"]
        names = {"base": "基础ALNS\n(不裁剪)", "clip_no_restart": "裁剪\n+永不重启",
                 "clip_restart_reset": "裁剪\n+重启并重置温度"}
        colors = [C_BASE, C_IMPR, "#2A5F49"]
        vals = [mean.get(o, 0) for o in order]

        bars = ax.bar(range(len(order)), vals, 0.56, color=colors, zorder=3)
        base_v = vals[0]
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(i, v * 1.005, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold", color=C_TEXT)
            if i > 0 and base_v:
                ax.text(i, v * 0.5, f"{(v-base_v)/base_v*100:+.1f}%", ha="center",
                        va="center", fontsize=10, color="white", fontweight="bold")

        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([names[o] for o in order], fontsize=8.8)
        ax.set_ylabel("满足技能数（5 种子平均）")
        ax.set_title("(b) 提升来自裁剪，而非重启策略", pad=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.16)
        _clean(ax)

    fig.suptitle("消融实验：N=3000，α=1.0", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "fig5_ablation.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  [ok] {os.path.relpath(out, PROJECT_ROOT)}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    print("读取数据并绘图：")
    data, scales, alphas = load_real()
    fig1_alpha_curves(data, scales, alphas)
    fig2_gain_heatmap(data, scales, alphas)
    fig3_gain_vs_scale(data, scales, alphas)
    fig4_iterations(data, scales, alphas)
    fig5_ablation()
    print(f"\n全部图已输出到 {FIG_DIR}")


if __name__ == "__main__":
    main()