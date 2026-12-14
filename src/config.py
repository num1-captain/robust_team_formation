# -*- coding: utf-8 -*-
"""
实验统一配置
============

把所有脚本用到的参数集中在这里，避免各脚本各自写一套、后期对不上。

自相似规模设计
--------------
难点在于：如果只是把 N 从 1000 加到 10000，而技能池和任务规模不变，
候选池会变"稠密"——每个技能都有更多人会，覆盖越来越容易，
大 N 时所有算法都是满分，实验又失去区分度（实测 N=10000 时贪心直接 50/50 满分）。

因此规模放大时，技能池、任务规模、预算都按同一比例放大：

    m     = N / 2        （技能池）
    |T|   = N / 20       （任务技能数，下限 50）
    h     = N / 100      （人数预算，下限 6）
    avg_skills = 40       （每人技能数，固定）

这样每一档都是"同一个形状的实例放大"，难度（贪心覆盖率）稳定在 20–24%，
四个算法之间的差距才可比。

实测（α=1.0, seed=1）：三档覆盖率分别 24% / 23% / 24% / 22% / 20%。
"""

import os
import sys

# 让脚本能直接 import src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scale_params(n: int) -> dict:
    """规模 N 对应的自相似参数。"""
    return dict(
        n=n,
        m=max(100, n // 2),
        task_size=max(50, n // 20),
        budget=max(6, n // 100),
    )


# 规模梯度（课件要求 N = 1000 … 10000）
SCALES = [1000, 2000, 3000, 5000, 10000]

# 鲁棒系数十档（课件要求 α = 0.1 … 1.0）
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# 生成器公共参数
GEN_KW = dict(zipf_s=1.0, avg_skills=40, task_mode="medium")

# ALNS 按规模分配的时间预算（秒）。大 N 单轮更贵，给更多时间，
# 但整体上限控制在 60 秒内，保证整个扫描能跑完。
ALNS_TIME = {1000: 15, 2000: 20, 3000: 25, 5000: 40, 10000: 60}
ALNS_ITER = 300
ALNS_SEED = 7


def build_instance(n: int, alpha: float, seed: int = 1):
    """按统一配置生成一个实例并应用 α。"""
    from src.generator import generate_instance
    from src.instance import apply_alpha

    p = scale_params(n)
    inst = generate_instance(
        f"n{n}_a{alpha:g}_s{seed}",
        n=p["n"], m=p["m"],
        task_size=p["task_size"],
        seed=seed,
        **GEN_KW,
    )
    apply_alpha(inst, alpha)
    inst.max_size = p["budget"]
    return inst


# ---------------------------------------------------------------- 真实数据实验
#
# 数据为 data/DBLP_DataSet.txt（5641 位作者、3887 个技能）。
# 规模上限受真实数据人数限制，因此梯度取 1000–5000 五档。
REAL_SCALES = [1000, 2000, 3000, 4000, 5000]

# 每个规模的时间预算（秒）。真实实例的技能集只有 6 人左右持有，
# 单轮修复比合成实例便宜，但仍按规模递增给时间，保证收敛程度可比。
REAL_TIME = {1000: 15, 2000: 20, 3000: 25, 4000: 35, 5000: 50}

REAL_SEEDS = [1, 2, 3, 4, 5]


def build_real(n: int, alpha: float, seed: int = 1):
    """按统一配置构造真实数据实例。"""
    from src.real_data import build_real_instance
    return build_real_instance(n, alpha, seed=seed)
