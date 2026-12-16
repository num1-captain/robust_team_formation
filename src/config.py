# -*- coding: utf-8 -*-
"""
实验统一配置
============

把所有脚本用到的参数集中在这里，避免各脚本各自写一套、后期对不上。

唯一数据源：真实 DBLP 作者-技能表（data/DBLP_DataSet.txt，5641 位作者）。
合成数据已全部弃用，因此这里只保留真实数据实验的配置。

规模梯度受真实数据人数限制取 1000–5000 五档；α 取十档。
"""

import os

# 让脚本能直接 import src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 鲁棒系数十档（课件要求 α = 0.1 … 1.0）
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ---------------------------------------------------------------- 真实数据实验
#
# 数据为 data/DBLP_DataSet.txt（5641 位作者、3887 个技能）。
# 规模上限受真实数据人数限制，因此梯度取 1000–5000 五档。
REAL_SCALES = [1000, 2000, 3000, 4000, 5000]

# 每个规模的时间预算（秒）。真实实例的任务技能只有 6 人左右持有，
# 但仍按规模递增给时间，保证收敛程度可比。
REAL_TIME = {1000: 15, 2000: 20, 3000: 25, 4000: 35, 5000: 50}

REAL_SEEDS = [1, 2, 3, 4, 5]


def build_real(n: int, alpha: float, seed: int = 1):
    """按统一配置构造真实数据实例。"""
    from src.real_data import build_real_instance
    return build_real_instance(n, alpha, seed=seed)