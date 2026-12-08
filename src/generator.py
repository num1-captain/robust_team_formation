# -*- coding: utf-8 -*-
"""
合成实例生成器
==============

为什么需要合成数据
------------------
真实 DBLP 经过标准预处理（作者 ≥3 篇论文、技能 = 出现在 ≥2 篇标题中的词）
通常只剩 2 000–2 500 名专家，无法覆盖 N = 1000 … 10000 的规模梯度。
因此采用“真实数据做案例 + 合成数据做规模扫描”的双轨方案。

技能分布：幂律重尾
------------------
真实专家网络中技能流行度服从**幂律重尾**（Addanki & Durga, RAIT 2023 对 DBLP
的实证结论）：少数技能有成千上万名专家，大量技能只有一两个人会。

生成时用 Zipf 分布刻画：

    w_k ∝ 1 / k^s,   k = 1 … M

s 越大越重尾。s = 0 退化为技能均匀（这正是 OR-Library 那类合成实例的特征，
也是“贪心几乎总是最优”的根源）。

技能持有者数量由流行度分配：

    h_k = 2 + ⌊(剩余槽位) · w_k / Σw⌋

下限取 2，保证在 α = 1（全部技能要求备份）时实例仍然可行——
否则大量任务会直接无解，实验无法进行。

候选人与技能的连边
------------------
用“技能驱动”的方式生成，而不是给每人随机抽技能：

1. 每个候选人 i 有容量 d_i（该人能提供的技能数）；
2. 按**稀有技能优先**的顺序处理每个技能，从还有容量的候选人中随机抽 h_k 个。

稀有技能先处理，保证它们有充足的选择余地；
若反过来先处理热门技能，容量会被抢光，稀有技能将无人可抽，
导致大量实例不可行。这个顺序是生成器的关键。

成本模型
--------
    c_i = base + per_skill · |S_i| + ε

技能越多的人越贵（符合“多面手薪资更高”的直觉），但单位技能成本更低，
从而迫使算法在“雇一个多面手”与“雇几个专才”之间做取舍。
ε 为均值 0 的噪声，制造个体差异。
"""

import json
import os
from typing import Dict, List, Optional

import random

from .instance import TeamInstance


def _allocate_holders(m: int, total_slots: int, s: float, n: int) -> List[int]:
    """按 Zipf(s) 权重把 total_slots 个技能槽位分配到 m 个技能上。

    关键约束：
    - 每个技能至少 2 个持有者（否则 α=1 时直接不可行）；
    - 每个技能至多 n 个持有者（不可能超过候选人总数）。

    Zipf 的头部极重：m=500、s=1 时排第一的技能理论值可达总槽位的 16%，
    若 m 较小而 total_slots 较大，会超过候选人数 n，必须截断后重新分配，
    否则容量会被头部技能榨干，尾部大量技能一个持有者都分不到。
    """
    if m <= 0:
        return []

    lo = 2
    hi = max(lo, min(n, total_slots))
    if lo * m > total_slots:
        # 槽位不足以让每个技能都有 2 人，退化为均分
        lo = max(1, total_slots // m)
        hi = lo
        return [lo] * m

    if s <= 0:
        w = [1.0] * m
    else:
        w = [1.0 / ((k + 1) ** s) for k in range(m)]
    tw = sum(w)

    h = [min(hi, max(lo, int(round(total_slots * wi / tw)))) for wi in w]

    # 把截断造成的差额补回 / 扣除
    diff = total_slots - sum(h)

    while diff > 0:
        cand = [k for k in range(m) if h[k] < hi]
        if not cand:
            break
        for k in sorted(cand, key=lambda x: -w[x]):
            if diff == 0:
                break
            add = min(diff, hi - h[k])
            h[k] += add
            diff -= add

    while diff < 0:
        cand = [k for k in range(m) if h[k] > lo]
        if not cand:
            break
        for k in sorted(cand, key=lambda x: w[x]):
            if diff == 0:
                break
            sub = min(-diff, h[k] - lo)
            h[k] -= sub
            diff += sub

    return h


def generate_instance(name: str,
                      n: int,
                      m: int,
                      zipf_s: float = 1.0,
                      avg_skills: int = 20,
                      task_size: int = 20,
                      task_mode: str = "mixed",
                      n_clusters: int = 0,
                      cluster_purity: float = 0.85,
                      cost_base: float = 100.0,
                      cost_per_skill: float = 80.0,
                      cost_noise: float = 30.0,
                      seed: int = 0) -> TeamInstance:
    """生成一个合成鲁棒团队形成实例。

    Parameters
    ----------
    name : str
    n : int
        候选人数量 N。
    m : int
        技能总数 M。
    zipf_s : float
        技能流行度幂律指数。0 = 均匀；1.0 = 典型重尾；1.5 = 极重尾。
    avg_skills : int
        候选人平均具备的技能数。
    task_size : int
        任务要求的技能数。
    task_mode : {'easy', 'hard', 'mixed', 'medium'}
        任务技能取法：easy 取热门，hard 取稀有，mixed 各取一半，medium 取中等稀有。
    n_clusters : int
        技能簇数量。0 表示不启用簇结构（技能之间彼此独立）。
        启用后技能被均分到若干簇，候选人主要具备本簇技能，模拟
        “会深度学习的人通常也会 Python 和 TensorFlow”这种真实的技能相关性。
    cluster_purity : float
        候选人技能落在本簇内的比例目标（0.85 表示绝大部分技能来自主簇）。
    cost_base, cost_per_skill, cost_noise : float
        成本模型参数。
    seed : int
        随机种子。

    Returns
    -------
    TeamInstance

    Notes
    -----
    为什么要引入技能簇
    ------------------
    如果技能之间完全独立（随机连边），随机集合覆盖实例上的贪心几乎总是最优——
    实测 200 次随机化多起点搜索都无法改进贪心解一步。这种情况下四个算法会给出
    完全相同的成本，实验没有任何区分度。

    真实专家网络的技能是**成簇**的：同一领域内的技能高度相关，跨领域基本不重叠。
    于是“任务需要 5 个领域”就变成“从 5 个互不重叠的人才池里各挑专家”，
    组合决策变得真实，贪心的局部选择才会出错。
    """
    rng = random.Random(seed)

    # ---------- 1. 候选人容量 d_i ----------
    # 均匀取 [1, 2·avg_skills − 1]，均值约为 avg_skills
    lo = max(1, avg_skills // 2)
    hi = max(lo + 1, 2 * avg_skills - lo)
    cap0 = [rng.randint(lo, hi) for _ in range(n)]
    total_slots = sum(cap0)

    # ---------- 2. 技能持有者数量 h_k ----------
    h = _allocate_holders(m, total_slots, zipf_s, n)

    # ---------- 2.5 技能簇与候选人主簇 ----------
    if n_clusters and n_clusters > 0:
        cluster_of = [k * n_clusters // m for k in range(m)]
        primary = [rng.randrange(n_clusters) for _ in range(n)]
    else:
        cluster_of = None
        primary = None

    # ---------- 3. 连边：稀有技能优先 ----------
    cap = cap0[:]
    skills: List[set] = [set() for _ in range(n)]
    holders: List[set] = [set() for _ in range(m)]

    pool = [i for i in range(n) if cap[i] > 0]

    for k in sorted(range(m), key=lambda x: h[x]):     # 稀有技能先处理
        need = h[k]
        if not pool:
            break

        if cluster_of is not None:
            # 优先从“主簇 == 本技能所属簇”的人里抽
            c = cluster_of[k]
            same = [i for i in pool if primary[i] == c]
            if len(same) >= need:
                chosen = rng.sample(same, need)
            elif same:
                chosen = list(same)
                rest = [i for i in pool if primary[i] != c]
                take = min(need - len(chosen), len(rest))
                chosen += rng.sample(rest, take)
                if len(chosen) < need:              # 连跨簇都不够，只能重复分配
                    chosen += rng.sample(pool, min(need - len(chosen), len(pool)))
            else:
                chosen = rng.sample(pool, min(need, len(pool)))
        else:
            take = min(need, len(pool))
            chosen = rng.sample(pool, take)

        for i in chosen:
            skills[i].add(k)
            holders[k].add(i)
            cap[i] -= 1
        # 重建可用池：容量耗尽者必须立即移出，否则会被重复抽中导致容量变负
        pool = [i for i in pool if cap[i] > 0]

    # ---------- 4. 成本 ----------
    cost = []
    for i in range(n):
        c = cost_base + cost_per_skill * len(skills[i]) + rng.gauss(0, cost_noise)
        cost.append(max(1.0, round(c, 2)))

    # ---------- 5. 任务技能 ----------
    avail = [k for k in range(m) if len(holders[k]) >= 2]
    if len(avail) < task_size:
        task_size = len(avail)

    by_rarity = sorted(avail, key=lambda k: (len(holders[k]), k))
    if task_mode == "clustered" and cluster_of is not None:
        # 每个簇各取几个“中等稀有”的技能，保证任务横跨多个领域。
        # 这样团队必须由不同领域的人拼起来，跨领域互不重叠，
        # 组合决策才真实——贪心的局部最优陷阱也因此出现。
        per = max(1, task_size // n_clusters)
        task = []
        for c in range(n_clusters):
            cand = [k for k in avail if cluster_of[k] == c]
            if not cand:
                continue
            cand.sort(key=lambda k: (len(holders[k]), k))
            mid = len(cand) // 2
            start = max(0, min(len(cand) - per, mid - per // 2))
            task.extend(cand[start:start + per])
        task = task[:task_size]
    elif task_mode == "hard":
        task = by_rarity[:task_size]
    elif task_mode == "easy":
        task = by_rarity[-task_size:]
    elif task_mode == "medium":
        # 取“中等稀有”的技能：持有人数位于中位数附近（通常十几到几十人）。
        # 这档最能让 α 产生真实代价——太热门的技能人人都会，双人覆盖不花钱；
        # 太稀有的技能只有两三个人会，req=2 直接把可选范围锁死。
        mid = len(by_rarity) // 2
        start = max(0, min(len(by_rarity) - task_size, mid - task_size // 2))
        task = by_rarity[start:start + task_size]
    else:                                    # mixed
        half = task_size // 2
        rare_part = by_rarity[:half]
        popular_part = by_rarity[-(task_size - half):]
        task = sorted(set(rare_part + popular_part))
    task = rng.sample(task, min(task_size, len(task)))

    return TeamInstance(
        name=name,
        n=n,
        m=m,
        skills=skills,
        holders=holders,
        cost=cost,
        task=sorted(task),
        req={k: 1 for k in task},            # 默认基础版本，由 apply_alpha 调整
        weight={k: 1.0 for k in task},
    )


# ---------------------------------------------------------------------------
# 实例持久化
# ---------------------------------------------------------------------------
def save_instance(inst: TeamInstance, path: str) -> None:
    """保存为 JSON（技能集合较多，用列表存储，体积可接受）。"""
    data = {
        "name": inst.name,
        "n": inst.n,
        "m": inst.m,
        "skills": [sorted(s) for s in inst.skills],
        "cost": inst.cost,
        "task": inst.task,
        "req": {str(k): v for k, v in inst.req.items()},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_instance(path: str) -> TeamInstance:
    """从 JSON 读取实例。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    n, m = data["n"], data["m"]
    skills = [set(s) for s in data["skills"]]
    holders: List[set] = [set() for _ in range(m)]
    for i, ss in enumerate(skills):
        for k in ss:
            holders[k].add(i)

    return TeamInstance(
        name=data["name"],
        n=n,
        m=m,
        skills=skills,
        holders=holders,
        cost=data["cost"],
        task=data["task"],
        req={int(k): v for k, v in data["req"].items()},
        weight={int(k): v for k, v in data.get("weight", {}).items()},
        max_size=data.get("max_size"),
    )


def describe(inst: TeamInstance) -> Dict:
    """输出实例的结构统计，用于检查生成质量。"""
    hcounts = [len(h) for h in inst.holders]
    avail = [c for c in hcounts if c > 0]
    avail.sort()

    def pct(p):
        if not avail:
            return 0
        idx = min(len(avail) - 1, int(p * len(avail)))
        return avail[idx]

    skill_sizes = [len(s) for s in inst.skills]
    return {
        "n": inst.n,
        "m": inst.m,
        "avg_skills": sum(skill_sizes) / inst.n,
        "holder_min": avail[0] if avail else 0,
        "holder_p50": pct(0.5),
        "holder_p90": pct(0.9),
        "holder_max": avail[-1] if avail else 0,
        "task_size": len(inst.task),
        "task_min_holders": min((len(inst.holders[k]) for k in inst.task), default=0),
        "zero_holder_skills": sum(1 for c in hcounts if c == 0),
    }
