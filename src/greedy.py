# -*- coding: utf-8 -*-
"""
基础贪心（基线）
================

规则
----
在人数预算内，每一轮从团队外挑**单位成本边际得分最高**的候选人：

    效率 i = (本次新增的满足权重 + 0.001 × 推进的需求进度) / c_i

为什么要区分“得分”和“进度”
--------------------------
鲁棒要求下，一个技能要 2 个人才算“满足”。所以第一个人进来时，
得分增量为 0——他只是把覆盖人数从 0 推到 1，技能仍然不算达标。
如果只看得分，这类人会被完全忽略，团队连第一步都走不出去。

因此用得分作主项、进度作微小的次项（权重 0.001）：优先选真正能“达标”的人，
但在没有可达标的人时，仍然会推进那些只差一步的技能。

这个 0.001 不是随手取的——它必须远小于任何真实的得分增量（权重量级为 1），
否则会喧宾夺主，让算法变成“只管铺开不管达标”。

为什么这里的贪心会出错
----------------------
“每轮取局部最优”在预算受限时是危险的：一个便宜但只能满足 1 个技能的人，
可能占掉名额，导致后面更关键、但需要多人配合的技能没位置。
预算越紧、鲁棒要求越高，这种短视的代价越大——这也是本实验的核心观察。
"""

import time
from typing import Dict, List, Optional, Set

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts,
                       marginal_gain, progress_gain)


PROGRESS_EPS = 1e-3          # 进度项权重，必须远小于真实得分增量


def _pick(inst: TeamInstance, cov: Dict[int, int], chosen: Set[int],
          rng=None, topk: int = 1, banned: Optional[Set[int]] = None,
          ban_ratio: float = 0.5, spent: float = 0.0) -> Optional[int]:
    """按效率选一个候选人。找不到可推进的人时返回 None。

    spent 是团队已花掉的钱，预算招不下的人直接跳过。
    """
    best = []
    budget = inst.budget
    for i in range(inst.n):
        if i in chosen:
            continue
        if budget is not None and spent + inst.cost[i] > budget + 1e-6:
            continue
        g = marginal_gain(inst, cov, i)
        p = progress_gain(inst, cov, i)
        if g <= 0 and p == 0:
            continue
        score = (g + PROGRESS_EPS * p) / inst.cost[i]
        if banned and i in banned:
            score *= ban_ratio
        best.append((score, g, p, i))

    if not best:
        return None

    best.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))
    if topk > 1 and rng is not None:
        return rng.choice(best[:min(topk, len(best))])[3]
    return best[0][3]


def greedy_team(inst: TeamInstance, rng=None, topk: int = 1,
                banned: Optional[Set[int]] = None) -> TeamSol:
    """预算受限基础贪心。

    Parameters
    ----------
    banned : set or None
        这些候选人效率打折（ALNS 修复时用来避免原样补回）。
    """
    t0 = time.time()

    capacity = inst.max_size if inst.max_size is not None else inst.n

    team: List[int] = []
    chosen: Set[int] = set()
    cov = {k: 0 for k in inst.task}
    spent = 0.0

    while len(team) < capacity:
        i = _pick(inst, cov, chosen, rng, topk, banned, spent=spent)
        if i is None:
            break
        team.append(i)
        chosen.add(i)
        spent += inst.cost[i]
        for k in inst.skills[i]:
            if k in cov:
                cov[k] += 1

    return evaluate(inst, team, time.time() - t0, len(team))


def greedy_from(inst: TeamInstance, base: List[int], rng=None, topk: int = 1,
                banned: Optional[Set[int]] = None) -> TeamSol:
    """从已有团队出发，继续按贪心补到预算上限。"""
    t0 = time.time()

    capacity = inst.max_size if inst.max_size is not None else inst.n
    team = list(base)
    chosen = set(team)
    cov = coverage_counts(inst, team)
    spent = sum(inst.cost[i] for i in team)

    while len(team) < capacity:
        i = _pick(inst, cov, chosen, rng, topk, banned, spent=spent)
        if i is None:
            break
        team.append(i)
        chosen.add(i)
        spent += inst.cost[i]
        for k in inst.skills[i]:
            if k in cov:
                cov[k] += 1

    return evaluate(inst, team, time.time() - t0, len(team))
