# -*- coding: utf-8 -*-
"""
公共层：中性补人算子
====================

这个文件不属于任何一个算法，它是四个人共用的**零件**：

- 贪心方向的同学：从空团队开始反复调用它，得到经典贪心；
- ALNS 方向的同学：用作初始解构造，以及每轮破坏之后的修复算子。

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

为什么它是中性的
----------------
这里只有一条确定的规则，没有任何随机化策略、没有删除、没有替换、没有重启，
所以它本身不构成“一个算法”的创新点；谁都可以把它当作起点。

接口
----
fill(inst)                  → 从空团队补到人数上限 h 与成本预算 B 内（= 经典贪心的完整解）
fill(inst, base)            → 从已有团队续补（ALNS 修复用）
fill(inst, base, banned={}) → 刚被拆掉的人效率打折，防止原样补回

预算处理：每步只在「买得起」的人里挑（已花成本 + c_i ≤ B），
所以任何由它构造的团队天然满足 Σc_i ≤ B 与 |X'| ≤ h。
"""

import time
from typing import Dict, List, Optional, Set

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts,
                       marginal_gain, progress_gain)


PROGRESS_EPS = 1e-3          # 进度项权重，必须远小于真实得分增量
BAN_RATIO = 0.5              # 被拆掉的成员重新入选时的效率折扣


def _pick(inst: TeamInstance, cov: Dict[int, int], chosen: Set[int],
          rng=None, topk: int = 1, banned: Optional[Set[int]] = None,
          ban_ratio: float = BAN_RATIO,
          spent: float = 0.0) -> Optional[int]:
    """按效率选一个候选人。找不到可推进的人时返回 None。

    spent 是团队已花掉的钱；预算招不下的人直接跳过。
    """
    best = []
    budget = inst.budget
    for i in range(inst.n):
        if i in chosen:
            continue
        if budget is not None and spent + inst.cost[i] > budget + 1e-6:
            continue                        # 买不起，跳过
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


def fill(inst: TeamInstance, base: Optional[List[int]] = None, rng=None,
         topk: int = 1, banned: Optional[Set[int]] = None) -> TeamSol:
    """在人数预算内，从 base 出发按效率补人，直到补不动或补满。

    Parameters
    ----------
    base : list or None
        已有团队。None 表示从空团队开始。
    topk : int
        每步在前 topk 名里随机取一个（topk=1 即确定性贪心）。
    banned : set or None
        这些候选人效率打折（ALNS 修复时避免原样补回）。
    """
    t0 = time.time()

    capacity = inst.max_size if inst.max_size is not None else inst.n
    team: List[int] = list(base) if base else []
    chosen: Set[int] = set(team)
    cov = coverage_counts(inst, team) if team else {k: 0 for k in inst.task}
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
