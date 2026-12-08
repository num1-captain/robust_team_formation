# -*- coding: utf-8 -*-
"""
基础贪心（基线）
================

规则
----
每一步从尚未加入团队的候选人中，选出**单位成本新增有效覆盖**最高的一位：

    效率 i = Σ_{k ∈ S_i, 仍缺人手的技能} 1  /  c_i

其中“有效”指该技能当前的覆盖人数还没达到 req(k)。
一个技能无论缺 1 人还是缺 2 人，选一位持有者都只贡献 1 点，
因此这里的收益是“补缺口数”，而不是“持有技能总数”。

选入后更新缺口，重复直到所有技能满足需求，或没有候选人能再补缺口（此时判为不可行）。

这是加权集合覆盖的经典贪心（Chvátal 1979 的比率规则），
在团队形成文献中常作为基线（RareFirst / MinCost 类算法的基础形态）。

为什么还要一个 naive 版本
-------------------------
`naive_team` 只按 req=1 求解，即**完全不考虑鲁棒要求**，
模拟“传统团队组建不考虑容错”的实际做法。
它在鲁棒约束下的缺口率，正是“为什么需要鲁棒算法”的直接证据：
成本更低、但团队是脆弱的，关键成员一走技能就断档。
"""

import time
from typing import Dict, List, Optional

from .instance import TeamInstance, coverage_counts


class TeamResult:
    """团队求解结果。"""

    __slots__ = ("team", "cost", "size", "feasible", "shortage",
                 "coverage", "elapsed", "steps")

    def __init__(self, team, cost, feasible, shortage, coverage, elapsed, steps):
        self.team = team                # 成员编号
        self.cost = cost                # 总成本
        self.size = len(team)           # 团队规模
        self.feasible = feasible        # 是否满足全部需求
        self.shortage = shortage        # 未满足的技能缺口
        self.coverage = coverage        # 各技能覆盖人数
        self.elapsed = elapsed          # 耗时（秒）
        self.steps = steps              # 迭代步数

    def __repr__(self) -> str:
        return (f"TeamResult(size={self.size}, cost={self.cost:.1f}, "
                f"{'可行' if self.feasible else '缺口 ' + str(len(self.shortage))}, "
                f"{self.elapsed:.3f}s)")


def _solve_by_ratio(inst: TeamInstance, req: Dict[int, int]) -> TeamResult:
    """按“单位成本补缺口”规则求解，req 指定每个技能需要的覆盖人数。"""
    t0 = time.time()

    skills = inst.skills
    cost = inst.cost
    n = inst.n

    remaining = {k: req.get(k, 1) for k in inst.task if req.get(k, 1) > 0}
    # 只保留还有缺口的技能，后续只对这些技能判断
    need_cnt = sum(remaining.values())

    team: List[int] = []
    chosen = [False] * n
    steps = 0

    while need_cnt > 0:
        best_i = -1
        best_score = 0.0
        best_gain = 0

        for i in range(n):
            if chosen[i]:
                continue
            g = 0
            for k in skills[i]:
                if remaining.get(k, 0) > 0:
                    g += 1
            if g == 0:
                continue
            score = g / cost[i]
            # 平手时：效率相同取收益更大者，再取编号更小者，保证可复现
            if (score > best_score + 1e-12
                    or (abs(score - best_score) <= 1e-12 and g > best_gain)):
                best_score = score
                best_i = i
                best_gain = g

        if best_i < 0:
            break                       # 无法再补缺口

        team.append(best_i)
        chosen[best_i] = True
        steps += 1

        for k in skills[best_i]:
            if remaining.get(k, 0) > 0:
                remaining[k] -= 1
                need_cnt -= 1

    cov = coverage_counts(inst, team)
    full_req = {k: inst.req.get(k, 1) for k in inst.task}
    shortage = {k: full_req[k] - cov[k] for k in inst.task if cov[k] < full_req[k]}

    return TeamResult(
        team=team,
        cost=sum(cost[i] for i in team),
        feasible=not shortage,
        shortage=shortage,
        coverage=cov,
        elapsed=time.time() - t0,
        steps=steps,
    )


def greedy_team(inst: TeamInstance) -> TeamResult:
    """基础贪心：按实例自身的鲁棒需求 req 求解。

    这是与改进算法、分支限界同台比较的**公平基线**：
    同样满足鲁棒约束，比的是成本与团队规模。
    """
    return _solve_by_ratio(inst, inst.req)


def naive_team(inst: TeamInstance) -> TeamResult:
    """不考虑鲁棒的传统做法：所有技能只要求 1 人覆盖。

    返回值中的 feasible / shortage 仍按实例真实的 req 判定，
    因此可以直接看出“普通团队”在容错要求下的缺口。
    """
    return _solve_by_ratio(inst, {k: 1 for k in inst.task})
