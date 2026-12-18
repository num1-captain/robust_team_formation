# -*- coding: utf-8 -*-
"""
预算受限的鲁棒团队形成：问题模型
================================

问题定义
--------
给定：

- 候选人池 X = {1, …, N}，每人具备技能集合 S_i ⊆ K、雇佣成本 c_i；
- 任务技能集合 T ⊆ K，权重 w_k；
- 鲁棒要求 req(k) ∈ {1, 2}：技能 k 至少需要几位成员覆盖；
- 团队人数上限 h、总成本预算 B。

求 X' ⊆ X，|X'| ≤ h 且 Σ_{i∈X'} c_i ≤ B，使得

    max  Σ_{k ∈ T} w_k · [ 覆盖人数(k) ≥ req(k) ]

即：**在人数与成本预算内，尽可能多地满足技能需求**。
满足数量相同时，总成本更低者优先。

为什么要同时有两条约束（成本预算不是可有可无的）
------------------------------------------------
只有人数上限 h 时，成本根本不进入目标函数，只当同分时的次级指标。
实测这个漏洞很大：把补人规则从“单位成本效率”换成“只看得分增量”，
N=3000、α=0.5 的得分从 32 直接抬到 53，成本从 8593 涨到 38733——
也就是说，**谁不理会成本谁就赢**，而“最小成本”“预算受限”这些说法全落空，
四个算法也失去可比性（改进贪心那点优势不过是多花了 2 倍的钱）。

加上 Σ c_i ≤ B 之后，成本真正进入约束：想多覆盖就得在预算内腾挪，
“每块钱买多少覆盖”才有意义，算法之间的差异也才是算法差异而不是花钱差异。
预算取 B = 0.5 · h · 候选人平均成本，恰好卡在“效率贪心刚好用得起”的位置。

为什么是这个模型
----------------
最初的写法是“覆盖全部技能 + 最小成本”。实测发现它退化成纯加权集合覆盖：
按单位成本补缺口的贪心几乎总是最优，200 次随机化多起点搜索都无法改进它一步，
四个算法给出完全相同的成本，实验没有任何区分度。

加人数上限后暴露出另一个问题：如果仍要求“覆盖全部技能”，那人数下限就是
贪心解的规模，预算只能取这一个值，再小就无解，约束等于没加。

让预算真正起作用的前提是**允许放弃部分技能**——这正是现实中团队组建的样子：
名额有限，只能挑最关键的技能先满足。于是目标从“最小成本覆盖全部”
变为“预算内最大化满足”。

鲁棒要求 req(k)=2 的意义
------------------------
技能 k 需要 2 人覆盖，等于说这个人必须有人能替补。
它把“一个人顺带满足一个技能”变成“一个人不够，得两个”——
这在预算紧张时是实打实的代价，也是本模型中 α 能把算法差距放大的原因。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import time


@dataclass
class TeamInstance:
    """一个预算受限的鲁棒团队形成实例。

    Attributes
    ----------
    name : str
    n : int
        候选人数量 N。
    m : int
        技能总数 M。
    skills : List[Set[int]]
        skills[i] = 候选人 i 具备的技能集合。
    holders : List[Set[int]]
        holders[k] = 具备技能 k 的候选人集合。
    cost : List[float]
        每个候选人的雇佣成本。
    task : List[int]
        任务需要的技能列表。
    req : Dict[int, int]
        每个任务技能所需的覆盖人数（1 或 2）。
    weight : Dict[int, float]
        每个任务技能的权重（默认 1.0）。
    max_size : int or None
        团队人数预算 h。None 表示不限制。
    budget : float or None
        团队成本预算 B：总成本 Σ_{i∈X'} c_i ≤ B。None 表示不限制。
    """

    name: str
    n: int
    m: int
    skills: List[Set[int]] = field(default_factory=list)
    holders: List[Set[int]] = field(default_factory=list)
    cost: List[float] = field(default_factory=list)
    task: List[int] = field(default_factory=list)
    req: Dict[int, int] = field(default_factory=dict)
    weight: Dict[int, float] = field(default_factory=dict)
    max_size: Optional[int] = None
    budget: Optional[float] = None

    # ---------- 便捷属性 ----------
    @property
    def total_req(self) -> int:
        return sum(self.req.get(k, 1) for k in self.task)

    @property
    def scarce_skills(self) -> List[int]:
        """任务技能按持有者人数升序（最稀有的在前）。"""
        return sorted(self.task, key=lambda k: (len(self.holders[k]), k))

    def is_feasible(self) -> bool:
        """是否存在能覆盖全部技能的团队（不考虑预算）。"""
        return all(len(self.holders[k]) >= self.req.get(k, 1)
                   for k in self.task)

    def infeasible_skills(self) -> List[int]:
        return [k for k in self.task
                if len(self.holders[k]) < self.req.get(k, 1)]

    def critical_skills(self, alpha: float) -> List[int]:
        """α 对应的“需要备份”的技能集合。"""
        ordered = self.scarce_skills
        cnt = round(alpha * len(ordered))
        return ordered[:cnt]


class TeamSol:
    """团队求解结果。"""

    __slots__ = ("team", "score", "covered", "cost", "size", "feasible",
                 "shortage", "coverage", "elapsed", "steps", "proved", "over")

    def __init__(self, team, score, covered, cost, feasible, shortage,
                 coverage, elapsed, steps=0, proved=True, over=False):
        self.team = team                # 成员编号
        self.score = score              # 满足技能的加权和（主目标）
        self.covered = covered          # 满足的技能个数
        self.cost = cost                # 总成本（次级目标）
        self.size = len(team)
        self.feasible = feasible        # 是否全部技能都满足
        self.shortage = shortage        # 未满足的技能
        self.coverage = coverage        # 各技能覆盖人数
        self.elapsed = elapsed
        self.steps = steps
        # 是否已证明最优。项目里全是启发式算法，一律为 False——
        # 报告里绝不能把启发式结果说成最优。
        self.proved = proved
        # 是否突破成本预算。正常算法不应产生 True，出现即说明代码有漏洞。
        self.over = over

    def __repr__(self) -> str:
        return (f"TeamSol(覆盖={self.covered}/{self.covered + len(self.shortage)}, "
                f"成本={self.cost:.0f}, {self.size}人, {self.elapsed:.2f}s)")


def apply_alpha(inst: TeamInstance, alpha: float) -> TeamInstance:
    """按鲁棒系数 α 设置各技能的覆盖需求（就地修改并返回）。"""
    critical = set(inst.critical_skills(alpha))
    inst.req = {k: (2 if k in critical else 1) for k in inst.task}
    return inst


def coverage_counts(inst: TeamInstance, team: List[int]) -> Dict[int, int]:
    """统计团队对各任务技能的覆盖人数。"""
    cnt = {k: 0 for k in inst.task}
    for i in team:
        for k in inst.skills[i]:
            if k in cnt:
                cnt[k] += 1
    return cnt


def evaluate(inst: TeamInstance, team: List[int], elapsed: float = 0.0,
             steps: int = 0, proved: bool = False) -> TeamSol:
    """评估一个团队：满足数、得分、成本、缺口。"""
    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}

    shortage = {k: req[k] - cov[k] for k in inst.task if cov[k] < req[k]}
    covered = len(inst.task) - len(shortage)
    score = sum(inst.weight.get(k, 1.0) for k in inst.task
                if cov[k] >= req[k])
    cost = sum(inst.cost[i] for i in team)
    over = inst.budget is not None and cost > inst.budget + 1e-6

    return TeamSol(
        team=list(team),
        score=score,
        covered=covered,
        cost=cost,
        feasible=not shortage,
        shortage=shortage,
        coverage=cov,
        elapsed=elapsed,
        steps=steps,
        proved=proved,
        over=over,
    )


def marginal_gain(inst: TeamInstance, cov: Dict[int, int], i: int) -> float:
    """候选人 i 能给“得分”带来的增量。

    只有把某技能的覆盖人数从 req-1 推到 req 时，得分才增加。
    req=2 时，第一个人只是把 0 推到 1，得分点为 0——这正是鲁棒约束
    在预算受限下的真实代价。
    """
    g = 0.0
    for k in inst.skills[i]:
        if k in cov:
            need = inst.req.get(k, 1)
            if cov[k] < need and cov[k] + 1 >= need:
                g += inst.weight.get(k, 1.0)
    return g


def progress_gain(inst: TeamInstance, cov: Dict[int, int], i: int) -> int:
    """候选人 i 能推进几个技能的需求进度（不要求一次满足）。"""
    g = 0
    for k in inst.skills[i]:
        if k in cov and cov[k] < inst.req.get(k, 1):
            g += 1
    return g
