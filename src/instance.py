# -*- coding: utf-8 -*-
"""
鲁棒团队形成问题：实例数据结构
==============================

问题定义
--------
给定：
- 候选人池 X = {1, …, N}，每人具备一组技能 S_i ⊆ K，雇佣成本 c_i；
- 任务需求 T ⊆ K，即项目需要的技能集合；
- 鲁棒要求 req(k) ∈ {1, 2}：技能 k 至少需要几位成员覆盖。

求子集 X' ⊆ X，最小化总成本

    min  Σ_{i ∈ X'} c_i

满足对每个 k ∈ T：

    |{ i ∈ X' : k ∈ S_i }| ≥ req(k)

req(k) = 1 是基础团队形成；req(k) = 2 表示该技能必须具备备份，
即“任一持有该技能的成员退出后，仍有人能顶上”。

鲁棒系数 α
-----------
把任务技能按**持有者人数升序**（越稀有越靠前）排列，
前 ⌈α·|T|⌉ 个技能设为 req = 2，其余 req = 1。

    α = 0   → 全部 req = 1，退化为基础团队形成
    α = 1   → 全部技能都要备份，单点失效不影响
    0 < α < 1 → 只对最关键的（最稀有的）技能配备份

这样定义的理由：现实中不可能人人都配双份，只有关键岗位才需要备份；
而“稀有技能”正是团队最容易断链的地方，优先为它们配备份最符合直觉。
α 连续变化，可以拉出十档实验。

可行性
------
若某技能 k ∈ T 的持有者人数 < req(k)，则问题本身无解——
这不是算法失败，而是候选人池根本凑不出这样的团队。
`is_feasible()` 用于提前识别这类情形。
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class TeamInstance:
    """一个鲁棒团队形成实例。

    Attributes
    ----------
    name : str
        实例名。
    n : int
        候选人数量 N。
    m : int
        技能总数（全部技能，含未被任务要求的）。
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
    """

    name: str
    n: int
    m: int
    skills: List[Set[int]] = field(default_factory=list)
    holders: List[Set[int]] = field(default_factory=list)
    cost: List[float] = field(default_factory=list)
    task: List[int] = field(default_factory=list)
    req: Dict[int, int] = field(default_factory=dict)

    # ---------- 便捷属性 ----------
    @property
    def total_req(self) -> int:
        """所有任务技能的覆盖需求之和（含冗余）。"""
        return sum(self.req.get(k, 1) for k in self.task)

    @property
    def scarce_skills(self) -> List[int]:
        """任务技能按持有者人数升序排列（最稀有的在前）。"""
        return sorted(self.task, key=lambda k: (len(self.holders[k]), k))

    def is_feasible(self) -> bool:
        """候选人池能否满足全部鲁棒要求。"""
        return all(len(self.holders[k]) >= self.req.get(k, 1)
                   for k in self.task)

    def infeasible_skills(self) -> List[int]:
        """持有者不足以满足鲁棒要求的技能。"""
        return [k for k in self.task
                if len(self.holders[k]) < self.req.get(k, 1)]

    def critical_skills(self, alpha: float) -> List[int]:
        """α 对应的“需要备份”的技能集合。"""
        ordered = self.scarce_skills
        cnt = round(alpha * len(ordered))
        return ordered[:cnt]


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


def evaluate_team(inst: TeamInstance, team: List[int]) -> dict:
    """评估一个团队：总成本、可行性、各技能缺口。"""
    cnt = coverage_counts(inst, team)
    shortage = {k: inst.req.get(k, 1) - cnt[k]
                for k in inst.task if cnt[k] < inst.req.get(k, 1)}
    total_cost = sum(inst.cost[i] for i in team)
    return {
        "team": list(team),
        "size": len(team),
        "cost": total_cost,
        "feasible": not shortage,
        "shortage": shortage,
        "coverage": cnt,
    }
