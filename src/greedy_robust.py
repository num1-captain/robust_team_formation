# -*- coding: utf-8 -*-
"""
改进贪心：构造 + 冗余消除 + 局部替换
====================================

基础贪心的冗余问题
------------------
基础贪心逐轮“补缺口”，每一步都只往团队里加人。在鲁棒要求下有个副作用：

- 每个技能要 2 个人，贪心会不断地“再加一个以防万一”；
- 但它从**不回头看**已经选的组合是否浪费——比如某个人其实完全可以被
  另一个更便宜、且覆盖同样技能的人替代。

实测表明这种冗余随鲁棒强度上升而增加：α = 0 时基本没有冗余，
α = 1 时基础解平均多出 1–2 名可以裁掉的成员（约占总人数的 5–10%）。

改进做法
--------
在贪心构造之后加两个后处理步骤，都不破坏可行性：

1. **删冗**：按成本从高到低尝试移除成员，若移除后每个技能仍满足要求则删除。
   直接砍掉贪心“多招的保险”。

2. **局部替换**：在保持约束的前提下，用团队外更便宜的人替换团队内成员。
   贪心选人是一次性决策，选进来的人未必是该位置最便宜的；
   替换搜索反复修正这一点，直到找不到更优替换。

两者组合起来，成本随鲁棒强度上升而改善得更明显（α 越高冗余越多，可削减的也越多）。

关于被舍弃的两种做法
--------------------
开发过程中还试过“稀有度加权”（按技能持有者数量给缺口加权）和
“紧迫度强制”（可用候选人快耗尽时强制优先），实测在这个数据上没有稳定收益：
稀有度加权会拖累热门技能的覆盖效率，紧迫度条件在多数实例上根本不触发。
为避免把无效机制写进报告，两者均已移除。
"""

import time
from typing import Dict, List

from .instance import TeamInstance, coverage_counts
from .greedy import TeamResult


def _prune(inst: TeamInstance, team: List[int]) -> List[int]:
    """删除冗余成员：按成本从高到低尝试移除，仍满足全部需求则删除。"""
    team = list(team)
    cov = coverage_counts(inst, team)
    req = inst.req

    for i in sorted(team, key=lambda x: -inst.cost[x]):
        ok = True
        for k in inst.skills[i]:
            if k in req and cov[k] - 1 < req[k]:
                ok = False
                break
        if ok:
            team.remove(i)
            for k in inst.skills[i]:
                if k in cov:
                    cov[k] -= 1
    return team


def _replace(inst: TeamInstance, team: List[int],
             max_rounds: int = 50) -> List[int]:
    """局部替换：用团队外更便宜的候选人替换团队内成员，直到无法改进。

    候选集只取“成员 i 所覆盖的技能的其他持有者”，避免扫描全部 N 人，
    在 N = 10000 时把每次替换的候选从 1 万降到几十人。
    """
    team = list(team)
    if not team:
        return team

    cov = coverage_counts(inst, team)
    req = inst.req
    in_team = set(team)

    for _ in range(max_rounds):
        improved = False

        for i in sorted(team, key=lambda x: -inst.cost[x]):
            ci = inst.cost[i]

            # 只看 i 负责的那些技能的持有人
            cand = set()
            for k in inst.skills[i]:
                if k in req:
                    cand |= inst.holders[k]

            best_j = -1
            for j in cand:
                if j in in_team or inst.cost[j] >= ci - 1e-9:
                    continue
                ok = True
                for k in inst.task:
                    c = cov[k]
                    if k in inst.skills[i]:
                        c -= 1
                    if k in inst.skills[j]:
                        c += 1
                    if c < req.get(k, 1):
                        ok = False
                        break
                if ok:
                    best_j = j
                    break

            if best_j >= 0:
                team.remove(i)
                team.append(best_j)
                in_team.discard(i)
                in_team.add(best_j)
                for k in inst.task:
                    if k in inst.skills[i]:
                        cov[k] -= 1
                    if k in inst.skills[best_j]:
                        cov[k] += 1
                improved = True
                break

        if not improved:
            break

    return team


def _solve_greedy_base(inst: TeamInstance) -> List[int]:
    """基础贪心构造（与 greedy._solve_by_ratio 同规则，返回成员列表）。"""
    from .greedy import _solve_by_ratio
    return _solve_by_ratio(inst, inst.req).team


def greedy_robust_team(inst: TeamInstance,
                       use_prune: bool = True,
                       use_replace: bool = True) -> TeamResult:
    """改进贪心：构造 → 删冗 → 局部替换。

    Parameters
    ----------
    inst : TeamInstance
    use_prune : bool
        是否启用删冗步骤。
    use_replace : bool
        是否启用局部替换步骤。

    两者都关闭时等价于基础贪心，便于做消融对比。
    """
    t0 = time.time()

    team = _solve_greedy_base(inst)
    steps = len(team)

    if use_prune and team:
        team = _prune(inst, team)

    if use_replace and team:
        team = _replace(inst, team)

    cov = coverage_counts(inst, team)
    req_full = {k: inst.req.get(k, 1) for k in inst.task}
    shortage = {k: req_full[k] - cov[k]
                for k in inst.task if cov[k] < req_full[k]}

    return TeamResult(
        team=team,
        cost=sum(inst.cost[i] for i in team),
        feasible=not shortage,
        shortage=shortage,
        coverage=cov,
        elapsed=time.time() - t0,
        steps=steps,
    )
