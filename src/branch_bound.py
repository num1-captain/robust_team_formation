# -*- coding: utf-8 -*-
"""
分支限界（Branch and Bound）
============================

求什么
------
预算受限的鲁棒团队形成，是一个**最大化**问题：

    max  满足技能数（加权）
    s.t. |X'| ≤ h

分支限界在中小规模上求精确最优，用来给贪心类算法算实测近似比。

搜索树的组织
------------
不按“每个候选人选/不选”分支（那是 2^N，N=30 就跑不动），
而是按**还没满足的技能**分支：每层挑一个未达标技能 k，问“由谁来把 k 补齐”。

- 分支因子 = 会 k 的人数，与 N 解耦；
- 深度 ≤ h（预算），不是 N；
- 每层至少推进一个技能的进度，不会原地打转。

**失败优先**：优先分支“最难满足”的技能（可用持有人最少）。
会的人越少，可选分支越少，撞墙回退得越快。

上界与剪枝
----------
上界用最朴素但绝对安全的估计：

    当前得分 + 剩余未满足技能的权重和

它假设“剩下的技能全都能满足”，虽然松，但**绝不会低估**，
所以不会误剪最优解。配合“得分相同时比成本”的字典序，
剪枝条件写成：

    当前得分 + 剩余权重 < 已知最优得分  → 剪掉

另外，如果当前得分已经等于“理论最大可满足数”，直接剪枝。

规模边界
--------
小规模（N ≤ 100 左右）能证明最优；N=1000 时搜索树规模爆炸，
跑满时间也只能返回初始解——这正是需要 ALNS 的原因。
"""

import math
import time
from typing import Dict, List, Optional, Set

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts,
                       marginal_gain, progress_gain)
from .greedy import greedy_team
from .greedy_robust import improved_greedy


def solve_branch_bound(inst: TeamInstance,
                       time_limit: float = 120.0,
                       init: Optional[TeamSol] = None) -> TeamSol:
    """分支限界求精确最优（中小规模）。

    Parameters
    ----------
    inst : TeamInstance
    time_limit : float
        时间上限（秒）。到时返回当前最好解并标记未证明。
    init : TeamSol or None
        初始解，默认用改进贪心。
    """
    t0 = time.time()

    task = list(inst.task)
    req = {k: inst.req.get(k, 1) for k in task}
    w = {k: inst.weight.get(k, 1.0) for k in task}
    budget = inst.max_size if inst.max_size is not None else inst.n
    total_w = sum(w[k] for k in task)

    # 可达性：持有人数不足 req 的技能，永远无法满足
    unreachable = {k for k in task if len(inst.holders[k]) < req[k]}
    max_possible = total_w - sum(w[k] for k in unreachable)

    # 候选集：对任务毫无贡献的人直接排除
    task_set = set(task)
    keep = [i for i in range(inst.n) if inst.skills[i] & task_set]
    keep_set = set(keep)

    avail: Dict[int, List[int]] = {}
    for k in task:
        hs = [i for i in inst.holders[k] if i in keep_set]
        hs.sort(key=lambda x: (inst.cost[x], x))
        avail[k] = hs

    if init is None:
        init = improved_greedy(inst)

    best_team = list(init.team)
    best_sol = evaluate(inst, best_team)
    proved = True

    chosen: Set[int] = set()
    skipped: Set[int] = set()          # 主动放弃的技能（预算不够时的必然选择）
    cov = {k: 0 for k in task}

    def cur_score() -> float:
        return sum(w[k] for k in task if cov[k] >= req[k])

    def dfs(score: float, cost: float) -> None:
        nonlocal best_team, best_sol, proved

        if time.time() - t0 > time_limit:
            proved = False
            return

        if score > best_sol.score + 1e-9 or (
                abs(score - best_sol.score) <= 1e-9 and cost < best_sol.cost - 1e-6):
            best_team = list(chosen)
            best_sol = evaluate(inst, best_team)

        if len(chosen) >= budget:
            return

        # 上界必须把所有未满足技能都算进来——包括之前"放弃"过的。
        # 放弃只是在搜索树里不再主动为它选人，但后续选的人完全可能顺带
        # 覆盖它，得分照样会涨。若把放弃的技能从上界里剔除，上界就会低估，
        # 进而把最优解剪掉（实测导致 B&B 得分低于贪心）。
        remaining_w = sum(w[k] for k in task if cov[k] < req[k])
        if score + remaining_w < best_sol.score - 1e-9:
            return
        if (abs(score + remaining_w - best_sol.score) <= 1e-9
                and cost >= best_sol.cost - 1e-6):
            return

        # 失败优先：挑可用持有人最少的未满足技能
        candidates = [k for k in task
                      if cov[k] < req[k] and k not in unreachable
                      and k not in skipped]
        if not candidates:
            return

        k_star = min(candidates, key=lambda k: (len(avail[k]), k))

        tried: Set[int] = set()
        for i in avail[k_star]:
            if i in chosen or i in tried:
                continue
            tried.add(i)

            chosen.add(i)
            touched = []
            gain = 0.0
            for k in inst.skills[i]:
                if k in cov:
                    if cov[k] < req[k] and cov[k] + 1 >= req[k]:
                        gain += w[k]
                    cov[k] += 1
                    touched.append(k)

            dfs(score + gain, cost + inst.cost[i])

            for k in touched:
                cov[k] -= 1
            chosen.discard(i)

            if not proved:
                return

        # 关键分支：放弃 k_star，把名额留给别的技能。
        # 预算受限时最优解常常必须这样做，没有这一支就永远搜不到。
        skipped.add(k_star)
        dfs(score, cost)
        skipped.discard(k_star)

    # 注意：即使初始解已经拿到理论最高分，也不能直接返回——
    # 得分相同的解里还有更便宜的，必须继续搜。之前在这里提前退出，
    # 导致返回“满分但更贵”的解（穷举 1619，B&B 给 1853）。
    dfs(0.0, 0.0)

    # 主目标（满足技能数）已由搜索保证最优；同分时的成本再用 1-opt 收一遍。
    # 搜索树里“放弃技能”的分支会大幅膨胀，剪枝对成本的约束必然放得较松，
    # 这一步把同分但更贵的解压下来，不影响得分。
    from .greedy_robust import _swap
    polished = _swap(inst, best_team)
    pol_sol = evaluate(inst, polished)
    if (pol_sol.score > best_sol.score + 1e-9
            or (abs(pol_sol.score - best_sol.score) <= 1e-9
                and pol_sol.cost < best_sol.cost - 1e-6)):
        best_sol = pol_sol

    best_sol.elapsed = time.time() - t0
    best_sol.steps = 0
    # 只有完整搜完才敢说最优；超时的话返回的只是"目前最好的解"
    best_sol.proved = proved
    return best_sol


def solve_branch_bound_exact(inst: TeamInstance, **kw) -> TeamSol:
    """与 solve_branch_bound 相同，语义上强调“已证明最优”。"""
    return solve_branch_bound(inst, **kw)
