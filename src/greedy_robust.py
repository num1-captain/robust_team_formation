# -*- coding: utf-8 -*-
"""
改进贪心：贪心 + 删冗 + 补齐 + 替换
===================================

基础贪心在预算受限时的问题
--------------------------
它每轮只做一件事：挑当前“单位成本得分最高”的人，且**从不回头**。
于是出现两类浪费：

1. **名额被低价值成员占住**。贪心前期可能挑了一个便宜、但只顺带满足
   一个边缘技能的人；等到后面真正关键、需要多人配合的技能时，名额已经用光。
2. **同一个位置选了更贵的那个**。贪心是一次性决策，选进来的人未必是该
   位置最便宜的，但因为“选都选了”，再也没有机会换。

本实现用三个后处理逐步修正，都是在预算内原地改良，不改变“最多 h 人”的约束：

1. **删冗**：按成本从高到低尝试移除成员，若得分不降就删——把名额腾出来。
2. **补齐**：用腾出来的名额按贪心规则补人，把腾出的空间换成真实得分。
3. **替换（1-opt）**：尝试用团队外的人替换团队内成员，只要“得分更高”或
   “得分相同但更便宜”就换，反复扫描直到没有改进。

三轮交替执行，直到整体不再改善。

为什么这几步有效
----------------
“删冗 + 补齐”本质上是**把贪心的最终结果当成初始解，再给它第二次机会**。
贪心的短视在于顺序：先选的人决定了后面还有没有位置。删掉冗余成员后，
关键技能重新获得名额，这次由“能达标的那个组合”来竞争。
这一步在鲁棒要求高时收益最大——因为 req=2 让冗余更容易产生。
"""

import time
from typing import Dict, List, Optional, Set

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts,
                       marginal_gain, progress_gain)
from .greedy import greedy_team, greedy_from, PROGRESS_EPS


def _prune(inst: TeamInstance, team: List[int]) -> List[int]:
    """移除得分不变的多余成员，从贵的开始试。"""
    team = list(team)
    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}

    for i in sorted(team, key=lambda x: -inst.cost[x]):
        ok = True
        for k in inst.skills[i]:
            if k in cov and cov[k] - 1 < req[k]:
                ok = False
                break
        if ok:
            team.remove(i)
            for k in inst.skills[i]:
                if k in cov:
                    cov[k] -= 1
    return team


def _swap(inst: TeamInstance, team: List[int],
          max_rounds: int = 20) -> List[int]:
    """1-opt 替换：得分更高，或得分相同但更便宜，就换。"""
    team = list(team)
    if not team:
        return team

    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}
    in_team = set(team)

    def score_of(c: Dict[int, int]) -> float:
        return sum(inst.weight.get(k, 1.0) for k in inst.task if c[k] >= req[k])

    for _ in range(max_rounds):
        improved = False
        base_score = score_of(cov)
        base_cost = sum(inst.cost[i] for i in team)

        for i in sorted(team, key=lambda x: -inst.cost[x]):
            # 候选只取“与 i 覆盖技能有交集”的人，避免扫全量 N
            cand: Set[int] = set()
            for k in inst.skills[i]:
                if k in inst.task:
                    cand |= inst.holders[k]
            cand -= in_team

            best_j = -1
            best_key = (base_score, -base_cost)

            for j in cand:
                # 注意不能加“只换更便宜的人”这个限制：人数预算固定为 h，
                # 换人不会让人数变多，成本只是同分时的次级指标。
                # 一个更贵但能多满足技能的人，该换就得换。
                # 但总成本不能突破预算 B——这是硬约束，超了这一步就是不可行解。
                new_cost = base_cost - inst.cost[i] + inst.cost[j]
                if inst.budget is not None and new_cost > inst.budget + 1e-6:
                    continue
                new_cov = dict(cov)
                for k in inst.skills[i]:
                    if k in new_cov:
                        new_cov[k] -= 1
                for k in inst.skills[j]:
                    if k in new_cov:
                        new_cov[k] += 1

                s = score_of(new_cov)
                c = base_cost - inst.cost[i] + inst.cost[j]
                key = (s, -c)

                if key > best_key:
                    best_key = key
                    best_j = j

            if best_j >= 0:
                team.remove(i)
                team.append(best_j)
                in_team.discard(i)
                in_team.add(best_j)
                for k in inst.skills[i]:
                    if k in cov:
                        cov[k] -= 1
                for k in inst.skills[best_j]:
                    if k in cov:
                        cov[k] += 1
                improved = True
                break

        if not improved:
            break

    return team


def improved_greedy(inst: TeamInstance,
                    base: Optional[TeamSol] = None,
                    rounds: int = 6,
                    use_prune: bool = True,
                    use_fill: bool = True,
                    use_swap: bool = True) -> TeamSol:
    """改进贪心：贪心 → (删冗 → 补齐 → 替换) × rounds。

    Parameters
    ----------
    use_prune : bool
        是否启用删冗。注意删冗会腾出名额、得分下降，必须配合补齐才有意义，
        单独使用不构成一个有效算法（消融时按"删冗+补齐"作为一组）。
    use_fill : bool
        是否在删冗后用腾出的名额重新补人。
    use_swap : bool
        是否启用 1-opt 替换。
    """
    t0 = time.time()

    sol = base if base is not None else greedy_team(inst)
    team = list(sol.team)

    best_sol = evaluate(inst, team)

    for _ in range(rounds):
        cur_team = list(team)
        removed = set()

        if use_prune:
            pruned = _prune(inst, cur_team)
            # 记下被删掉的人。补齐时必须让他们的效率打折，否则贪心会
            # 原样把他们选回来，"删了再补"等于什么也没做（实测消融收益为 0）。
            removed = set(cur_team) - set(pruned)
            cur_team = pruned

        if use_fill:
            cur_team = greedy_from(inst, cur_team, banned=removed).team

        if use_swap:
            cur_team = _swap(inst, cur_team)

        cur = evaluate(inst, cur_team)
        if (cur.score > best_sol.score + 1e-9
                or (abs(cur.score - best_sol.score) < 1e-9
                    and cur.cost < best_sol.cost - 1e-6)):
            best_sol = cur
            team = cur_team
        else:
            break

    best_sol.elapsed = time.time() - t0
    return best_sol
