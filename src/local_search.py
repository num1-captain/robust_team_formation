# -*- coding: utf-8 -*-
"""
公共层：有界 1-opt 局部搜索
==========================

为什么它在公共层
----------------
1-opt（每次换掉一个成员）是教科书级的局部搜索，不属于任何一方的算法创新：
改进贪心用它把构造解推到位，ALNS 用它做强化。放进公共层，
两边调同一个函数，对比实验才干净——差异只来自搜索框架，不来自算子实现细节。

它做什么
--------
反复尝试「踢掉一个人、换进一个人」：

- 只有得分严格上升（同分则总成本更低）才接受；
- 换人后总成本不得超过预算 B，否则这一步直接剪掉；
- 一次调用最多动 max_moves 步，动到没有改进为止。

为什么候选按「原始增量得分」而不按「增量得分/成本」
--------------------------------------------------
这一点决定了它是死算子还是有效算子。按效率排序会把「贵但能补齐技能」的人
全部排在后面、被 top-K 截断筛掉，而这类人恰恰是有用的人（预算内用钱换覆盖）。
实测：按效率取前 40 的版本反复调用 200 轮，得分一格不动；
改成按原始得分遍历全部候选后，N=3000、α=0.5 从 32 提到 39。

为什么必须有界
--------------
完整 1-opt 是 O(h · |cand| · h)，N=5000、h=50 时单次调用就要上百万次覆盖重算。
靠 max_moves 与调用时机（只在出现新的最优解时触发）把开销压住。
"""

from typing import Dict, List

from .fill import fill
from .instance import TeamInstance, coverage_counts, evaluate


def polish(inst: TeamInstance, team: List[int], max_moves: int = 40) -> List[int]:
    """有界 1-opt：预算内反复换人，直到没有任何一步能改进。"""
    team = list(team)
    if not team:
        return team

    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}
    in_team = set(team)
    budget = inst.budget

    def score_of(c: Dict[int, int]) -> float:
        return sum(inst.weight.get(k, 1.0) for k in inst.task if c[k] >= req[k])

    for _ in range(max_moves):
        base_s = score_of(cov)
        base_c = sum(inst.cost[i] for i in team)

        # 从最贵的成员开始试：换掉一个贵的人才能腾出足够预算去买更强的替补。
        # 若按"损失最小"排序先动便宜的人，腾出的钱不够，替换几乎无效
        # （实测 N=5000、α=0.5 时只能到 70，从贵的人开始能到 74）。
        ranked = sorted(team, key=lambda x: -inst.cost[x])

        moved = False
        for i in ranked:
            # 候选只取「与 i 覆盖技能有交集」的人，避免扫全量 N
            cand = set()
            for k in inst.skills[i]:
                if k in inst.task:
                    cand |= inst.holders[k]
            cand -= in_team
            if not cand:
                continue

            best_j, best_key = -1, (base_s, -base_c)
            for j in cand:
                c = base_c - inst.cost[i] + inst.cost[j]
                if budget is not None and c > budget + 1e-6:
                    continue                    # 换完之后超预算，直接否掉

                new_cov = dict(cov)
                for k in inst.skills[i]:
                    if k in new_cov:
                        new_cov[k] -= 1
                for k in inst.skills[j]:
                    if k in new_cov:
                        new_cov[k] += 1

                key = (score_of(new_cov), -c)
                if key > best_key:
                    best_key, best_j = key, j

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
                moved = True
                break

        if not moved:
            break

    return team


def prune(inst: TeamInstance, team: List[int]) -> List[int]:
    """踢掉「走了也不掉分」的多余成员，从最贵的开始试。

    这些人占着名额和预算却不贡献任何达标技能，是纯粹的开销。
    踢掉之后预算腾出来，才能买更强的成员——预算模型下这是提升覆盖的前提。
    """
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


def intensify(inst: TeamInstance, team: List[int], rounds: int = 6,
              max_moves: int = 40) -> List[int]:
    """强化：削冗 → 用腾出的预算补齐 → 1-opt，反复直到不再变好。

    为什么这三步必须连着做
    ---------------------
    光削冗会掉分（人少了），光补人会原样补回被削掉的人，光 1-opt 又换不动
    「需要先腾钱才能买」的人。三步串起来才构成一个有效的大邻域移动：
    先腾预算、再花预算、最后微调。

    ALNS 主循环里只在出现更优解时和收尾时调用它（见 alns_improved），
    否则单次开销太大，迭代次数会被压下去。
    """
    team = list(team)
    if not team:
        return team

    best = evaluate(inst, team)
    for _ in range(rounds):
        pruned = prune(inst, team)
        removed = set(team) - set(pruned)
        refilled = list(fill(inst, pruned, banned=removed).team)
        cand = polish(inst, refilled, max_moves=max_moves)
        cur = evaluate(inst, cand)

        if (cur.score > best.score + 1e-9
                or (abs(cur.score - best.score) < 1e-9
                    and cur.cost < best.cost - 1e-6)):
            best, team = cur, cand
        else:
            break

    return team
