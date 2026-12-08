# -*- coding: utf-8 -*-
"""
分支限界（Branch and Bound）
============================

搜索树怎么组织
--------------
这个问题如果按“每个候选人选/不选”分支，搜索树是 2^N，N=30 就已经跑不动了。

正确做法是**按未满足的技能分支**（集合覆盖的经典分支方式）：
每层挑一个还没满足的技能 k，问“由谁来覆盖 k 这一份”？
候选人只能从 holders[k] 里选，分支因子是“会这个技能的人数”而不是 N，
递归深度最多 2|T|（每个技能最多要 2 人），搜索树规模完全可控。

        [空]

     挑最难技能 k1
     /    |    \
   i∈H1  j∈H1  ...
     |
   挑下一个未满足技能
     ...
   全部满足 → 得到一个可行解

**选哪个技能先分支**：挑“可用持有人最少”的那个。会的人越少，可选分支越少，
越容易尽早发现走不通——失败优先（fail first），这是 B&B 最有效的剪枝来源。

下界怎么算（关键，不能算错）
--------------------------
一个常见但**错误**的下界是“每个技能取最便宜的 r 个持有人，成本求和”。
它错在忽略了同一个候选人可以同时服务多个技能：如果技能 k1、k2 的最便宜持有人
是同一个人，这个式子会把他的成本算两遍，得到的值**可能超过真实最优解**，
于是把最优解剪掉，最后返回一个错误答案。

有效的下界必须保证 ≤ 真实最优。这里用**不相交分组下界**：

1. 把剩余技能按“持有人集合是否重叠”分组，组内任意两个技能的持有人没有交集；
2. 不同组之间不可能由同一个人同时服务，所以各组的成本可以安全相加；
3. 组内取 max（第 r 便宜的持有人成本）作为这一组的界。

这样得到的下界既正确又不太松。配合“按成本升序尝试候选人”，剪枝效果
在中小规模上足够。

上界从哪来
----------
用改进贪心的解作为初始上界（incumbent）。这既是剪枝的基准，
也保证 B&B 最后给出的解**永远不会比贪心差**。

规模与精度
----------
- 小规模（N ≤ 50，|T| ≤ 15）：分支不设限，能证明最优，用来算贪心的实测近似比；
- 大规模：用 `branch_limit` 限制每层只试最便宜的若干候选人，退化为启发式，
  结果里 `proved_optimal = False`。

这个“证明标记”在报告里很重要：不能把启发式结果说成最优解。
"""

import math
import time
from typing import Dict, List, Optional, Set

from .instance import TeamInstance, coverage_counts
from .greedy_robust import greedy_robust_team


class BBResult:
    """分支限界的求解结果。

    字段与 TeamResult 对齐，另加节点数、是否证明最优、下界、是否超时。
    """

    __slots__ = ("team", "cost", "size", "feasible", "shortage",
                 "coverage", "elapsed", "nodes", "proved_optimal",
                 "lower_bound", "timed_out")

    def __init__(self, team, cost, feasible, shortage, coverage, elapsed,
                 nodes, proved_optimal, lower_bound, timed_out):
        self.team = team
        self.cost = cost
        self.size = len(team)
        self.feasible = feasible
        self.shortage = shortage
        self.coverage = coverage
        self.elapsed = elapsed
        self.nodes = nodes
        self.proved_optimal = proved_optimal
        self.lower_bound = lower_bound
        self.timed_out = timed_out

    def __repr__(self) -> str:
        tag = "已证明最优" if self.proved_optimal else (
            "超时" if self.timed_out else "达到分支上限")
        return (f"BBResult(cost={self.cost:.1f}, size={self.size}, "
                f"nodes={self.nodes}, {tag}, {self.elapsed:.2f}s)")


def _dedup_identical(inst: TeamInstance) -> List[int]:
    """相同任务技能集的人，只保留最便宜的 2 个。

    为什么是 2 个而不是 1 个：一个技能最多需要 2 人覆盖，所以任何技能集
    最多会被同时用到 2 次，第 3 便宜的必然永久冗余。少于 2 个则会误删，
    使 req=2 的实例变成无解。
    """
    task_mask: Dict[frozenset, List[int]] = {}
    for i in range(inst.n):
        key = frozenset(inst.skills[i] & set(inst.task))
        if not key:
            continue                       # 对任务毫无贡献的人直接排除
        task_mask.setdefault(key, []).append(i)

    keep: List[int] = []
    for key, ids in task_mask.items():
        ids.sort(key=lambda x: (inst.cost[x], x))
        keep.extend(ids[:2])
    return sorted(keep)


def _lower_bound(inst: TeamInstance, remaining: Dict[int, int],
                 avail: Dict[int, List[int]]) -> float:
    """不相交分组下界（详见模块文档）。返回 math.inf 表示已无解。

    分组规则：**持有人有重叠的技能放进同一组**，互不重叠的技能才分到不同组。
    只有“互不重叠”的技能，才保证不可能由同一个人同时服务，它们的成本才能相加；
    有重叠的技能必须放在同一组取 max（因为可能被同一人覆盖，不能重复计价）。
    方向搞反会让下界虚高、把最优解剪掉——这是这类实现最容易犯的错。
    """
    groups: List[dict] = []

    # 从持有人最少的技能开始分组，能得到更紧的界
    for k in sorted((k for k, r in remaining.items() if r > 0),
                    key=lambda x: len(avail[x])):
        r = remaining[k]
        hs = avail[k]
        hs_set = set(hs)
        if len(hs) < r:
            return math.inf

        for g in groups:
            if g["union"] & hs_set:            # 有重叠 → 同一人可能同时服务
                g["union"].update(hs_set)
                g["items"].append((k, r))
                break
        else:
            groups.append({"union": set(hs_set), "items": [(k, r)]})

    lb = 0.0
    for g in groups:
        sub = 0.0
        for k, r in g["items"]:
            cs = sorted(inst.cost[i] for i in avail[k])
            if len(cs) < r:
                return math.inf
            sub = max(sub, cs[r - 1])
        lb += sub
    return lb


def solve_branch_bound(inst: TeamInstance,
                       time_limit: float = 120.0,
                       branch_limit: Optional[int] = None,
                       incumbent: Optional[List[int]] = None) -> BBResult:
    """分支限界求解。

    Parameters
    ----------
    inst : TeamInstance
        已通过 apply_alpha 设置好 req 的实例。
    time_limit : float
        时间上限（秒）。到时返回当前最好解，并标记 timed_out。
    branch_limit : int or None
        每层最多尝试多少个最便宜的候选人。None 表示不设限（精确）。
    incumbent : list or None
        初始上界解。默认用改进贪心。
    """
    t0 = time.time()

    task = list(inst.task)
    req = {k: inst.req.get(k, 1) for k in task}

    # ---------- 可行性预检 ----------
    bad = [k for k in task if len(inst.holders[k]) < req[k]]
    if bad:
        return BBResult([], math.inf, False,
                        {k: req[k] - len(inst.holders[k]) for k in bad},
                        {k: 0 for k in task}, time.time() - t0,
                        0, True, math.inf, False)

    # ---------- 候选集收缩 ----------
    keep = _dedup_identical(inst)
    keep_set = set(keep)

    # avail[k]：当前可用的、会技能 k 的候选人（按成本升序，便于先试便宜的）
    avail_full: Dict[int, List[int]] = {}
    for k in task:
        hs = [i for i in inst.holders[k] if i in keep_set]
        hs.sort(key=lambda x: (inst.cost[x], x))
        avail_full[k] = hs

    # ---------- 初始上界 ----------
    if incumbent is None:
        incumbent = greedy_robust_team(inst).team
    best_cost = sum(inst.cost[i] for i in incumbent) if incumbent else math.inf
    best_team = list(incumbent) if incumbent else []

    nodes = 0
    timed_out = False

    remaining = {k: req[k] for k in task}
    chosen: Set[int] = set()

    # 每次进入节点时的 avail：从 avail_full 中剔除已选者
    def make_avail():
        return {k: [i for i in avail_full[k] if i not in chosen] for k in task}

    lb_root = _lower_bound(inst, remaining, avail_full)

    def dfs(cost_so_far: float) -> None:
        nonlocal best_cost, best_team, nodes, timed_out
        nodes += 1

        if timed_out:
            return
        if nodes & 1023 == 0 and time.time() - t0 > time_limit:
            timed_out = True
            return

        if all(remaining[k] <= 0 for k in task):
            if cost_so_far < best_cost:
                best_cost = cost_so_far
                best_team = list(chosen)
            return

        avail = make_avail()
        lb = _lower_bound(inst, remaining, avail)
        if lb == math.inf:
            return
        if cost_so_far + lb >= best_cost - 1e-9:
            return                       # 界剪枝

        # 失败优先：选可用持有人最少（且仍缺人）的技能
        k_star = min((k for k in task if remaining[k] > 0),
                     key=lambda x: len(avail[x]))

        cands = avail[k_star]
        if branch_limit is not None:
            cands = cands[:branch_limit]

        for i in cands:
            if i in chosen:
                continue
            chosen.add(i)
            touched = []
            for k in inst.skills[i]:
                if k in remaining and remaining[k] > 0:
                    remaining[k] -= 1
                    touched.append(k)

            dfs(cost_so_far + inst.cost[i])

            for k in touched:
                remaining[k] += 1
            chosen.discard(i)

            if timed_out:
                return

    # 根节点本身可能是最优：先检查下界是否已经达到上界
    if lb_root >= best_cost - 1e-9:
        nodes += 1
        proved = not timed_out
    else:
        dfs(0)
        proved = (not timed_out) and (branch_limit is None)

    cov = coverage_counts(inst, best_team)
    full_req = {k: inst.req.get(k, 1) for k in task}
    shortage = {k: full_req[k] - cov[k]
                for k in task if cov[k] < full_req[k]}

    return BBResult(
        team=best_team,
        cost=best_cost,
        feasible=not shortage,
        shortage=shortage,
        coverage=cov,
        elapsed=time.time() - t0,
        nodes=nodes,
        proved_optimal=proved,
        lower_bound=lb_root,
        timed_out=timed_out,
    )
