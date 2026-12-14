# -*- coding: utf-8 -*-
"""
自适应大邻域搜索（ALNS）
========================

为什么需要它
------------
预算受限后，问题变成一个真正的组合决策：名额就那么多，选谁决定了
最多能满足几个技能。贪心每轮只看眼前，实测在鲁棒要求高时（α=1）
比 ALNS 少满足 20% 以上的技能——这个差距不是调参能补回来的，
必须换一种搜索方式。

整体框架
--------
每一轮做两件事：

1. **破坏**：从一个可行团队里拆掉若干成员；
2. **修复**：用贪心把空出的名额重新填满。

拆掉再补，等于强制算法尝试“换一批人”，而这正是贪心永远做不到的。
拆的方式不同，搜索方向就不同：

- 随机拆：探索广度，跳出局部最优；
- 拆最贵的：图的是用同样的钱换更多人/更强的人；
- 拆关键技能持有人：攻击“卡住得分”的瓶颈——某个技能一直不达标，
  往往就是因为它需要两个人配合，而名额被别处占着。

修复同样可以随机化：从“效率最高的前 k 名”里随机挑，而不是永远挑第一名。
不这样做的话，拆了再补会原路返回同一个解，整个搜索等于空转。

自适应机制
----------
每轮按权重选一个破坏算子和一个修复算子，按效果打分：
找到新的全局最优得 3 分，优于当前解得 2 分，被接受的劣解得 1 分。
每隔若干轮按分数更新权重，算法自己发现“在这类实例上哪种拆法最有效”。

接受准则
--------
模拟退火：新解更好就接受；更差也以 exp(-Δ/T) 的概率接受。
温度逐步下降，前期敢走差路，后期收敛。

比较规则
--------
先比满足的技能数（得分），得分相同时比成本。
所以“用更少的人满足同样多的技能”也算改进——这符合“预算内性价比”的直觉。
"""

import math
import random
import time
from typing import Dict, List, Optional

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts,
                       marginal_gain, progress_gain)
from .greedy import greedy_team, greedy_from, PROGRESS_EPS
from .greedy_robust import improved_greedy


# ---------------------------------------------------------------- 破坏算子

def _destroy_random(inst, team, q, rng):
    """随机拆掉 q 个成员。"""
    team = list(team)
    if len(team) <= 1:
        return team
    q = min(q, len(team))
    drop = set(rng.sample(team, q))
    return [i for i in team if i not in drop]


def _destroy_expensive(inst, team, q, rng):
    """拆掉成本最高的 q 个成员：同样的名额，换更便宜的人。"""
    team = list(team)
    if len(team) <= 1:
        return team
    q = min(q, len(team))
    drop = set(sorted(team, key=lambda x: -inst.cost[x])[:q])
    return [i for i in team if i not in drop]


def _destroy_critical(inst, team, q, rng):
    """拆掉“卡住得分”的技能持有人。

    找出还没达标的技能（cov < req），这些技能是得分的瓶颈，
    拆掉它们的现有持有人，给后面的修复腾出重新组合的机会。
    """
    team = list(team)
    if len(team) <= 1:
        return team

    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}

    # 未达标技能，按“缺口大”排序
    blocked = sorted((k for k in inst.task if cov[k] < req[k]),
                     key=lambda k: (cov[k] - req[k], len(inst.holders[k])))

    drop = set()
    for k in blocked:
        who = [i for i in team if k in inst.skills[i]]
        if who:
            drop.add(min(who, key=lambda x: -inst.cost[x]))
        if len(drop) >= q:
            break

    if not drop:
        return _destroy_random(inst, team, q, rng)

    out = [i for i in team if i not in drop]
    return out if out else team


# ---------------------------------------------------------------- 主程序

def alns_team(inst: TeamInstance,
              max_iter: int = 300,
              time_limit: float = 60.0,
              segment: int = 50,
              q_min: int = 1,
              q_max: Optional[int] = None,
              seed: int = 0,
              init: Optional[TeamSol] = None) -> TeamSol:
    """自适应大邻域搜索。

    Parameters
    ----------
    max_iter : int
        最大迭代轮数。
    time_limit : float
        时间上限（秒）。
    segment : int
        每隔多少轮更新一次算子权重。
    q_min, q_max : int
        每轮拆掉的成员数。q_max 默认取团队规模的 1/3——
        拆得太少，修复会原路返回同一个解。
    seed : int
        随机种子。
    init : TeamSol or None
        初始解，默认用改进贪心。
    """
    t0 = time.time()
    rng = random.Random(seed)

    if init is None:
        init = improved_greedy(inst)

    cur = list(init.team)
    cur_sol = evaluate(inst, cur)
    best_team = list(cur)
    best_sol = evaluate(inst, best_team)

    if q_max is None:
        q_max = max(2, len(cur) // 3)

    destroy_ops = [
        ("random", _destroy_random),
        ("expensive", _destroy_expensive),
        ("critical", _destroy_critical),
    ]
    repair_topk = [1, 2, 4]

    dw = [1.0] * len(destroy_ops)
    rw = [1.0] * len(repair_topk)
    ds = [0.0] * len(destroy_ops)
    rs = [0.0] * len(repair_topk)
    dc = [0] * len(destroy_ops)
    rc = [0] * len(repair_topk)

    T = 1.0                            # 温度以“得分差”为单位
    cooling = 0.995

    def better(a: TeamSol, b: TeamSol) -> bool:
        """a 是否优于 b：先比得分，再比成本。"""
        if a.score > b.score + 1e-9:
            return True
        if abs(a.score - b.score) <= 1e-9 and a.cost < b.cost - 1e-6:
            return True
        return False

    iters = 0
    for it in range(max_iter):
        if time.time() - t0 > time_limit:
            break
        iters = it + 1

        di = rng.choices(range(len(destroy_ops)), weights=dw)[0]
        ri = rng.choices(range(len(repair_topk)), weights=rw)[0]

        q = rng.randint(q_min, max(q_min, q_max))
        partial = destroy_ops[di][1](inst, cur, q, rng)

        removed = set(cur) - set(partial)
        sol = greedy_from(inst, partial, rng, topk=repair_topk[ri], banned=removed)

        score = 0.0
        if better(sol, best_sol):
            best_team = list(sol.team)
            best_sol = sol
            cur = list(sol.team)
            cur_sol = sol
            score = 3.0
        elif better(sol, cur_sol):
            cur = list(sol.team)
            cur_sol = sol
            score = 2.0
        else:
            # 劣解：按得分差做退火接受
            delta = cur_sol.score - sol.score
            if delta <= 0 and sol.cost < cur_sol.cost:
                accept = True
            else:
                accept = rng.random() < math.exp(-max(delta, 0) / max(T, 1e-9))
            if accept:
                cur = list(sol.team)
                cur_sol = sol
                score = 1.0

        ds[di] += score
        rs[ri] += score
        dc[di] += 1
        rc[ri] += 1

        T *= cooling

        if (it + 1) % segment == 0:
            for i in range(len(dw)):
                if dc[i]:
                    dw[i] = 0.7 * dw[i] + 0.3 * (ds[i] / dc[i] + 0.1)
                ds[i], dc[i] = 0.0, 0
            for i in range(len(rw)):
                if rc[i]:
                    rw[i] = 0.7 * rw[i] + 0.3 * (rs[i] / rc[i] + 0.1)
                rs[i], rc[i] = 0.0, 0

    best_sol.elapsed = time.time() - t0
    best_sol.steps = iters          # 实际跑完的轮数（早停或时间到都如实记录）
    return best_sol
