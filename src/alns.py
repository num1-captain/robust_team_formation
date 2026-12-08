# -*- coding: utf-8 -*-
"""
自适应大邻域搜索（ALNS）
========================

为什么需要它
------------
分支限界在 N=1000 上跑满 30 秒、58 万节点，一次都没改进贪心解——
精确算法在这个规模上已经失效。贪心类方法又只能"一路向前加人"，没有回头路。
ALNS 的作用是：在很大的解空间里做有方向的随机搜索，把贪心留下的差距吃掉。

整体框架
--------
ALNS 每一轮做两件事：

1. **破坏**（destroy）：从一个可行解里拆掉若干个成员，得到一个"残缺但便宜"的解；
2. **修复**（repair）：用贪心把缺口补回来，得到一个新的可行解。

拆掉再补，等于强制算法去尝试"换一批人"的方案——这正是贪心做不到的事。

拆的方式不同，搜索的方向就不同：
- 随机拆：跳出局部最优，探索广度；
- 拆最贵的：直接攻击成本大头；
- 拆关键技能的持有人：攻击"卡住成本的那个瓶颈技能"。

补的方式也可以不同：
- 纯贪心：补得便宜但总走同一条路；
- 随机化贪心：从最优的几个候选里随机挑，产生多样性。

自适应机制
----------
每轮按权重随机选一个 destroy 和一个 repair。每个组合有分数：

- 找到新的全局最优 → 高分
- 找到比当前解更好、但不是全局最优 → 中分
- 解变差但仍被接受 → 低分

每隔若干轮按分数更新权重（分数高的组合被选中的概率上升）。
这样算法会自己发现"在这类实例上哪种拆法最有效"，不需要人工指定。

接受准则
--------
用模拟退火：新解更优则接受；更差则以 exp(-Δ/T) 的概率接受。
温度 T 逐步下降，前期敢走差路，后期收敛。

初始解与下界
------------
初始解直接取改进贪心的结果，因此 ALNS 的最终解**永远不会比改进贪心差**。
这一条保证它不会成为四条曲线里最差的那条。
"""

import math
import random
import time
from typing import Dict, List, Optional

from .instance import TeamInstance, coverage_counts
from .greedy import TeamResult
from .greedy_robust import greedy_robust_team


# ---------------------------------------------------------------- 基础工具

def _total_cost(inst: TeamInstance, team: List[int]) -> float:
    return sum(inst.cost[i] for i in team)


def _coverage(inst: TeamInstance, team: List[int]) -> Dict[int, int]:
    return coverage_counts(inst, team)


def _gaps(inst: TeamInstance, cov: Dict[int, int]) -> List[int]:
    return [k for k in inst.task if cov[k] < inst.req.get(k, 1)]


# ---------------------------------------------------------------- 破坏算子

def _destroy_random(inst, team, q, rng):
    """随机拆掉 q 个成员。"""
    team = list(team)
    if len(team) <= 1:
        return team
    q = min(q, len(team) - 1)
    drop = set(rng.sample(team, q))
    return [i for i in team if i not in drop]


def _destroy_worst(inst, team, q, rng):
    """拆掉成本最高的 q 个成员：直接攻击成本大头。"""
    team = list(team)
    if len(team) <= 1:
        return team
    q = min(q, len(team) - 1)
    order = sorted(team, key=lambda x: -inst.cost[x])
    drop = set(order[:q])
    return [i for i in team if i not in drop]


def _destroy_critical(inst, team, q, rng):
    """拆掉“关键技能”的持有人。

    关键技能 = 当前覆盖人数刚好等于需求、且持有人很少的技能。
    这类技能是成本的主要推手，动它最有可能撬动全局成本。
    """
    team = list(team)
    if len(team) <= 1:
        return team

    cov = _coverage(inst, team)
    in_team = set(team)

    # 按“持有人少 + 只是刚好够”排序
    critical = sorted(
        (k for k in inst.task if cov[k] == inst.req.get(k, 1)),
        key=lambda k: len(inst.holders[k]),
    )

    drop = set()
    for k in critical:
        who = [i for i in team if k in inst.skills[i]]
        if who:
            drop.add(min(who, key=lambda x: -inst.cost[x]))
        if len(drop) >= q:
            break

    if not drop:
        return _destroy_random(inst, team, q, rng)

    out = [i for i in team if i not in drop]
    return out if out else team


# ---------------------------------------------------------------- 修复算子

def _repair_greedy(inst, team, rng=None, topk=1, banned=None, ban_ratio=0.5):
    """贪心修复：按单位成本补缺口最高的候选人依次加入。

    topk > 1 时从效率最高的前 topk 个里随机挑一个（随机化贪心），
    用于产生多样性。

    banned 中的候选人效率乘 ban_ratio 惩罚：刚被拆掉的人不该原样补回去，
    否则“拆了再修”等于什么也没做（这是 ALNS 退化最隐蔽的原因）。
    只做惩罚而不彻底禁止，是因为某些技能可能只有这几个人会，硬禁会导致补不上。
    """
    team = list(team)
    cov = _coverage(inst, team)
    in_team = set(team)
    req = {k: inst.req.get(k, 1) for k in inst.task}
    banned = banned or set()

    while True:
        gaps = _gaps(inst, cov)
        if not gaps:
            return team

        gap_set = set(gaps)
        cand = set()
        for k in gaps:
            cand |= inst.holders[k]
        cand -= in_team

        scored = []
        for i in cand:
            g = 0
            for k in inst.skills[i]:
                if k in gap_set and cov[k] < req[k]:
                    g += 1
            if g == 0:
                continue
            score = g / inst.cost[i]
            if i in banned:
                score *= ban_ratio
            scored.append((score, g, i))

        if not scored:
            return None                     # 补不上了

        scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        if topk > 1 and rng is not None:
            i = rng.choice(scored[:min(topk, len(scored))])[2]
        else:
            i = scored[0][2]

        team.append(i)
        in_team.add(i)
        for k in inst.skills[i]:
            if k in cov:
                cov[k] += 1


# ---------------------------------------------------------------- 主程序

def alns_team(inst: TeamInstance,
              max_iter: int = 400,
              time_limit: float = 60.0,
              segment: int = 50,
              q_min: int = 1,
              q_max: Optional[int] = None,
              seed: int = 0,
              init_team: Optional[List[int]] = None) -> TeamResult:
    """自适应大邻域搜索求解鲁棒团队形成。

    Parameters
    ----------
    max_iter : int
        最大迭代轮数。
    time_limit : float
        时间上限（秒），先到者生效。
    segment : int
        每隔多少轮更新一次算子权重。
    q_min, q_max : int
        每轮拆掉的成员数范围。q_max 默认取团队规模的 1/3——
        拆得太少，修复会原路返回同一个解，等于白跑。
    seed : int
        随机种子，保证结果可复现。
    init_team : list or None
        初始解，默认用改进贪心。
    """
    t0 = time.time()
    rng = random.Random(seed)

    req = {k: inst.req.get(k, 1) for k in inst.task}

    # ---------- 初始解 ----------
    if init_team is None:
        init = greedy_robust_team(inst)
        if not init.feasible:
            return TeamResult(init.team, init.cost, False, init.shortage,
                              init.coverage, time.time() - t0, 0)
        init_team = list(init.team)

    cur = list(init_team)
    cur_cost = _total_cost(inst, cur)
    best = list(cur)
    best_cost = cur_cost

    if q_max is None:
        q_max = max(2, len(cur) // 3)

    destroy_ops = [
        ("random", _destroy_random),
        ("worst", _destroy_worst),
        ("critical", _destroy_critical),
    ]
    repair_ops = [
        ("greedy", lambda i, t, r, b: _repair_greedy(i, t, r, topk=1, banned=b)),
        ("greedy_k2", lambda i, t, r, b: _repair_greedy(i, t, r, topk=2, banned=b)),
        ("greedy_k4", lambda i, t, r, b: _repair_greedy(i, t, r, topk=4, banned=b)),
    ]

    dw = [1.0] * len(destroy_ops)
    rw = [1.0] * len(repair_ops)
    ds = [0.0] * len(destroy_ops)
    rs = [0.0] * len(repair_ops)
    dc = [0] * len(destroy_ops)
    rc = [0] * len(repair_ops)

    # 模拟退火：初始温度取当前成本的 3%，按几何速率下降
    T = max(cur_cost * 0.03, 1.0)
    cooling = 0.995

    n_acc = 0
    n_imp = 0

    for it in range(max_iter):
        if time.time() - t0 > time_limit:
            break

        di = rng.choices(range(len(destroy_ops)), weights=dw)[0]
        ri = rng.choices(range(len(repair_ops)), weights=rw)[0]

        q = rng.randint(q_min, max(q_min, q_max))
        partial = destroy_ops[di][1](inst, cur, q, rng)
        if not partial:
            continue

        removed = set(cur) - set(partial)
        new = repair_ops[ri][1](inst, partial, rng, removed)
        if new is None:
            continue

        new_cost = _total_cost(inst, new)
        delta = new_cost - cur_cost

        # 打分：新全局最优 3 分，优于当前 2 分，被接受的劣解 1 分
        score = 0.0
        if new_cost < best_cost - 1e-9:
            best, best_cost = list(new), new_cost
            cur, cur_cost = list(new), new_cost
            score = 3.0
            n_acc += 1
            n_imp += 1
        elif delta < -1e-9:
            cur, cur_cost = list(new), new_cost
            score = 2.0
            n_acc += 1
            n_imp += 1
        elif rng.random() < math.exp(-delta / max(T, 1e-9)):
            cur, cur_cost = list(new), new_cost
            score = 1.0
            n_acc += 1

        ds[di] += score
        rs[ri] += score
        dc[di] += 1
        rc[ri] += 1

        T *= cooling

        # 权重更新：分数归零后重新累计，避免早期高分长期垄断
        if (it + 1) % segment == 0:
            for i in range(len(dw)):
                if dc[i]:
                    dw[i] = 0.7 * dw[i] + 0.3 * (ds[i] / dc[i] + 0.1)
                ds[i], dc[i] = 0.0, 0
            for i in range(len(rw)):
                if rc[i]:
                    rw[i] = 0.7 * rw[i] + 0.3 * (rs[i] / rc[i] + 0.1)
                rs[i], rc[i] = 0.0, 0

    cov = _coverage(inst, best)
    shortage = {k: req[k] - cov[k] for k in inst.task if cov[k] < req[k]}

    return TeamResult(
        team=best,
        cost=best_cost,
        feasible=not shortage,
        shortage=shortage,
        coverage=cov,
        elapsed=time.time() - t0,
        steps=max_iter,
    )
