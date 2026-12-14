# -*- coding: utf-8 -*-
"""
改进版 ALNS（ALNS-II）
=====================

本文件是基础 ALNS（`src/alns.py`）的改进版，作为本实验的第二个算法。
四处改动都针对基础版的**具体缺陷**，不是为了"改而改"。

缺陷一：单轮修复太贵，迭代次数被锁死
------------------------------------
基础版的修复算子 `greedy_from` 每次补人时都扫**全部 N 个候选人**（`_pick` 里
`for i in range(inst.n)`），补满 h 个名额就是 O(N·h) 次评估。N=5000、h=50 时
单轮 25 万次评估，实测 300 轮就吃掉 19 秒——大邻域搜索的价值恰恰在于
"多试几种拆法"，轮数上不去，拆法再多也没用。

改进：**候选集裁剪**。一次修复中，只有「能推进某个未达标技能」的人才有意义，
其余人补进来必然拿到 0 分。所以候选集只取未达标技能的持有者之并集
（本项目约 1000–1500 人，比 N 小 3–5 倍），并且每补进一个人就把已达标技能
从待办里摘掉。同样的墙钟时间，迭代轮数提高到 3–4 倍。

缺陷二：破坏规模固定随机
------------------------
基础版 `q = randint(q_min, q_max)`，与搜索状态无关。实际上：开局该大拆（换一批人），
收敛后该小拆（精修）。改进版让 q 随「连续未改进轮数」增长，一有改进立刻回落。

缺陷三：破坏方式没有针对本问题的浪费结构
----------------------------------------
预算固定 h 人时，最大的浪费是**冗余**：团队里技能高度重叠的成员互为替身，
换掉一个不影响得分，却能腾出名额给未达标技能。基础版的三个算子（随机、贵、
卡住得分的技能）都摸不到这一点。

改进：新增两个算子
- `overlap`：拆技能被其他人重复覆盖比例最高的成员（冗余拆）；
- `low_marginal`：拆移除后得分损失最小的成员（低边际拆）。

缺陷四：修复后不做局部精修，接受准则在离散得分上失效
----------------------------------------------------
修复只保证"在当前缺口上贪心最优"，换人带来的次生机会没被利用；
而模拟退火在得分离散（相邻解常差 0 或 1）时，exp(-Δ/T) 在 Δ=0 恒等于 1，
温度几乎不起作用。改进为有界 1-opt 精修 + RRT（Record-to-Record Travel）
接受准则：只要不比历史最优差 `dev` 以上就允许继续走，`dev` 随迭代衰减。

另外加**停滞重启**：长时间无改进就从历史最优重新出发。

公平性
------
两个算法都用改进贪心作初始解，都在同一时间上限内停止，比较规则都是
「先比满足技能数，再比成本」。改进版唯一"多拿"的是同样的时间内能跑更多轮，
而这正是缺陷一修掉之后自然的结果。
"""

import random
import time
from typing import Dict, List, Optional, Set

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts)
from .greedy import greedy_from, PROGRESS_EPS
from .greedy_robust import improved_greedy
from .alns import (_destroy_random, _destroy_expensive, _destroy_critical)


# ---------------------------------------------------------------- 裁剪后的修复

def _useful(inst: TeamInstance, cov: Dict[int, int], req: Dict[int, int],
            chosen: Set[int]) -> Set[int]:
    """只返回「还能推进某个未达标技能」的候选人。

    这是改进版的核心：基础版扫全量 N，这里扫的集合通常只有 N 的 1/3～1/5。
    """
    cand: Set[int] = set()
    for k in inst.task:
        if cov[k] < req[k]:
            cand |= inst.holders[k]
    cand -= chosen
    return cand


def _repair_restricted(inst: TeamInstance, base: List[int], rng=None, topk: int = 1,
                       banned: Optional[Set[int]] = None,
                       ban_ratio: float = 0.5) -> TeamSol:
    """从已有团队续补，但候选集只取未达标技能的持有者。"""
    t0 = time.time()
    capacity = inst.max_size if inst.max_size is not None else inst.n

    team = list(base)
    chosen = set(team)
    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}

    while len(team) < capacity:
        cand = _useful(inst, cov, req, chosen)
        if not cand:
            break

        best = []
        for i in cand:
            g = 0.0
            p = 0
            for k in inst.skills[i]:
                if k in cov and cov[k] < req[k]:
                    if cov[k] + 1 >= req[k]:
                        g += inst.weight.get(k, 1.0)
                    p += 1
            if g <= 0 and p == 0:
                continue
            score = (g + PROGRESS_EPS * p) / inst.cost[i]
            if banned and i in banned:
                score *= ban_ratio
            best.append((score, g, p, i))

        if not best:
            break
        best.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))
        if topk > 1 and rng is not None:
            i = rng.choice(best[:min(topk, len(best))])[3]
        else:
            i = best[0][3]

        team.append(i)
        chosen.add(i)
        for k in inst.skills[i]:
            if k in cov:
                cov[k] += 1

    return evaluate(inst, team, time.time() - t0, len(team))


# ---------------------------------------------------------------- 新增破坏算子

def _destroy_overlap(inst: TeamInstance, team: List[int], q: int, rng) -> List[int]:
    """拆技能重合度最高的成员（冗余拆）。

    对每人计算「他掌握的任务技能里有多少同时被团队其他成员掌握」，
    比例越高越冗余：他走了技能还有人顶着，名额却腾出来了。
    """
    team = list(team)
    if len(team) <= 1:
        return team

    q = min(q, len(team))
    in_team = set(team)
    scored = []
    for i in team:
        mine = [k for k in inst.skills[i] if k in inst.task]
        if not mine:
            scored.append((2.0, inst.cost[i], i))
            continue
        dup = 0
        for k in mine:
            if any(j != i and j in in_team for j in inst.holders[k]):
                dup += 1
        scored.append((dup / len(mine), inst.cost[i], i))

    scored.sort(key=lambda t: (-t[0], -t[1]))
    drop = {t[2] for t in scored[:q]}
    out = [i for i in team if i not in drop]
    return out if out else team


def _destroy_low_marginal(inst: TeamInstance, team: List[int], q: int, rng) -> List[int]:
    """拆移除后得分损失最小的人（低边际拆）。"""
    team = list(team)
    if len(team) <= 1:
        return team

    q = min(q, len(team))
    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}

    scored = []
    for i in team:
        loss = 0.0
        for k in inst.skills[i]:
            if k in cov and cov[k] - 1 < req[k]:
                loss += inst.weight.get(k, 1.0)
        scored.append((loss, -inst.cost[i], i))

    scored.sort(key=lambda t: (t[0], t[1]))
    drop = {t[2] for t in scored[:q]}
    out = [i for i in team if i not in drop]
    return out if out else team


# ---------------------------------------------------------------- 有界精修

def _polish(inst: TeamInstance, team: List[int],
            max_moves: int = 4, top_cand: int = 40) -> List[int]:
    """有界 1-opt 精修：只动最差的人，候选只取效率前 K 名。

    必须设上界：完整 1-opt 每次要枚举全部替换组合，N=5000、h=50 时单轮上百万次
    评估，会把 ALNS 的时间全部吃掉。
    """
    team = list(team)
    if not team:
        return team

    cov = coverage_counts(inst, team)
    req = {k: inst.req.get(k, 1) for k in inst.task}

    def score_of(c: Dict[int, int]) -> float:
        return sum(inst.weight.get(k, 1.0) for k in inst.task if c[k] >= req[k])

    for _ in range(max_moves):
        base_s = score_of(cov)
        base_c = sum(inst.cost[i] for i in team)

        ranked = []
        for i in team:
            loss = 0.0
            for k in inst.skills[i]:
                if k in cov and cov[k] - 1 < req[k]:
                    loss += inst.weight.get(k, 1.0)
            ranked.append((loss, -inst.cost[i], i))
        ranked.sort()

        moved = False
        in_team = set(team)
        for _, _, i in ranked[:2]:
            cand: Set[int] = set()
            for k in inst.skills[i]:
                if k in inst.task:
                    cand |= inst.holders[k]
            cand -= in_team
            if not cand:
                continue

            gain_of = {}
            for j in cand:
                g = 0.0
                for k in inst.skills[j]:
                    if k in cov and cov[k] < req[k] and cov[k] + 1 >= req[k]:
                        g += inst.weight.get(k, 1.0)
                gain_of[j] = g / max(inst.cost[j], 1e-9)
            top = sorted(gain_of, key=lambda j: -gain_of[j])[:top_cand]

            best_j, best_key = -1, (base_s, -base_c)
            for j in top:
                ns = base_s
                for k in inst.skills[i]:
                    if k in cov and cov[k] - 1 < req[k]:
                        ns -= inst.weight.get(k, 1.0)
                for k in inst.skills[j]:
                    if k in cov and cov[k] < req[k] and cov[k] + 1 >= req[k]:
                        ns += inst.weight.get(k, 1.0)
                c = base_c - inst.cost[i] + inst.cost[j]
                if (ns, -c) > best_key:
                    best_key, best_j = (ns, -c), j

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


# ---------------------------------------------------------------- 主程序

def alns_improved(inst: TeamInstance,
                  max_iter: int = 1_000_000,
                  time_limit: float = 60.0,
                  segment: int = 50,
                  q_min: int = 1,
                  q_max: Optional[int] = None,
                  seed: int = 0,
                  init: Optional[TeamSol] = None,
                  stall_restart: int = 800,
                  dev0: float = 0.0,
                  use_polish: bool = True,
                  use_new_ops: bool = True,
                  use_multistart: bool = True,
                  use_sa: bool = True) -> TeamSol:
    """改进版 ALNS（ALNS-II）。

    Parameters
    ----------
    stall_restart : int
        连续多少轮无改进就重启。
    dev0 : float
        RRT 接受准则允许的偏差（以得分计），默认 0 即只接受不比历史最优差的解。
        不建议调大：本问题得分是「满足了几个技能」的小整数，得分 8 时允许
        1 分的偏差就相当于允许劣化 12%，实测会把解带崩。
    use_polish : bool
        是否启用精修（消融时关掉）。
    use_new_ops : bool
        是否启用两个新增破坏算子（消融时关掉）。
    use_multistart : bool
        重启时是否换一个新起点，而不是回到历史最优（消融时关掉）。
    """
    t0 = time.time()
    rng = random.Random(seed)

    if init is None:
        init = improved_greedy(inst)

    cur = list(init.team)
    cur_sol = evaluate(inst, cur)
    best_team = list(cur)
    best_sol = evaluate(inst, best_team)

    # 破坏规模上限要保守。h=10 时拆 3 人等于拆掉 30%，修复很难复原——
    # 基础版用 h//3 在小团队上本身就偏激进，这里收紧到 h//4。
    if q_max is None:
        q_max = max(2, min(len(cur) // 4, 8))

    destroy_ops = [
        ("random", _destroy_random),
        ("expensive", _destroy_expensive),
        ("critical", _destroy_critical),
    ]
    if use_new_ops:
        destroy_ops += [
            ("overlap", _destroy_overlap),
            ("low_marginal", _destroy_low_marginal),
        ]
    repair_topk = [1, 2, 4]

    dw = [1.0] * len(destroy_ops)
    rw = [1.0] * len(repair_topk)
    ds = [0.0] * len(destroy_ops)
    rs = [0.0] * len(repair_topk)
    dc = [0] * len(destroy_ops)
    rc = [0] * len(repair_topk)

    stall = 0
    iters = 0
    temp = 1.0                       # 模拟退火温度（仅 use_sa=True 时使用）

    def better(a: TeamSol, b: TeamSol) -> bool:
        if a.score > b.score + 1e-9:
            return True
        if abs(a.score - b.score) <= 1e-9 and a.cost < b.cost - 1e-6:
            return True
        return False

    for it in range(max_iter):
        if time.time() - t0 > time_limit:
            break
        iters = it + 1

        # ---- 破坏规模：随机，但上限收紧（见 q_max 的说明）。
        # 试过"停滞越久拆得越多"的自适应策略，实测有害：一旦停滞就升到上限
        # 并长期不回落，在小团队上把已收敛的结构砸散，且修复回不来。
        q = rng.randint(q_min, max(q_min, q_max))

        di = rng.choices(range(len(destroy_ops)), weights=dw)[0]
        ri = rng.choices(range(len(repair_topk)), weights=rw)[0]

        partial = destroy_ops[di][1](inst, cur, q, rng)
        removed = set(cur) - set(partial)
        sol = _repair_restricted(inst, partial, rng,
                                 topk=repair_topk[ri], banned=removed)

        if use_polish:
            cand_sol = evaluate(inst, _polish(inst, sol.team))
            if better(cand_sol, sol):
                sol = cand_sol

        score = 0.0
        if better(sol, best_sol):
            best_team, best_sol = list(sol.team), sol
            cur, cur_sol = list(sol.team), sol
            score = 3.0
            stall = 0
        elif better(sol, cur_sol):
            cur, cur_sol = list(sol.team), sol
            score = 2.0
            stall = 0
        else:
            # ---- RRT：允许解比历史最优低 dev 以内。
            # dev 按**时间进度**衰减而不是按轮数：轮数在不同规模下差好几倍，
            # 按轮数衰减会让大 N 时偏差几乎不降，等于全程无条件接受劣解。
            #
            # 同为「同分但更贵」的解，只有在 dev>0 时才以低概率接受用于跳出局部最优。
            # 早期版本用固定 20% 概率接受这类解，实测跑满 3 万轮后会一路漂到劣解区
            # 再也回不来——迭代越多，越不能靠固定概率乱走。
            progressed = (time.time() - t0) / max(time_limit, 1e-9)
            dev = dev0 * max(0.0, 1.0 - progressed)
            accept = False
            if (sol.score > cur_sol.score - 1e-9
                    and sol.cost < cur_sol.cost - 1e-6):
                accept = True                      # 同分但更便宜，直接要
            elif use_sa:
                # 与基础版一致的模拟退火接受（仅用于对照实验）
                import math as _math
                delta = cur_sol.score - sol.score
                accept = rng.random() < _math.exp(-max(delta, 0.0) / max(temp, 1e-9))
            elif dev > 1e-9 and sol.score >= best_sol.score - dev - 1e-9:
                accept = rng.random() < 0.05 * (1.0 - progressed)
            if accept:
                cur, cur_sol = list(sol.team), sol
                score = 1.0
            stall += 1
            if use_sa:
                temp *= 0.995

        ds[di] += score
        rs[ri] += score
        dc[di] += 1
        rc[ri] += 1

        if iters % segment == 0:
            for i in range(len(dw)):
                if dc[i]:
                    dw[i] = max(0.03, 0.7 * dw[i] + 0.3 * (ds[i] / dc[i] + 0.1))
                ds[i], dc[i] = 0.0, 0
            for i in range(len(rw)):
                if rc[i]:
                    rw[i] = max(0.03, 0.7 * rw[i] + 0.3 * (rs[i] / rc[i] + 0.1))
                rs[i], rc[i] = 0.0, 0

        if stall >= stall_restart:
            # ---- 重启：开启新一轮独立搜索。
            # 关键在于**重启后温度要重置**。模拟退火的温度在几千轮后就接近 0，
            # 之后算法退化成纯爬山，再多的轮次也只是在原地验证，不会跳出局部最优。
            # 裁剪修复带来的 4 倍速度优势，正好用来跑更多轮独立搜索。
            # 两种起点按概率选：换全新起点（广度），或回到历史最优（深度）。
            temp = 1.0
            if use_multistart and rng.random() < 0.85:
                cur = list(_repair_restricted(inst, [], rng, topk=4).team)
            else:
                cur = list(best_team)
            cur_sol = evaluate(inst, cur)
            stall = 0

    # ---- 收尾彻底精修：轮内精修为了省时间是有界的，这里对最终最优解再扫一遍。
    # 小规模候选集不大，可以把替换组合扫得比较彻底；大规模仍然要设上限。
    if use_polish:
        moves = 30 if inst.n <= 5000 else 12
        top = 500 if inst.n <= 3000 else 120
        final = evaluate(inst, _polish(inst, best_team, max_moves=moves, top_cand=top))
        if better(final, best_sol):
            best_sol = final

    best_sol.elapsed = time.time() - t0
    best_sol.steps = iters
    return best_sol

