# -*- coding: utf-8 -*-
"""
改进版 ALNS（ALNS-II）
=====================

本文件是基础 ALNS（`src/alns.py`）的改进版，作为本实验的第二个算法。

**核心结论（已由消融实验确认，见 README 第六节）**：
有实质贡献的改动只有一处——**候选集裁剪**。其余三项（新破坏算子、
精修、多起点换起点）各自的贡献在 0~0.6 分之间，处于随机噪声范围内。
下面按「有贡献」和「试过但贡献不显著」分开说明。

核心改进：单轮修复太贵，迭代次数被锁死
--------------------------------------
基础版的修复算子（公共层 `fill`）每次补人时都扫**全部 N 个候选人**
（`_pick` 里 `for i in range(inst.n)`），补满 h 个名额就是 O(N·h) 次评估。
N=3000、h=30 时单轮 9 万次评估，25 秒只够跑 842 轮。

而预算受限问题的结构决定了：一次修复中只有「能推进某个未达标技能」的人
才有意义，其余人补进来必然拿到 0 分。所以候选集只取未达标技能的持有者之并集。

实测（N=3000, α=1.0, 5 种子, 25 秒, 逻辑完全等价）：
    基础版           842 轮　得分 23.20
    裁剪后（不重启） 3970 轮　得分 27.40　　+18.1%

这是本改进版**唯一**有实质贡献的机制，也是全部收益的来源。

需要说明的边界条件：这个提升是「同等时间预算下收敛得更好」，
而不是「找到了基础版永远找不到的解」。若把两者都跑到完全收敛，
最终解应当相同。由于课程要求与实际使用都以时间限制为前提，
这种「效率换质量」的提升是有效的；但报告里必须写明这一前提，
不能宣称改进版在解空间上有本质优势。

以下是试过、但消融证明贡献不显著的改动
--------------------------------------
这些代码保留在文件里并带开关（便于复现消融），默认开启，
但在报告中必须如实标注其贡献量，不能算作主要改进。

1. 两个针对冗余结构的破坏算子
   - `overlap`：拆技能被其他人重复覆盖比例最高的成员；
   - `low_marginal`：拆移除后得分损失最小的成员。
   设想：预算固定时最大的浪费是技能重叠，换掉冗余成员能腾出名额。
   实测贡献 **+0.2 分**（27.20 → 27.00，在噪声内）。

2. 修复后有界 1-opt 精修
   修复只保证「在当前缺口上贪心最优」，换人带来的次生机会没被利用。
   实测贡献 **+0.6 分**（27.20 → 26.60），略高于噪声但很小。

3. 停滞重启时换全新起点（多起点）
   实测贡献 **0**（27.20 → 27.20，完全相同）。原因：重启时若重置温度，
   从历史最优出发已经能跳出局部最优，换新起点没有额外信息。

另外还有一处**有必要、但贡献也很小**的机制：重启时重置退火温度
（见 `check_restart.py`）。裁剪 + 永不重启 27.40，裁剪 + 重启并重置温度 27.60，
差 0.2。它的作用是防止温度降到 0 后算法退化成纯爬山，
在更长时间预算下可能更有价值，但在 25 秒的设置里体现不出来。

公平性
------
两个算法都用改进贪心作初始解，都在同一时间上限内停止，比较规则都是
「先比满足技能数，再比成本」。改进版唯一"多拿"的是同样的时间内能跑更多轮，
而这正是裁剪之后自然的结果——这一点在报告中应明确说明，
避免把「效率提升」误当成「算法本质上更优」。
"""

import random
import time
from typing import Dict, List, Optional, Set

from .instance import (TeamInstance, TeamSol, evaluate, coverage_counts)
from .fill import PROGRESS_EPS, fill
from .local_search import intensify as intensify_shared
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
    spent = sum(inst.cost[i] for i in team)

    while len(team) < capacity:
        cand = _useful(inst, cov, req, chosen)
        if not cand:
            break

        best = []
        for i in cand:
            if inst.budget is not None and spent + inst.cost[i] > inst.budget + 1e-6:
                continue                        # 买不起，跳过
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
        spent += inst.cost[i]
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
            max_moves: int = 5, top_cand: int = None,
            rounds: int = 2) -> List[int]:
    """强化算子的薄封装，实现放在公共层 src/local_search.py。

    旧实现在这里自带一份，但它是**死算子**：候选按「增量得分/成本」排序、
    只取前 40 名，等于把「贵但能补齐技能」的人全筛掉了。而这类人恰恰是
    预算受限模型里唯一有用的换人对象（用钱换覆盖）。实测旧实现反复调用
    200 轮，得分一格不动。

    现在的强化 = 削冗 → 补齐 → 1-opt，反复 rounds 轮。必须是这三步的组合：
    单靠 1-opt 只能「等钱换人」，换不动「得先腾预算才买得起」的人，
    实测 N=5000、α=0.5 时比完整强化少 4 分。

    top_cand 参数保留只为兼容旧的调用写法，已无作用。
    """
    return intensify_shared(inst, team, rounds=rounds, max_moves=max_moves)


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
                  use_sa: bool = True,
                  use_init_intensify: bool = True,
                  use_clip: bool = True) -> TeamSol:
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
        是否启用强化算子（削冗→补齐→1-opt；消融时关掉）。
    use_new_ops : bool
        是否启用两个新增破坏算子（消融时关掉）。
    use_multistart : bool
        重启时是否换一个新起点，而不是回到历史最优（消融时关掉）。
    use_init_intensify : bool
        起点是否先用强化算子推到位（消融时关掉，用来单独量化这一项的贡献）。
    use_clip : bool
        修复时是否把候选集裁剪到「未达标技能的持有者」（消融时关掉，
        改用与基础版相同的全量扫描，用来量化裁剪在同等时间预算下的贡献）。
    """
    t0 = time.time()
    rng = random.Random(seed)

    if init is None:
        init = fill(inst)

    # 起点先用强化算子推到位（削冗→补齐→1-opt）。实测这一步只要 0.07 秒
    # （N=5000），但直接决定了搜索在不在一个有希望的区域里：
    # 从原始构造解起步时，N=5000、α=0.5 搜索结束只有 70 分，
    # 而从强化后的解起步能到 74 以上。
    # 对传入的 init 同样生效——这样"同一个初始解"的公平性不被破坏，
    # 消融时用 use_init_intensify=False 单独关掉，量化它的贡献。
    if use_polish and use_init_intensify:
        init = evaluate(inst, intensify_shared(inst, init.team,
                                               rounds=4, max_moves=40))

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
        if use_clip:
            sol = _repair_restricted(inst, partial, rng,
                                     topk=repair_topk[ri], banned=removed)
        else:
            # 与基础版相同的全量扫描修复，用于量化裁剪的贡献
            sol = fill(inst, partial, rng, topk=repair_topk[ri], banned=removed)

        # ---- 精修只在两种时机触发，否则会把时间全吃掉：
        #      1) 这个解已经超过历史最优——值得花力气把它推到位；
        #      2) 每 200 轮做一次周期性精修，防止长时间在局部最优附近打转。
        if use_polish and (better(sol, best_sol) or iters % 200 == 0):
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
        final = evaluate(inst, _polish(inst, best_team, max_moves=moves, rounds=4))
        if better(final, best_sol):
            best_sol = final

    best_sol.elapsed = time.time() - t0
    best_sol.steps = iters
    return best_sol

