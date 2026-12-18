# -*- coding: utf-8 -*-
"""
真实数据集：DBLP 作者-技能表
============================

数据文件
--------
data/DBLP_DataSet.txt

格式（每行一位作者，等号左边是作者名，右边是他掌握的全部技能，逗号分隔）：

    yu xu =  search, pix, data, handling, xml, dbms, parallel, hadoop, ...
    iosif lazaridis =  quality, queries, approximate

共 5641 位作者、3887 个技能。这是团队形成问题研究中的标准 DBLP 派生数据：
作者取自数据库/数据挖掘领域主要会议，技能取自其论文标题中出现过的技术词。

出处
----
DBLP（https://dblp.org）是计算机领域权威的文献书目数据库。
「作者 → 技能」的构造方式沿用团队形成问题的经典做法：
Lappas, T., Liu, K., & Terzi, E. (2009). Finding a team of experts in social
networks. KDD '09, 467–476.（作者至少 3 篇论文、技能取自其论文标题中的技术词）

实例构造
--------
真实数据只有 5641 人，达不到 N=10000，因此规模梯度取 1000–5000 五档。
每一档从 5641 人中抽样 N 位作者（同一种子下各 α 共用同一批人，保证可比），
再从技能池中挑「中等稀有度」的技能作为任务需求：

- 太热门的技能（持有者超过样本 25%）人手一个，req=2 不花任何代价；
- 太稀有的技能只有一两个人会，req=2 直接把可行域锁死；
- 只有中等稀有度的技能，才能让鲁棒约束产生真实的预算代价。

成本
----
真实数据没有薪资信息，成本按技能数量估算：

    c_i = 100 + 80 * |S_i| + ε,  ε ~ N(0, 30)

即技能越多的人越贵（多面手薪资更高），但单位技能成本更低。
合成数据已经全部弃用，所有实验都在真实数据上构造实例。
"""

import os
import random
from typing import Dict, List, Optional, Set, Tuple

from .instance import TeamInstance, apply_alpha

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DBLP_PATH = os.path.join(PROJECT_ROOT, "data", "DBLP_DataSet.txt")

# 成本模型参数
COST_BASE = 100.0
COST_PER_SKILL = 80.0
COST_NOISE = 30.0
BUDGET_RATIO = 0.9      # 预算系数：B = 0.9 · h · 候选人平均成本


def load_dblp(path: str = DBLP_PATH) -> Tuple[Dict[str, Set[str]], List[str]]:
    """解析 DBLP 作者-技能表。

    Returns
    -------
    author_skills : dict
        作者名 -> 技能集合（小写化）。
    vocab : list
        全部出现过的技能，按首次出现顺序。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到真实数据文件：{path}")

    author_skills: Dict[str, Set[str]] = {}
    vocab: List[str] = []
    seen = set()

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            name, _, rhs = line.partition("=")
            name = name.strip().lower()
            skills = {
                s.strip().lower() for s in rhs.split(",")
                if s.strip()
            }
            if not name or not skills:
                continue
            author_skills[name] = skills
            # 必须按排序遍历：skills 是字符串集合，其迭代顺序由 PYTHONHASHSEED
            # 决定，逐进程随机。若不排序，技能编号会随进程变化，而任务技能的
            # 选取在“持有者人数并列”时以编号为次序，于是同一个 (N, α, seed)
            # 在不同进程/不同机器上会构造出不同实例，实验就无法复现。
            for s in sorted(skills):
                if s not in seen:
                    seen.add(s)
                    vocab.append(s)

    return author_skills, vocab


def stats(path: str = DBLP_PATH) -> dict:
    """数据集统计，用于报告里描述数据规模。"""
    as_, vocab = load_dblp(path)
    sizes = [len(v) for v in as_.values()]
    holder: Dict[str, int] = {}
    for v in as_.values():
        for s in v:
            holder[s] = holder.get(s, 0) + 1

    pop = sorted(holder.values(), reverse=True)
    return {
        "authors": len(as_),
        "skills": len(vocab),
        "skills_per_author_min": min(sizes),
        "skills_per_author_max": max(sizes),
        "skills_per_author_mean": sum(sizes) / len(sizes),
        "top_skill_holders": pop[:5],
        "median_skill_holders": pop[len(pop) // 2],
        "rare_skills_1_holder": sum(1 for c in pop if c == 1),
        "task_skills": None,
    }


def build_real_instance(n: int,
                        alpha: float,
                        seed: int = 1,
                        avg_sample_band: Tuple[float, float] = (0.35, 0.65),
                        data_path: str = DBLP_PATH,
                        task_size: Optional[int] = None) -> TeamInstance:
    """构造一个真实数据实例。

    Parameters
    ----------
    n : int
        抽样的候选人数（上限为真实数据 5641 人）。
    alpha : float
        鲁棒系数。
    seed : int
        抽样种子。同一 seed 下不同 α 共用同一批人。
    avg_sample_band : (float, float)
        任务技能从「按持有者人数升序排列」的技能列表的哪一段取，
        默认取 35%–65% 区间的起始位置，即中等稀有度区间。
    task_size : int or None
        任务技能数。默认 max(50, n // 20)；小规模测试可显式指定更小的值。
    """
    author_skills, vocab = load_dblp(data_path)
    names = sorted(author_skills)          # 固定顺序，保证可复现

    if n > len(names):
        raise ValueError(f"N={n} 超过真实数据规模 {len(names)}")

    rng = random.Random(seed * 100003 + n)
    picked = rng.sample(names, n)
    picked.sort()                          # 排序保证编号稳定

    skill_id = {s: i for i, s in enumerate(vocab)}
    m = len(vocab)
    skills: List[Set[int]] = [set() for _ in range(n)]
    for i, name in enumerate(picked):
        skills[i] = {skill_id[s] for s in author_skills[name]}

    # 反向索引：技能 -> 持有者
    holders: List[Set[int]] = [set() for _ in range(m)]
    for i in range(n):
        for k in skills[i]:
            holders[k].add(i)

    # 成本
    cost = []
    for i in range(n):
        c = COST_BASE + COST_PER_SKILL * len(skills[i]) + rng.gauss(0, COST_NOISE)
        cost.append(max(1.0, c))

    # ---- 任务技能：中等稀有度
    # 过滤：持有者过少（req=2 不可行）或过多（人人都有、不花预算）
    # 小样本（测试用）放松到持有者 ≥ 2，否则可选技能太少
    lo = 2 if n < 60 else 3
    hi = max(lo + 1, int(0.25 * n))
    cand = [k for k in range(m) if lo <= len(holders[k]) <= hi]
    cand.sort(key=lambda k: (len(holders[k]), k))     # 稀有在前

    t_size = task_size if task_size is not None else max(50, n // 20)
    t_size = min(t_size, len(cand))
    start = int(len(cand) * avg_sample_band[0])
    chunk = cand[start:start + t_size]
    if len(chunk) < t_size:                           # 取到尾部不够，往前挪
        start = max(0, len(cand) - t_size)
        chunk = cand[start:start + t_size]
    task = sorted(chunk)

    max_size = max(6, n // 100)
    c_bar = sum(cost) / n
    inst = TeamInstance(
        name=f"real_n{n}_a{alpha:g}_s{seed}",
        n=n,
        m=m,
        skills=skills,
        holders=holders,
        cost=cost,
        task=task,
        req={k: 1 for k in task},
        weight={k: 1.0 for k in task},
        max_size=max_size,
        # 成本预算：B = BUDGET_RATIO · h · 候选人平均成本。
        # 取 0.9 是标定的结果：效率贪心只能用掉 48%~74% 的预算，
        # 剩下的钱正好留给"把便宜人换成贵但覆盖更多人"这类改动——
        # 所有算法差异都产生在这段余钱上。取 0.5 时预算被卡死，
        # 换人一律超支，四个算法给出同一个解，实验没有区分度。
        budget=BUDGET_RATIO * max_size * c_bar,
    )
    apply_alpha(inst, alpha)
    return inst


if __name__ == "__main__":
    import json
    print(json.dumps(stats(), ensure_ascii=False, indent=2))
