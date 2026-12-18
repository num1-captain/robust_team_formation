# 公共层接口契约（INTERFACE）

本文件是**两个分支的共同约定**。任何一方都不许单方面改动这里列出的东西；
要改先在这里改，再通知对方重跑。

改动记录在文末「变更历史」。

---

## 1. 问题模型

给定候选人池 X = {1,…,N}，每人具备技能集合 S_i、雇佣成本 c_i；
任务技能集合 T，权重 w_k；鲁棒要求 req(k) ∈ {1,2}。

    求 X' ⊆ X
    s.t.  |X'| ≤ h                  人数上限
          Σ_{i∈X'} c_i ≤ B          成本预算
    max   Σ_{k∈T} w_k · [覆盖人数(k) ≥ req(k)]
    同分时总成本更小者优先。

- `h = max(6, n // 100)`
- `B = 0.9 · h · c̄`，c̄ 为该实例候选人的平均成本
- `req(k) = 2` 当且仅当 k 属于按稀缺度排序的前 `round(α · |T|)` 个技能，其余为 1

**两条约束都必须满足**。只满足人数的解在预算模型下是不可行解，
`evaluate()` 会把它标成 `over=True`，这种行不许进最终结果表。

## 2. 数据结构（`src/instance.py`）

`TeamInstance` 字段：`name, n, m, skills, holders, cost, task, req, weight, max_size, budget`

`TeamSol` 字段：`team, score, covered, cost, size, feasible, shortage, coverage, elapsed, steps, proved, over`

- 只许读，不许增删字段。
- `feasible` 表示「全部技能都满足了」，不是「可行解」——本模型允许放弃技能。
  可行性看 `size ≤ max_size` 且 `over == False`。
- `proved` 恒为 `False`：所有算法都是启发式，报告里不许把结果说成最优。

## 3. 评价口径（`evaluate`）

```python
from src.instance import evaluate
sol = evaluate(inst, team)      # -> TeamSol
```

- `covered` = 满足（覆盖人数 ≥ req）的技能个数
- `score` = 这些技能的权重和（主目标）
- `cost` = 成员成本之和（次级目标）
- `req = 2` 的技能，第一个人不算达标

## 4. 实例构造（只许走这一个入口）

```python
from src.config import build_real
inst = build_real(n, alpha, seed)
```

不要自己抽样、自己造实例。同一 `(n, alpha, seed)` 必须得到逐字节相同的实例
（`src/real_data.py` 里对技能编号做了排序，防止 `PYTHONHASHSEED` 影响结果）。

## 5. 公共层部件（`src/fill.py`、`src/local_search.py`）

这些部件**不属于任何一方的算法创新**，两边都可以直接用：

| 部件 | 签名 | 作用 |
|---|---|---|
| `fill` | `fill(inst, base=None, rng=None, topk=1, banned=None)` | 按「单位成本效率」补人，自动遵守 `h` 与 `B` |
| `polish` | `polish(inst, team, max_moves=40)` | 有界 1-opt：从最贵的成员开始试换，只接受严格改进 |
| `prune` | `prune(inst, team)` | 踢掉「走了也不掉分」的多余成员，腾预算 |
| `intensify` | `intensify(inst, team, rounds=6, max_moves=40)` | 削冗 → 补齐 → 1-opt，反复到不再变好 |

注意：`fill` 的补人规则是「效率 = 增量得分 / 成本」。
不要改成「只看得分增量」——那等于无视成本，会得到超预算或严重浪费的解。

## 6. 算法签名

```python
# 贪心侧
from src.greedy import greedy_team                 # fn(inst) -> TeamSol
from src.greedy_robust import improved_greedy      # fn(inst) -> TeamSol

# ALNS 侧
from src.alns import alns_team                     # fn(inst, time_limit=..., seed=..., init=None)
from src.alns_improved import alns_improved        # 同上，另有关键字开关用于消融
```

约定：

- 任何算法都必须能被 `fn(inst)` 一个参数直接调用（其余参数有默认值）。
- ALNS 侧接受 `init=` 传入同一个初始解，用于公平对比；贪心侧无此参数。
- 贪心类算法不限时间，自然跑完；ALNS 侧按 `src/config.py` 的 `REAL_TIME` 计时。

## 7. 结果 CSV（14 列，顺序固定）

```
N, alpha, seed, algo, covered, score, cost, size, elapsed, iters, task, h, init_covered, init_sec
```

- 文件名：ALNS 侧 `results/alns_real.csv`，贪心侧 `results/greedy_real.csv`
- `algo` 取值：`greedy` / `improved_greedy` / `alns` / `alns_improved`
- 贪心侧 `iters` 填 `0`；`init_covered`/`init_sec` 指公共构造解（`fill`）的覆盖数与耗时
- `elapsed` **不含**初始解构造时间；报告里讲耗时要用 `init_sec + elapsed`
- 每个 `(N, alpha, seed, algo)` 只许出现一行

## 8. 实验网格

- `N ∈ {1000, 2000, 3000, 4000, 5000}`（真实数据只有 5641 人，10000 档物理上做不到，报告中如实说明）
- `alpha ∈ {0.1, 0.2, …, 1.0}`
- `seed ∈ {1, 2, 3, 4, 5}`
- 共 250 个 `(N, alpha, seed)` 组合，每个组合 4 个算法 → 1000 行

## 9. 合并对比

```powershell
python scripts/merge_compare.py
```

读取两份 CSV，按 `(N, alpha, seed)` 对齐，缺行/多行直接报错，
输出 `results/compare_all.csv`（250 行 × 4 算法并排）。

---

## 变更历史

- **v2（2026-12-18）**：模型加入成本预算 `Σc_i ≤ B`，`B = 0.9·h·c̄`。
  原因：只有人数上限时成本不进入目标函数，按「单位成本效率」排序的算法
  天然吃亏，而按「只看得分增量」的解法能白拿 +60% 覆盖——实验变成
  「谁不理会成本谁赢」，四个算法没有可比性。
  公共层新增 `local_search.py`（`polish`/`prune`/`intensify`）。
  **此变更导致此前全部结果作废，两侧都要重跑。**
