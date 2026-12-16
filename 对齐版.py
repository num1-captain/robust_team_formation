import random
import time
import csv
import math
import argparse
from collections import defaultdict, Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===================== 字体配置 =====================
def _configure_fonts():
    from matplotlib import font_manager
    candidates = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei',
                  'Noto Sans CJK SC', 'Source Han Sans SC']
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [f for f in candidates if f in available]
    if chosen:
        plt.rcParams['font.sans-serif'] = chosen + ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        return True
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return False

HAS_CJK_FONT = _configure_fonts()

# ===================== 统一配置（与队友一致） =====================
DATA_PATH = "DBLP_DataSet.txt"
N_LIST = [1000, 2000, 3000, 4000, 5000]
ALPHA_LIST = [round(x * 0.1, 1) for x in range(1, 11)]   # 0.1 ~ 1.0
SEEDS = [1, 2, 3, 4, 5]
ALG_SEED = 7
REAL_TIME = {1000: 15, 2000: 20, 3000: 25, 4000: 35, 5000: 50}
TARGET_SKILL_SIZES = [50, 100, 150, 200, 250]
MAX_SIZE_GRID = [10, 20, 30, 40, 50]


# ===================== 实例对象 =====================
class Instance:
    __slots__ = ("candidates", "target_skills", "max_size", "alpha", "N", "seed")

    def __init__(self, candidates, target_skills, max_size, alpha, N, seed):
        self.candidates = candidates
        self.target_skills = target_skills
        self.max_size = max_size
        self.alpha = alpha
        self.N = N
        self.seed = seed


# ===================== 数据加载 =====================
def load_dblp_raw(file_path=DATA_PATH):
    authors = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            author, skill_part = line.split("=", maxsplit=1)
            skill_set = {s.strip() for s in skill_part.split(",") if s.strip()}
            if skill_set:
                authors.append((author.strip(), skill_set))
    return authors


_DBLP_CACHE = None

def _get_dblp():
    global _DBLP_CACHE
    if _DBLP_CACHE is None:
        _DBLP_CACHE = load_dblp_raw(DATA_PATH)
        print(f"[DBLP] 加载 {len(_DBLP_CACHE)} 位作者，"
              f"{len(set().union(*[s for _, s in _DBLP_CACHE]))} 个技能")
    return _DBLP_CACHE


def build_real(n, alpha, seed):
    authors = _get_dblp()
    rng = random.Random(seed * 1000003 + n)

    n = min(n, len(authors))
    sampled = rng.sample(authors, n)

    idx = min(len(N_LIST) - 1, N_LIST.index(n) if n in N_LIST else 0)
    t_size = TARGET_SKILL_SIZES[idx]
    h = MAX_SIZE_GRID[idx]

    counter = Counter()
    for _, sks in sampled:
        counter.update(sks)
    target_skills = {s for s, _ in counter.most_common(t_size)}

    candidates = {}
    cid = 0
    for _, sks in sampled:
        filtered = sks & target_skills
        if filtered:
            candidates[cid] = (filtered, 1.0)
            cid += 1

    if len(candidates) < h:
        for _, sks in sampled:
            if cid in candidates:
                continue
            candidates[cid] = (sks & target_skills or sks, 1.0)
            cid += 1
            if len(candidates) >= h:
                break

    return Instance(candidates, target_skills, h, alpha, n, seed)


# ===================== 评价规则 =====================
def evaluate(team, inst):
    target = inst.target_skills
    covered_set = set()
    cost = 0.0
    for cid in team:
        sk, co = inst.candidates[cid]
        covered_set.update(sk & target)
        cost += co
    return len(covered_set), cost


def better(a, b):
    if b is None:
        return True
    return (a[0] > b[0]) or (a[0] == b[0] and a[1] < b[1])


def is_feasible(team, inst, alpha):
    if len(team) > inst.max_size:
        return False
    req = math.ceil(1.0 + alpha)
    cnt = defaultdict(int)
    for cid in team:
        for t in inst.candidates[cid][0]:
            cnt[t] += 1
    return all(cnt[t] >= req for t in inst.target_skills)


# ===================== 贪心算法 =====================
def greedy_solve(inst, alpha, mode="robust"):
    candidates = inst.candidates
    target = inst.target_skills
    h = inst.max_size
    req_cnt = math.ceil(1.0 + alpha) if mode == "robust" else 1

    cnt = defaultdict(int)
    team = []
    used = set()
    ids = list(candidates.keys())
    covered_set = set()

    while len(team) < h:
        if mode == "robust":
            if all(cnt[t] >= req_cnt for t in target):
                break
        else:
            if covered_set == target:
                break

        best, best_score = None, -1.0
        for cid in ids:
            if cid in used:
                continue
            sk, co = candidates[cid]
            sk_t = sk & target
            if not sk_t:
                continue
            if mode == "robust":
                gain = sum(max(0, req_cnt - cnt[t]) for t in sk_t)
            else:
                gain = len(sk_t - covered_set)
            if gain <= 0:
                continue
            score = gain / co
            if score > best_score:
                best_score, best = score, cid

        if best is None:
            break
        team.append(best)
        used.add(best)
        for t in candidates[best][0]:
            cnt[t] += 1
        covered_set.update(candidates[best][0] & target)

    covered_cnt = len(covered_set)
    cost = sum(candidates[cid][1] for cid in team)
    return team, covered_cnt, cost


def improved_greedy(inst):
    team, _, _ = greedy_solve(inst, inst.alpha, mode="robust")
    return team


# ===================== 子问题精确基准（BB） =====================
def _sub_instance(inst, sub_n=25, sub_t=40, seed=0):
    rng = random.Random(seed)
    ids = list(inst.candidates.keys())
    sub_ids = rng.sample(ids, min(sub_n, len(ids)))
    sub_cand = {new: inst.candidates[old] for new, old in enumerate(sub_ids)}
    all_sk = set()
    for sk, _ in sub_cand.values():
        all_sk.update(sk & inst.target_skills)
    if not all_sk:
        return {}, set(), 0
    sub_t_set = set(rng.sample(sorted(all_sk), min(sub_t, len(all_sk))))
    sub_cand = {cid: (sk & sub_t_set, co) for cid, (sk, co) in sub_cand.items()
                if sk & sub_t_set}
    return sub_cand, sub_t_set, min(inst.max_size, len(sub_cand))


def branch_and_bound(candidates, full_skill, require_cnt, max_team,
                     max_n=30, node_limit=3_000_000, time_limit=30.0):
    ids = list(candidates.keys())
    n = len(ids)
    if n == 0 or n > max_n:
        return None, {"nodes": 0, "aborted": True}
    order = sorted(range(n),
                   key=lambda i: -len(candidates[ids[i]][0] & full_skill) / candidates[ids[i]][1])
    ids = [ids[i] for i in order]

    best_cost = [float('inf')]
    best_team = [None]
    cnt = defaultdict(int)
    stats = {"nodes": 0, "aborted": False}
    t0 = time.time()

    def lower_bound(start_pos):
        lb = 0.0
        for t in full_skill:
            need = require_cnt - cnt[t]
            if need <= 0:
                continue
            m = float('inf')
            for i in range(start_pos, n):
                cid = ids[i]
                if t in candidates[cid][0] and candidates[cid][1] < m:
                    m = candidates[cid][1]
            if m == float('inf'):
                return float('inf')
            if m > lb:
                lb = m
        return lb

    def dfs(pos, cur_team, cur_cost):
        stats["nodes"] += 1
        if stats["nodes"] > node_limit or (time.time() - t0) > time_limit:
            stats["aborted"] = True
            return
        if len(cur_team) > max_team:
            return
        if all(cnt[t] >= require_cnt for t in full_skill):
            if cur_cost < best_cost[0]:
                best_cost[0] = cur_cost
                best_team[0] = list(cur_team)
            return
        if pos >= n:
            return
        if cur_cost + lower_bound(pos) >= best_cost[0]:
            return
        cid = ids[pos]
        sk, co = candidates[cid]
        cur_team.append(cid)
        for t in sk:
            cnt[t] += 1
        if cur_cost + co < best_cost[0] and len(cur_team) <= max_team:
            dfs(pos + 1, cur_team, cur_cost + co)
        for t in sk:
            cnt[t] -= 1
        cur_team.pop()
        if not stats["aborted"]:
            dfs(pos + 1, cur_team, cur_cost)

    dfs(0, [], 0.0)
    return best_team[0], stats


def sub_optimal_check(inst, alpha, sub_n=25, sub_t=40):
    sub_cand, sub_sk, sub_h = _sub_instance(
        inst, sub_n=sub_n, sub_t=sub_t,
        seed=inst.seed * 31 + int(alpha * 100))
    if not sub_cand or not sub_sk:
        return None, None
    req = math.ceil(1.0 + alpha)
    bb_team, bb_stats = branch_and_bound(sub_cand, sub_sk, req, sub_h,
                                         max_n=30, time_limit=20.0)
    bb_cost = sum(sub_cand[c][1] for c in bb_team) if bb_team else None
    return bb_cost, bb_stats


# ===================== 统一实验网格 =====================
def run_unified(quick=False, do_subopt=True):
    if quick:
        n_list = [1000]
        seeds = [1]
        alphas = [0.1, 0.2, 0.3, 0.4, 0.5]
    else:
        n_list = N_LIST
        seeds = SEEDS
        alphas = ALPHA_LIST

    records = []
    for N in n_list:
        for seed in seeds:
            for alpha in alphas:
                inst = build_real(N, alpha, seed)
                t0 = time.time()
                team_b, cov_b, cost_b = greedy_solve(inst, alpha, mode="base")
                dt_b = time.time() - t0

                t0 = time.time()
                team_r, cov_r, cost_r = greedy_solve(inst, alpha, mode="robust")
                dt_r = time.time() - t0

                row = {
                    "N": N, "seed": seed, "alpha": alpha,
                    "T_size": len(inst.target_skills), "h": inst.max_size,
                    "base_covered": cov_b, "base_cost": cost_b, "base_time": dt_b,
                    "base_feasible": is_feasible(team_b, inst, alpha),
                    "robust_covered": cov_r, "robust_cost": cost_r, "robust_time": dt_r,
                    "robust_feasible": is_feasible(team_r, inst, alpha),
                    "base_team_size": len(team_b), "robust_team_size": len(team_r),
                }

                if do_subopt:
                    bb_cost, bb_stats = sub_optimal_check(inst, alpha,
                                                          sub_n=25, sub_t=40)
                    row["sub_bb_cost"] = bb_cost
                    row["sub_bb_nodes"] = bb_stats["nodes"] if bb_stats else None
                    row["sub_bb_aborted"] = bb_stats["aborted"] if bb_stats else None

                records.append(row)
                print(f"N={N} seed={seed} α={alpha:.1f} | "
                      f"base: cov={cov_b} cost={cost_b:.2f} t={dt_b*1000:.1f}ms | "
                      f"robust: cov={cov_r} cost={cost_r:.2f} t={dt_r*1000:.1f}ms | "
                      f"feas={row['robust_feasible']}")

    if records:
        header = list(records[0].keys())
        with open("greedy_unified.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for r in records:
                w.writerow({k: ("" if v is None else v) for k, v in r.items()})
        print(f"\n>>> 结果已保存至 greedy_unified.csv（{len(records)} 行）")
    return records


# ===================== 绘图 =====================
def draw_plots(records):
    if not records:
        return
    # 图1：N=1000，covered vs alpha
    sub = [r for r in records if r["N"] == 1000]
    if sub:
        alphas = sorted(set(r["alpha"] for r in sub))
        base_cov, robust_cov = [], []
        for a in alphas:
            rows_a = [r for r in sub if abs(r["alpha"] - a) < 1e-9]
            base_cov.append(sum(r["base_covered"] for r in rows_a) / len(rows_a))
            robust_cov.append(sum(r["robust_covered"] for r in rows_a) / len(rows_a))
        plt.figure(figsize=(10, 4.5))
        plt.plot(alphas, base_cov, marker='^',
                 label=("Base Greedy" if not HAS_CJK_FONT else "基础贪心"))
        plt.plot(alphas, robust_cov, marker='o',
                 label=("Robust Greedy" if not HAS_CJK_FONT else "鲁棒贪心"))
        plt.xlabel(r"$\alpha$" if not HAS_CJK_FONT else r"$\alpha$")
        plt.ylabel("Covered Skills" if not HAS_CJK_FONT else "满足技能数")
        plt.title("N=1000: Covered vs alpha" if not HAS_CJK_FONT
                  else "N=1000：满足技能数随α变化")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig("fig_covered_alpha.png", dpi=200); plt.close()

    # 图2：alpha=0.5，cost vs N
    sub = [r for r in records if abs(r["alpha"] - 0.5) < 1e-9]
    if sub:
        Ns = sorted(set(r["N"] for r in sub))
        base_cost, robust_cost = [], []
        for N in Ns:
            rows_n = [r for r in sub if r["N"] == N]
            base_cost.append(sum(r["base_cost"] for r in rows_n) / len(rows_n))
            robust_cost.append(sum(r["robust_cost"] for r in rows_n) / len(rows_n))
        plt.figure(figsize=(10, 4.5))
        plt.plot(Ns, base_cost, marker='^',
                 label=("Base Greedy" if not HAS_CJK_FONT else "基础贪心"))
        plt.plot(Ns, robust_cost, marker='o',
                 label=("Robust Greedy" if not HAS_CJK_FONT else "鲁棒贪心"))
        plt.xlabel("N")
        plt.ylabel("Cost" if not HAS_CJK_FONT else "团队总成本")
        plt.title("Fixed alpha=0.5: Cost vs N" if not HAS_CJK_FONT
                  else "固定α=0.5：成本随N变化")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig("fig_cost_n.png", dpi=200); plt.close()

    # 图3：alpha=0.5，time vs N
    sub = [r for r in records if abs(r["alpha"] - 0.5) < 1e-9]
    if sub:
        Ns = sorted(set(r["N"] for r in sub))
        base_t, robust_t = [], []
        for N in Ns:
            rows_n = [r for r in sub if r["N"] == N]
            base_t.append(sum(r["base_time"] for r in rows_n) / len(rows_n))
            robust_t.append(sum(r["robust_time"] for r in rows_n) / len(rows_n))
        plt.figure(figsize=(10, 4.5))
        plt.plot(Ns, base_t, marker='^',
                 label=("Base Greedy" if not HAS_CJK_FONT else "基础贪心"))
        plt.plot(Ns, robust_t, marker='o',
                 label=("Robust Greedy" if not HAS_CJK_FONT else "鲁棒贪心"))
        plt.xlabel("N")
        plt.ylabel("Time / s" if not HAS_CJK_FONT else "运行时间 / s")
        plt.title("Fixed alpha=0.5: Time vs N" if not HAS_CJK_FONT
                  else "固定α=0.5：运行时间随N变化")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig("fig_time_n.png", dpi=200); plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="冒烟测试：只跑 N=1000, seed=1, α=0.1~0.5")
    parser.add_argument("--no-subopt", action="store_true",
                        help="跳过子问题 BB 精确验证")
    args = parser.parse_args()

    all_rec = run_unified(quick=args.quick, do_subopt=not args.no_subopt)
    draw_plots(all_rec)
    print("全部完成：greedy_unified.csv、fig_covered_alpha.png、fig_cost_n.png、fig_time_n.png")