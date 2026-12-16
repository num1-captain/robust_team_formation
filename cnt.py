import random
import time
import csv
import math
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

# ===================== 字体配置（带 fallback） =====================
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

SEED = 42
random.seed(SEED)

# ===================== 数据集模块 =====================
def load_dblp_file(file_path="DBLP_DataSet.txt", top_k_skill=15):
    candidate_raw = dict()
    skill_counter = Counter()
    cid = 0
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            _, skill_part = line.split("=", maxsplit=1)
            skill_set = {s.strip() for s in skill_part.split(",") if s.strip()}
            candidate_raw[cid] = skill_set
            for s in skill_set:
                skill_counter[s] += 1
            cid += 1

    target_skills = {s for s, _ in skill_counter.most_common(top_k_skill)}
    candidates = dict()
    new_id = 0
    for sks in candidate_raw.values():
        filtered = sks & target_skills
        if filtered:
            candidates[new_id] = (filtered, 1.0)
            new_id += 1
    return candidates, target_skills


def generate_dataset(n, skill_num=15):
    cand = {}
    for i in range(n):
        skill_size = random.randint(2, 6)
        sk = set(random.sample(range(skill_num), skill_size))
        cost = random.uniform(1, 10)
        cand[i] = (sk, cost)
    return cand


def generate_dataset_full_coverage(n, skill_num=8, max_tries=50):
    for attempt in range(max_tries):
        cand = generate_dataset(n, skill_num)
        if set(range(skill_num)).issubset(get_all_skills(cand)):
            return cand, attempt + 1
    cand = generate_dataset(n, skill_num)
    for s in range(skill_num):
        if not any(s in sk for sk, _ in cand.values()):
            cid = random.choice(list(cand.keys()))
            sk, co = cand[cid]
            cand[cid] = (sk | {s}, co)
    return cand, max_tries


def get_all_skills(candidates):
    full = set()
    for _, (sk, _) in candidates.items():
        full.update(sk)
    return full

# ===================== 鲁棒校验 =====================
def is_robust(team, candidates, full_skill, require_cnt):
    if not team:
        return False
    if require_cnt <= 1:
        cover = set()
        for cid in team:
            cover.update(candidates[cid][0])
        return cover == full_skill

    for remove_cid in team:
        cnt = defaultdict(int)
        for cid in team:
            if cid == remove_cid:
                continue
            for t in candidates[cid][0]:
                cnt[t] += 1
        for t in full_skill:
            if cnt[t] < require_cnt - 1:
                return False
    return True


def team_cost(team, candidates):
    return sum(candidates[c][1] for c in team) if team else None

# ===================== 算法1：基础贪心 =====================
def greedy_baseline(candidates, full_skill):
    covered = set()
    team = []
    used = set()
    ids = list(candidates.keys())
    while covered != full_skill:
        best = None
        best_ratio = -1.0
        for cid in ids:
            if cid in used:
                continue
            sk, co = candidates[cid]
            new_sk = sk - covered
            if not new_sk:
                continue
            ratio = len(new_sk) / co
            if ratio > best_ratio:
                best_ratio = ratio
                best = cid
        if best is None:
            return None
        team.append(best)
        used.add(best)
        covered.update(candidates[best][0])
    return team

# ===================== 算法2：鲁棒贪心（阶梯冗余） =====================
def greedy_robust(candidates, full_skill, alpha):
    require_cnt = math.ceil(1.0 + alpha)
    cnt = defaultdict(int)
    team = []
    used = set()
    ids = list(candidates.keys())
    while True:
        if all(cnt[t] >= require_cnt for t in full_skill):
            break
        best = None
        best_gain = -1.0
        for cid in ids:
            if cid in used:
                continue
            sk, co = candidates[cid]
            gain = sum(max(0, require_cnt - cnt[t]) for t in sk)
            if gain <= 0:
                continue
            gain_ratio = gain / co
            if gain_ratio > best_gain:
                best_gain = gain_ratio
                best = cid
        if best is None:
            return None
        team.append(best)
        used.add(best)
        for t in candidates[best][0]:
            cnt[t] += 1
    return team

# ===================== 算法3：分支限界（修复下界合法性） =====================
def branch_and_bound(candidates, full_skill, require_cnt,
                     max_n=30, node_limit=5_000_000, time_limit=60.0):
    """
    修复说明：
    原 lower_bound 逐技能取最便宜候选人求和，当同一候选人覆盖多个技能时
    会重复计费，导致 lb 偏高（不合法），可能剪掉最优解。
    新下界：
      lb = max_{t in 未覆盖技能} ( 覆盖 t 的最便宜候选人成本 )
    这是合法下界：至少要为"最难覆盖的技能"付一次钱。
    另外保留"某技能剩余无人覆盖 -> inf"的不可行剪枝。
    """
    ids = list(candidates.keys())
    n = len(ids)
    if n > max_n:
        return None

    order = sorted(range(n),
                   key=lambda i: -len(candidates[ids[i]][0]) / candidates[ids[i]][1])
    ids = [ids[i] for i in order]

    best_cost = [float('inf')]
    best_team = [None]
    cnt = defaultdict(int)
    stats = {"nodes": 0, "aborted": False}
    t_start = time.time()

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
            # 合法下界：取 max，而非 sum（sum 会因多技能候选人重复计费）
            if m > lb:
                lb = m
        return lb

    def dfs(pos, cur_team, cur_cost):
        stats["nodes"] += 1
        if stats["nodes"] > node_limit or (time.time() - t_start) > time_limit:
            stats["aborted"] = True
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

        # 选
        cur_team.append(cid)
        for t in sk:
            cnt[t] += 1
        if cur_cost + co < best_cost[0]:
            dfs(pos + 1, cur_team, cur_cost + co)
        for t in sk:
            cnt[t] -= 1
        cur_team.pop()

        # 不选
        if not stats["aborted"]:
            dfs(pos + 1, cur_team, cur_cost)

    dfs(0, [], 0.0)

    # 诊断日志
    if stats["aborted"]:
        print(f"  [BB] 中断返回：nodes={stats['nodes']}, "
              f"time={time.time()-t_start:.2f}s, best={best_cost[0]:.4f}")
    else:
        print(f"  [BB] 正常结束：nodes={stats['nodes']}, "
              f"time={time.time()-t_start:.2f}s, best={best_cost[0]:.4f}")
    return best_team[0]

# ===================== 单组实验 =====================
def run_single_exp(candidates, n_label, dataset_type, alpha_list,
                   target_skill=None):
    full_skill = target_skill if target_skill is not None else get_all_skills(candidates)
    records = []
    print(f"=== 数据集:{dataset_type}, N={n_label}, 技能数:{len(full_skill)} ===")
    for alpha in alpha_list:
        row = {"N": n_label, "dataset": dataset_type, "alpha": alpha}
        req_cnt = math.ceil(1.0 + alpha)

        t0 = time.time()
        sol_base = greedy_baseline(candidates, full_skill)
        base_cost = team_cost(sol_base, candidates)
        row["base_cost"] = base_cost
        row["base_time"] = time.time() - t0
        row["base_ok"] = is_robust(sol_base, candidates, full_skill, req_cnt) if sol_base else False

        t0 = time.time()
        sol_rgr = greedy_robust(candidates, full_skill, alpha)
        rgr_cost = team_cost(sol_rgr, candidates)
        row["rgreedy_cost"] = rgr_cost
        row["rgreedy_time"] = time.time() - t0
        row["rgreedy_ok"] = is_robust(sol_rgr, candidates, full_skill, req_cnt) if sol_rgr else False

        if alpha == 0.0 and base_cost is not None and rgr_cost is not None:
            if abs(base_cost - rgr_cost) > 1e-6:
                print(f"  [警告] alpha=0 时基础贪心与鲁棒贪心成本不一致: "
                      f"{base_cost:.6f} vs {rgr_cost:.6f}")

        sol_bb = None
        if len(candidates) <= 30:
            t0 = time.time()
            sol_bb = branch_and_bound(candidates, full_skill, req_cnt)
            row["bb_cost"] = team_cost(sol_bb, candidates)
            row["bb_time"] = time.time() - t0
        else:
            row["bb_cost"] = None
            row["bb_time"] = None

        if row.get("bb_cost") is not None and rgr_cost is not None and row["bb_cost"] > 0:
            row["approx_ratio"] = rgr_cost / row["bb_cost"]
        else:
            row["approx_ratio"] = None

        records.append(row)
        bc = f"{base_cost:.2f}" if base_cost is not None else "None"
        rc = f"{rgr_cost:.2f}" if rgr_cost is not None else "None"
        bbc = f"{row['bb_cost']:.2f}" if row['bb_cost'] is not None else "None"
        ap = f"{row['approx_ratio']:.4f}" if row["approx_ratio"] is not None else "-"
        print(f"alpha={alpha:.2f}, req={req_cnt} | base={bc} | rgreedy={rc} | bb={bbc} | ratio={ap}")
    return records

# ===================== 批量实验 + 导出 CSV =====================
def batch_experiment(quick=False):
    # 方案 A：扩大 α 范围，让阶梯 1/2/3/4 完整显现
    alpha_list = [round(x * 0.25, 2) for x in range(0, 13)]
    # 0, 0.25, 0.5, ..., 3.0 -> req_cnt = 1,2,2,2,2,3,3,3,3,4,4,4,4
    all_records = []

    # 小规模算例：N=15，保证 BB 一定能跑完（2^15=32768）
    random.seed(SEED)
    cand_small, tries = generate_dataset_full_coverage(n=15, skill_num=8)
    print(f"小规模算例生成成功（尝试 {tries} 次，覆盖 {len(get_all_skills(cand_small))} 个技能）")
    recs_small = run_single_exp(cand_small, n_label=15, dataset_type="small",
                                alpha_list=alpha_list)
    all_records.extend(recs_small)

    # 大规模随机数据集
    N_list = [1000, 2000] if quick else [1000, 2000, 4000, 6000, 8000, 10000]
    for N in N_list:
        random.seed(SEED + N)
        cand = generate_dataset(n=N, skill_num=15)
        recs = run_single_exp(cand, n_label=N, dataset_type="random", alpha_list=alpha_list)
        all_records.extend(recs)

    # DBLP
    try:
        cand_dblp, target_skills_dblp = load_dblp_file("DBLP_DataSet.txt", top_k_skill=15)
        covered = get_all_skills(cand_dblp)
        if not target_skills_dblp.issubset(covered):
            missing = target_skills_dblp - covered
            print(f"警告：DBLP 过滤后缺少目标技能 {missing}，跳过 DBLP 实验")
        else:
            recs_dblp = run_single_exp(
                cand_dblp, n_label=len(cand_dblp), dataset_type="dblp",
                alpha_list=alpha_list, target_skill=target_skills_dblp
            )
            all_records.extend(recs_dblp)
    except FileNotFoundError:
        print("未找到 DBLP_DataSet.txt，跳过 DBLP 实验")

    csv_header = [
        "N", "dataset", "alpha",
        "base_cost", "base_time", "base_ok",
        "rgreedy_cost", "rgreedy_time", "rgreedy_ok",
        "bb_cost", "bb_time", "approx_ratio"
    ]
    with open("exp_result.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_header)
        writer.writeheader()
        for r in all_records:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print("\n>>> 结果已保存至 exp_result.csv")
    return all_records

# ===================== 绘图 =====================
def draw_plots(records, target_alpha=0.5):
    sub = [r for r in records if r["dataset"] == "random" and r["N"] == 2000]
    if sub:
        plt.figure(figsize=(10, 4.5))
        plt.plot([r["alpha"] for r in sub], [r["rgreedy_cost"] for r in sub],
                 marker='o', label=("Robust Greedy" if not HAS_CJK_FONT else "鲁棒贪心"))
        plt.plot([r["alpha"] for r in sub], [r["base_cost"] for r in sub],
                 marker='^', label=("Baseline Greedy" if not HAS_CJK_FONT else "基础贪心"))
        plt.xlabel(r"$\alpha$" if not HAS_CJK_FONT else r"鲁棒系数 $\alpha$")
        plt.ylabel("Total Cost" if not HAS_CJK_FONT else "团队总成本")
        plt.title("Random N=2000: Cost vs alpha" if not HAS_CJK_FONT
                  else "随机数据集 N=2000：鲁棒系数α对总成本影响")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig("fig_cost_alpha.png", dpi=200)
        plt.close()
    else:
        print("警告：records 中无 random N=2000 数据，跳过 fig_cost_alpha.png")

    sub = [r for r in records
           if r["dataset"] == "random" and abs(r["alpha"] - target_alpha) < 1e-3]
    sub.sort(key=lambda x: x["N"])
    if sub:
        plt.figure(figsize=(10, 4.5))
        plt.plot([r["N"] for r in sub], [r["base_time"] for r in sub],
                 marker='^', label=("Baseline Greedy" if not HAS_CJK_FONT else "基础贪心"))
        plt.plot([r["N"] for r in sub], [r["rgreedy_time"] for r in sub],
                 marker='o', label=("Robust Greedy" if not HAS_CJK_FONT else "鲁棒贪心"))
        plt.xlabel("N" if not HAS_CJK_FONT else "候选人数量 N")
        plt.ylabel("Time / s" if not HAS_CJK_FONT else "运行时间 / s")
        plt.title(f"Fixed alpha={target_alpha}: Time vs N" if not HAS_CJK_FONT
                  else rf"固定 $\alpha={target_alpha}$：不同规模N的运行时间对比")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig("fig_time_n.png", dpi=200)
        plt.close()
    else:
        print("警告：records 中无 random 且 alpha≈target_alpha 的数据，跳过 fig_time_n.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="快速冒烟测试：只跑 N=1000,2000")
    args = parser.parse_args()

    all_rec = batch_experiment(quick=args.quick)
    draw_plots(all_rec, target_alpha=0.5)
    print("全部完成：exp_result.csv、fig_cost_alpha.png、fig_time_n.png")