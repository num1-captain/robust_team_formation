import random
import time
import csv
import matplotlib
matplotlib.use("Agg")          # 不弹窗，避免 plt.show 阻塞
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
SEED = 42
random.seed(SEED)

# ===================== 数据集模块 =====================
def load_dblp_file(file_path="DBLP_DataSet.txt", top_k_skill=15):
    """DBLP 预处理：保留高频前 K 技能作为目标技能集合，过滤无目标技能的候选人"""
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


def get_all_skills(candidates):
    full = set()
    for _, (sk, _) in candidates.items():
        full.update(sk)
    return full

# ===================== 鲁棒校验 =====================
def is_robust(team, candidates, full_skill):
    """单点失效校验：删掉任意一人，剩下人仍覆盖全部技能"""
    for remove_cid in team:
        cover = set()
        for cid in team:
            if cid == remove_cid:
                continue
            cover.update(candidates[cid][0])
        if cover != full_skill:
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

# ===================== 算法2：鲁棒贪心 =====================
def greedy_robust(candidates, full_skill, alpha):
    target_r = 1.0 + alpha
    cnt = defaultdict(int)
    team = []
    used = set()
    ids = list(candidates.keys())
    while True:
        if all(cnt[t] >= target_r for t in full_skill):
            break
        best = None
        best_gain = -1.0
        for cid in ids:
            if cid in used:
                continue
            sk, co = candidates[cid]
            gain = sum(max(0.0, target_r - cnt[t]) for t in sk)
            if gain <= 1e-9:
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

# ===================== 算法3：分支限界（精确最优，仅小规模） =====================
def branch_and_bound(candidates, full_skill, max_n=30):
    """
    精确求解鲁棒最小成本团队。
    关键加速：单点失效鲁棒 <=> 每个技能至少被 2 名成员覆盖（等价），用计数判断 O(|team|)
    额外剪枝：成本下界（每个待补技能取剩余人最小成本的最大值）
    """
    ids = list(candidates.keys())
    n = len(ids)
    if n > max_n:
        return None

    # 按「技能数/成本」排序，先拿到较好可行解，剪枝更强
    order = sorted(range(n), key=lambda i: -len(candidates[ids[i]][0]) / candidates[ids[i]][1])
    ids = [ids[i] for i in order]

    best_cost = [float('inf')]
    best_team = [None]
    cnt = defaultdict(int)

    def lower_bound(start_pos):
        lb = 0.0
        for t in full_skill:
            if cnt[t] >= 2:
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
        if all(cnt[t] >= 2 for t in full_skill):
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

        # 先选
        cur_team.append(cid)
        for t in sk:
            cnt[t] += 1
        if cur_cost + co < best_cost[0]:
            dfs(pos + 1, cur_team, cur_cost + co)
        for t in sk:
            cnt[t] -= 1
        cur_team.pop()

        # 不选
        dfs(pos + 1, cur_team, cur_cost)

    dfs(0, [], 0.0)
    return best_team[0]

# ===================== 单组实验 =====================
def run_single_exp(candidates, n_label, dataset_type, alpha_list):
    full_skill = get_all_skills(candidates)
    records = []
    print(f"=== 数据集:{dataset_type}, N={n_label}, 技能数:{len(full_skill)} ===")
    for alpha in alpha_list:
        row = {"N": n_label, "dataset": dataset_type, "alpha": alpha}

        t0 = time.time()
        sol_base = greedy_baseline(candidates, full_skill)
        base_cost = team_cost(sol_base, candidates)
        row["base_cost"] = base_cost
        row["base_time"] = time.time() - t0
        row["base_ok"] = is_robust(sol_base, candidates, full_skill) if sol_base else False

        t0 = time.time()
        sol_rgr = greedy_robust(candidates, full_skill, alpha)
        rgr_cost = team_cost(sol_rgr, candidates)
        row["rgreedy_cost"] = rgr_cost
        row["rgreedy_time"] = time.time() - t0
        row["rgreedy_ok"] = is_robust(sol_rgr, candidates, full_skill) if sol_rgr else False

        sol_bb = None
        if len(candidates) <= 30:
            t0 = time.time()
            sol_bb = branch_and_bound(candidates, full_skill)
            row["bb_cost"] = team_cost(sol_bb, candidates)
            row["bb_time"] = time.time() - t0
        else:
            row["bb_cost"] = None
            row["bb_time"] = None

        # 近似比 = 鲁棒贪心成本 / 分支限界精确最优成本
        if row.get("bb_cost") and rgr_cost:
            row["approx_ratio"] = rgr_cost / row["bb_cost"]
        else:
            row["approx_ratio"] = None

        records.append(row)
        bc = f"{base_cost:.2f}" if base_cost is not None else "None"
        rc = f"{rgr_cost:.2f}" if rgr_cost is not None else "None"
        bbc = f"{row['bb_cost']:.2f}" if row['bb_cost'] is not None else "None"
        ap = f"{row['approx_ratio']:.4f}" if row['approx_ratio'] is not None else "-"
        print(f"alpha={alpha:.1f} | base={bc} | rgreedy={rc} | bb={bbc} | ratio={ap}")
    return records

# ===================== 批量实验 + 导出 CSV =====================
def batch_experiment():
    alpha_list = [round(x * 0.1, 1) for x in range(0, 11)]
    all_records = []

    # ---- 第 0 组：小规模算例（N=20，8 技能），分支限界算精确最优 ----
    # α=0 表示普通团队形成（不要求冗余），与分支限界的鲁棒最优目标不同，
    # 因此精确解对比组只取 α=0.1~1.0
    alpha_list_bb = [round(x * 0.1, 1) for x in range(1, 11)]
    random.seed(SEED)
    cand_small = generate_dataset(n=20, skill_num=8)
    if set(range(8)).issubset(get_all_skills(cand_small)):
        recs_small = run_single_exp(cand_small, n_label=20, dataset_type="small",
                                    alpha_list=alpha_list_bb)
        all_records.extend(recs_small)
    else:
        print("警告：小规模算例未覆盖全部技能，跳过")

    # ---- 大规模随机数据集 ----
    N_list = [1000, 2000, 4000, 6000, 8000, 10000]
    for N in N_list:
        random.seed(SEED + N)          # 每个规模独立种子，可复现
        cand = generate_dataset(n=N, skill_num=15)
        recs = run_single_exp(cand, n_label=N, dataset_type="random", alpha_list=alpha_list)
        all_records.extend(recs)

    # ---- DBLP ----
    try:
        cand_dblp, target_skills_dblp = load_dblp_file("DBLP_DataSet.txt", top_k_skill=15)
        if not target_skills_dblp.issubset(get_all_skills(cand_dblp)):
            print("警告：DBLP 过滤后无法覆盖全部目标技能，跳过")
        else:
            recs_dblp = run_single_exp(cand_dblp, n_label=len(cand_dblp),
                                       dataset_type="dblp", alpha_list=alpha_list)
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
            writer.writerow(r)
    print("\n>>> 结果已保存至 exp_result.csv")
    return all_records

# ===================== 绘图 =====================
def draw_plots(records, target_alpha=0.5):
    plt.figure(figsize=(10, 4.5))
    sub = [r for r in records if r["dataset"] == "random" and r["N"] == 2000]
    plt.plot([r["alpha"] for r in sub], [r["rgreedy_cost"] for r in sub], marker='o', label="鲁棒贪心")
    plt.plot([r["alpha"] for r in sub], [r["base_cost"] for r in sub], marker='^', label="基础贪心")
    plt.xlabel(r"鲁棒系数 $\alpha$")
    plt.ylabel("团队总成本")
    plt.title("随机数据集 N=2000：鲁棒系数α对总成本影响")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig("fig_cost_alpha.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 4.5))
    sub = [r for r in records if r["dataset"] == "random" and abs(r["alpha"] - target_alpha) < 1e-3]
    sub.sort(key=lambda x: x["N"])
    plt.plot([r["N"] for r in sub], [r["base_time"] for r in sub], marker='^', label="基础贪心")
    plt.plot([r["N"] for r in sub], [r["rgreedy_time"] for r in sub], marker='o', label="鲁棒贪心")
    plt.xlabel("候选人数量 N"); plt.ylabel("运行时间 / s")
    plt.title(rf"固定 $\alpha={target_alpha}$：不同规模N的运行时间对比")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig("fig_time_n.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    all_rec = batch_experiment()
    draw_plots(all_rec, target_alpha=0.5)
    print("全部完成：exp_result.csv、fig_cost_alpha.png、fig_time_n.png")
