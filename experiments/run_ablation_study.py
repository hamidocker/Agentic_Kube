import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from src.models import ClusterGCN

# Fixed training and evaluation seeds for reproducibility
TRAIN_SEEDS = [101, 102, 103]
EVAL_SEEDS = [42, 43, 44]
TRAIN_STEPS = 1000
OUTPUT_PATH = os.path.join("results", "ablation_study_results.csv")


class AblationScheduler(nn.Module):
    def __init__(self, use_gcn=True, multi_agent=True, mixer_type="qmix"):
        super().__init__()
        self.use_gcn = use_gcn
        self.multi_agent = multi_agent
        self.mixer_type = mixer_type

        if use_gcn:
            # Matches ClusterGCN(node_in_dim, hidden_dim, embedding_dim) in src/models.py
            self.encoder = ClusterGCN(node_in_dim=3, hidden_dim=64, embedding_dim=128)
        else:
            # w/o GCN: 2-layer MLP over flattened node summary features
            self.encoder = nn.Sequential(
                nn.Linear(3, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
            )

        # Node scoring heads: [128-dim global + 3-dim request + 4-dim node] = 135 dims
        if multi_agent:
            self.head_cost = nn.Sequential(nn.Linear(135, 64), nn.ReLU(), nn.Linear(64, 1))
            self.head_ft = nn.Sequential(nn.Linear(135, 64), nn.ReLU(), nn.Linear(64, 1))
            self.head_util = nn.Sequential(nn.Linear(135, 64), nn.ReLU(), nn.Linear(64, 1))
            if mixer_type == "qmix":
                self.hyper_w1 = nn.Linear(128, 3 * 16)
                self.hyper_b1 = nn.Linear(128, 16)
                self.hyper_w2 = nn.Linear(128, 16)
                self.hyper_b2 = nn.Linear(128, 1)
        else:
            # Matched Single-Agent Controller (same GCN encoder + same feasibility mask)
            self.head_single = nn.Sequential(nn.Linear(135, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode_state(self, nodes):
        feats = [[0.0, n["cpu_avail"], n["mem_avail"]] for n in nodes]
        x = torch.tensor(feats, dtype=torch.float32)
        if self.use_gcn:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            batch = torch.zeros(x.size(0), dtype=torch.long)
            return self.encoder(x, edge_index, batch).squeeze(0)
        return self.encoder(x).mean(dim=0)

    def forward_utilities(self, nodes, pod):
        g_emb = self.encode_state(nodes)
        req_vec = torch.tensor([pod["cpu"], pod["mem"], pod["prio"]], dtype=torch.float32)
        base = torch.cat([g_emb, req_vec])

        node_inputs = []
        for n in nodes:
            collision_flag = 1.0 if pod["svc"] in n["services"] else 0.0
            n_vec = torch.tensor(
                [
                    n["cpu_avail"] / n["cpu_cap"],
                    n["mem_avail"] / n["mem_cap"],
                    1.0 if n["is_spot"] else 0.0,
                    collision_flag,
                ],
                dtype=torch.float32,
            )
            node_inputs.append(torch.cat([base, n_vec]))
        x_nodes = torch.stack(node_inputs)

        if self.multi_agent:
            q_c = self.head_cost(x_nodes).squeeze(-1)
            q_f = self.head_ft(x_nodes).squeeze(-1)
            q_u = self.head_util(x_nodes).squeeze(-1)
            return g_emb, (q_c, q_f, q_u)

        q_s = self.head_single(x_nodes).squeeze(-1)
        return g_emb, (q_s,)

    def mix_values(self, g_emb, chosen_q_tuple):
        q_vec = torch.stack(chosen_q_tuple)
        if self.mixer_type == "qmix":
            w1 = torch.abs(self.hyper_w1(g_emb)).view(3, 16)
            b1 = self.hyper_b1(g_emb).view(1, 16)
            hidden = torch.nn.functional.elu(torch.matmul(q_vec.unsqueeze(0), w1) + b1)
            w2 = torch.abs(self.hyper_w2(g_emb)).view(16, 1)
            b2 = self.hyper_b2(g_emb).view(1, 1)
            return (torch.matmul(hidden, w2) + b2).squeeze()
        # Additive VDN mixer
        return torch.sum(q_vec)


def make_cluster(num_nodes, seed):
    _ = np.random.RandomState(seed)
    nodes = []
    for i in range(num_nodes):
        is_spot = (i % 2 == 1)
        cpu_cap = 4.0 if i % 2 == 0 else 8.0
        mem_cap = cpu_cap * 4.0
        nodes.append(
            {
                "cpu_cap": cpu_cap,
                "mem_cap": mem_cap,
                "cpu_avail": cpu_cap,
                "mem_avail": mem_cap,
                "is_spot": is_spot,
                "price": (cpu_cap * 0.05) * (0.3 if is_spot else 1.0),
                "services": [],
            }
        )
    return nodes


def sample_trace(num_tasks, seed):
    rng = np.random.RandomState(seed)
    tasks = []
    for _ in range(num_tasks):
        prof = rng.choice(["cpu", "mem", "bal"], p=[0.4, 0.4, 0.2])
        cpu = rng.uniform(0.5, 2.0) if prof == "cpu" else rng.uniform(0.1, 0.6)
        mem = rng.uniform(2.0, 6.0) if prof == "mem" else rng.uniform(0.5, 2.0)
        tasks.append(
            {
                "cpu": cpu,
                "mem": mem,
                "prio": float(rng.randint(1, 4)),
                "svc": f"svc_{rng.randint(1, 15)}",
            }
        )
    return tasks


def select_host(q_tuple, mask, nodes, tie_break="cost"):
    feas_idx = np.where(mask == 1)[0]
    if len(feas_idx) == 0:
        return None, None

    if len(q_tuple) == 1:
        q_masked = q_tuple[0].detach().numpy().copy()
        q_masked[mask == 0] = -1e9
        idx = int(np.argmax(q_masked))
        return idx, (q_tuple[0][idx],)

    proposals = []
    chosen_qs = []
    for q in q_tuple:
        qm = q.detach().numpy().copy()
        qm[mask == 0] = -1e9
        p_idx = int(np.argmax(qm))
        proposals.append(p_idx)
        chosen_qs.append(q[p_idx])

    # Plurality voting with cost or uniform tie-breaking
    vals, counts = np.unique(proposals, return_counts=True)
    if np.max(counts) >= 2:
        winner = int(vals[np.argmax(counts)])
    elif tie_break == "cost":
        winner = min(proposals, key=lambda idx: nodes[idx]["price"])
    else:
        winner = int(np.random.choice(proposals))
    return winner, tuple(chosen_qs)


def train_and_eval(variant_name, use_gcn, multi_agent, mixer_type, tie_break):
    torch.manual_seed(TRAIN_SEEDS[0])
    np.random.seed(TRAIN_SEEDS[0])

    model = AblationScheduler(
        use_gcn=use_gcn,
        multi_agent=multi_agent,
        mixer_type=mixer_type,
    )
    opt = optim.Adam(model.parameters(), lr=0.001)

    # Train for 1,000 steps under an identical synthetic generator
    rng = np.random.RandomState(TRAIN_SEEDS[0])
    nodes = make_cluster(8, TRAIN_SEEDS[0])
    for step in range(TRAIN_STEPS):
        if step % 25 == 0:
            nodes = make_cluster(8, TRAIN_SEEDS[0] + step)
        pod = {
            "cpu": rng.uniform(0.2, 1.5),
            "mem": rng.uniform(0.5, 4.0),
            "prio": 1.0,
            "svc": f"svc_{rng.randint(1, 12)}",
        }
        mask = np.array(
            [
                1 if (n["cpu_avail"] >= pod["cpu"] and n["mem_avail"] >= pod["mem"]) else 0
                for n in nodes
            ]
        )
        if np.sum(mask) == 0:
            nodes = make_cluster(8, TRAIN_SEEDS[0] + step + 1)
            continue

        g_emb, q_tuple = model.forward_utilities(nodes, pod)
        host_idx, chosen_qs = select_host(q_tuple, mask, nodes, tie_break=tie_break)

        target = nodes[host_idx]
        r_cost = 1.0 if target["is_spot"] else -0.2
        r_ft = -2.0 if pod["svc"] in target["services"] else 0.5
        target["cpu_avail"] -= pod["cpu"]
        target["mem_avail"] -= pod["mem"]
        target["services"].append(pod["svc"])
        utils = [(n["cpu_cap"] - n["cpu_avail"]) / n["cpu_cap"] for n in nodes]
        r_util = -float(np.var(utils)) * 2.0
        team_reward = (r_cost + r_ft + r_util) / 3.0

        q_tot = model.mix_values(g_emb, chosen_qs) if multi_agent else chosen_qs[0]
        loss = (q_tot - torch.tensor(team_reward, dtype=torch.float32)) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Evaluate across 3 test seeds on simulated 8-node and 500-node topologies
    model.eval()
    rows = []
    for scale in [8, 500]:
        num_tasks = 200 if scale == 8 else 1137
        for s_idx, seed in enumerate(EVAL_SEEDS):
            nodes = make_cluster(scale, seed)
            tasks = sample_trace(num_tasks, seed)
            spot_cnt, coll_cnt, placed = 0, 0, 0
            lats = []
            for pod in tasks:
                t0 = time.perf_counter()
                mask = np.array(
                    [
                        1 if (n["cpu_avail"] >= pod["cpu"] and n["mem_avail"] >= pod["mem"]) else 0
                        for n in nodes
                    ]
                )
                if np.sum(mask) == 0:
                    continue
                with torch.no_grad():
                    _, q_tuple = model.forward_utilities(nodes, pod)
                    host_idx, _ = select_host(q_tuple, mask, nodes, tie_break=tie_break)
                lats.append((time.perf_counter() - t0) * 1000.0)

                target = nodes[host_idx]
                if pod["svc"] in target["services"]:
                    coll_cnt += 1
                if target["is_spot"]:
                    spot_cnt += 1
                target["cpu_avail"] -= pod["cpu"]
                target["mem_avail"] -= pod["mem"]
                target["services"].append(pod["svc"])
                placed += 1

            cpu_var = float(np.var([n["cpu_cap"] - n["cpu_avail"] for n in nodes]))
            rows.append(
                {
                    "Variant": variant_name,
                    "Scale": scale,
                    "Iteration": s_idx + 1,
                    "Placed": placed,
                    "Spot_Ratio_Pct": (spot_cnt / max(placed, 1)) * 100.0,
                    "Collision_Rate_Pct": (coll_cnt / max(placed, 1)) * 100.0,
                    "CPU_Variance": cpu_var,
                    "Mean_Latency_ms": float(np.mean(lats)),
                    "P99_Latency_ms": float(np.percentile(lats, 99)),
                }
            )
    return rows


if __name__ == "__main__":
    variants = [
        ("Full_Agentic_Kube", True, True, "qmix", "cost"),
        ("Matched_Single_Agent_GCN", True, False, "none", "cost"),
        ("wo_GCN_MLP_QMIX", False, True, "qmix", "cost"),
        ("wo_QMIX_VDN_Mixer", True, True, "vdn", "cost"),
        ("wo_Cost_TieBreak_Uniform", True, True, "qmix", "uniform"),
    ]
    all_rows = []
    for v_name, u_gcn, m_agent, mix, tb in variants:
        print(f"Running ablation variant: {v_name}...")
        all_rows.extend(train_and_eval(v_name, u_gcn, m_agent, mix, tb))

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df_ablation = pd.DataFrame(all_rows)
    df_ablation.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved ablation telemetry to {OUTPUT_PATH}:")
    summary = (
        df_ablation.groupby(["Scale", "Variant"])[
            ["Spot_Ratio_Pct", "Collision_Rate_Pct", "CPU_Variance", "Mean_Latency_ms"]
        ]
        .agg(["mean", "std"])
        .round(2)
    )
    print(summary)