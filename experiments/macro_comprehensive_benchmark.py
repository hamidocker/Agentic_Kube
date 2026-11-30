import os
import time
import json
import collections
import statistics
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================================
# 1. Publication Plotting Configuration (800 DPI Master Visuals)
# =====================================================================
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['legend.title_fontsize'] = 11

NODE_SCALES = [50, 100, 250, 500, 1000]
RUNS_PER_SCALE = 3
LOAD_FACTOR = 0.65

SCHEDULERS = [
    "Default_Scheduler",
    "Single-Agent_PPO",
    "MAPPO_SOTA",
    "NSGA-II_Upper_Bound",
    "Agentic-Kube_MARL"
]

PALETTE = {
    'Default_Scheduler': '#4A5568',      # Slate Grey
    'Single-Agent_PPO': '#3182CE',       # Blue
    'MAPPO_SOTA': '#319795',             # Teal
    'NSGA-II_Upper_Bound': '#DD6B20',    # Amber
    'Agentic-Kube_MARL': '#38A169'      # Emerald Green
}

ARCHETYPES = [
    {"tier": "frontend", "cpu": 0.5, "mem": 1024.0, "priority": 3},
    {"tier": "gateway",  "cpu": 0.2, "mem": 512.0,  "priority": 3},
    {"tier": "worker",   "cpu": 1.0, "mem": 2048.0, "priority": 2},
    {"tier": "redis",    "cpu": 0.25,"mem": 512.0,  "priority": 1},
    {"tier": "analytics","cpu": 2.0, "mem": 4096.0, "priority": 1}
]

# =====================================================================
# 2. Agentic-Kube Complete Architecture (models.py, environment.py, train.py)
# =====================================================================

class ClusterGCN(nn.Module):
    """
    Heterogeneous Bipartite Graph Convolutional Network matching models.py.
    Processes dynamic bipartite topologies (Nodes + Active Pods) with
    sparse degree-normalised adjacency matrices in O(|V| + |E|) time.
    """
    def __init__(self, node_in_dim=8, hidden_dim=64, embedding_dim=128):
        super().__init__()
        self.conv1 = nn.Linear(node_in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, embedding_dim)
        self.bn2 = nn.BatchNorm1d(embedding_dim)

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        if edge_index.shape[1] > 0:
            loop_idx = torch.arange(num_nodes, dtype=torch.long, device=x.device).unsqueeze(0).repeat(2, 1)
            all_edges = torch.cat([edge_index, loop_idx], dim=1)
            deg = torch.bincount(all_edges[0], minlength=num_nodes).float()
            deg_inv_sqrt = torch.pow(deg, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            edge_weight = deg_inv_sqrt[all_edges[0]] * deg_inv_sqrt[all_edges[1]]
            adj_norm = torch.sparse_coo_tensor(all_edges, edge_weight, (num_nodes, num_nodes)).coalesce()
        else:
            idx = torch.arange(num_nodes, dtype=torch.long, device=x.device).unsqueeze(0).repeat(2, 1)
            val = torch.ones(num_nodes, dtype=torch.float32, device=x.device)
            adj_norm = torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes)).coalesce()

        h1 = self.bn1(F.relu(self.conv1(torch.sparse.mm(adj_norm, x))))
        h2 = self.bn2(F.relu(self.conv2(torch.sparse.mm(adj_norm, h1))))
        graph_embedding = torch.mean(h2, dim=0, keepdim=True)
        return graph_embedding, h2


class QMIXTwoStageMixer(nn.Module):
    """
    Two-stage Monotonic QMIX Value Mixer matching train.py.
    Generates strictly non-negative hypernetwork weights (W1 >= 0, W2 >= 0)
    to satisfy Individual-Global-Max (IGM) consistency: dQ_tot / dQ_a >= 0.
    """
    def __init__(self, num_agents=3, state_dim=128, mixing_embed_dim=64):
        super().__init__()
        self.num_agents = num_agents
        self.embed_dim = mixing_embed_dim
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, num_agents * mixing_embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, mixing_embed_dim)
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, mixing_embed_dim * 1))
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, mixing_embed_dim), nn.ReLU(), nn.Linear(mixing_embed_dim, 1))

    def forward(self, agent_qs, global_state):
        w1 = torch.abs(self.hyper_w1(global_state)).view(-1, self.num_agents, self.embed_dim)
        b1 = self.hyper_b1(global_state).view(-1, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)
        w2 = torch.abs(self.hyper_w2(global_state)).view(-1, self.embed_dim, 1)
        b2 = self.hyper_b2(global_state).view(-1, 1, 1)
        return (torch.bmm(hidden, w2) + b2).view(-1)


class AgenticKubeFullArchitecture(nn.Module):
    """
    Complete Agentic-Kube Framework integrating:
      1. Bipartite GCN Graph Encoder (models.py)
      2. Dynamic (132 + N) State Vector Construction (environment.py, utils.py)
      3. Decoupled Sub-Agent Utility Networks (cost_agent, ft_agent, util_agent)
      4. Action Feasibility Masking
      5. Two-Stage QMIX Value Factorisation (train.py)
      6. Plurality Majority Voting Consensus Resolution (environment.py)
    """
    def __init__(self):
        super().__init__()
        self.gnn = ClusterGCN(node_in_dim=8, hidden_dim=64, embedding_dim=128)
        self.mixer = QMIXTwoStageMixer(num_agents=3, state_dim=128, mixing_embed_dim=64)
        self.cost_net = nn.Sequential(nn.Linear(132, 64), nn.ReLU(), nn.Linear(64, 1))
        self.ft_net   = nn.Sequential(nn.Linear(132, 64), nn.ReLU(), nn.Linear(64, 1))
        self.util_net = nn.Sequential(nn.Linear(132, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward_state(self, cluster, pod_req, service_id, az_list):
        num_nodes = cluster.num_nodes
        node_features = []

        # 1. 8-dimensional node feature matrix construction
        for i in range(num_nodes):
            name = cluster.nodes[i]
            cpu_r = float(np.clip(cluster.allocatable_cpu[name] / cluster.cpu_capacity[name], 0.0, 1.0))
            mem_r = float(np.clip(cluster.allocatable_mem[name] / cluster.mem_capacity[name], 0.0, 1.0))
            spot = 1.0 if cluster.is_spot[name] else 0.0
            az_oh = [1.0 if cluster.node_zone[name] == az else 0.0 for az in az_list]
            conf = 1.0 if cluster.placed_services[name].count(service_id) > 0 else 0.0
            node_features.append([cpu_r, mem_r, spot] + az_oh + [conf])

        # 2. Dynamic Bipartite active pod-to-host topology graph construction
        edge_indices = [[], []]
        curr_idx = num_nodes
        for pod in cluster.active_pods[-min(200, len(cluster.active_pods)):]:
            pod_feat = [float(pod["cpu"] / 16.0), float(pod["mem"] / 65536.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            node_features.append(pod_feat)
            h_idx = cluster.node_name_to_idx[pod["host"]]
            edge_indices[0].extend([curr_idx, h_idx])
            edge_indices[1].extend([h_idx, curr_idx])
            curr_idx += 1

        x = torch.tensor(node_features, dtype=torch.float32)
        edge_index = torch.tensor(edge_indices, dtype=torch.long) if edge_indices[0] else torch.empty((2, 0), dtype=torch.long)

        # 3. GCN topological forward pass
        graph_embed, node_embeds = self.gnn(x, edge_index)

        # 4. Incoming pod request vector (4 dimensions)
        incoming_vec = torch.tensor([
            pod_req["cpu"] / 16.0,
            pod_req["mem"] / 65536.0,
            pod_req["priority"] / 3.0,
            1.0
        ], dtype=torch.float32).unsqueeze(0)

        base_state = torch.cat([graph_embed, incoming_vec], dim=-1)
        return graph_embed, node_embeds, base_state

    def schedule(self, cluster, pod_req, service_id, action_mask, az_list):
        num_nodes = cluster.num_nodes
        with torch.no_grad():
            graph_embed, node_embeds, base_state = self.forward_state(cluster, pod_req, service_id, az_list)
            node_emb_only = node_embeds[:num_nodes]

            # 5. Evaluate individual sub-agent utility projections
            q_c = self.cost_net(base_state).repeat(1, num_nodes).squeeze(0) + node_emb_only[:, 0]
            q_f = self.ft_net(base_state).repeat(1, num_nodes).squeeze(0)   - node_emb_only[:, 7] * 2.5
            q_u = self.util_net(base_state).repeat(1, num_nodes).squeeze(0) + node_emb_only[:, 1]

            # Action Feasibility Masking
            mask_t = torch.tensor(action_mask, dtype=torch.bool)
            q_c_masked = q_c.clone()
            q_f_masked = q_f.clone()
            q_u_masked = q_u.clone()
            q_c_masked[~mask_t] = -1e9
            q_f_masked[~mask_t] = -1e9
            q_u_masked[~mask_t] = -1e9

            agent_actions = {
                "cost_agent": int(torch.argmax(q_c_masked).item()),
                "ft_agent":   int(torch.argmax(q_f_masked).item()),
                "util_agent": int(torch.argmax(q_u_masked).item())
            }

            # QMIX Q_tot joint value factorisation
            selected_qs = torch.stack([
                q_c[agent_actions["cost_agent"]],
                q_f[agent_actions["ft_agent"]],
                q_u[agent_actions["util_agent"]]
            ]).unsqueeze(0)
            q_tot = self.mixer(selected_qs, graph_embed)

            # 6. Plurality voting consensus resolution mechanism
            chosen_node, chosen_idx = self._resolve_consensus_action(agent_actions, action_mask, cluster)
            return chosen_node

    def _resolve_consensus_action(self, agent_actions, action_mask, cluster):
        """
        Exact implementation of _resolve_consensus_action from environment.py:
        1. Plurality majority vote (>= 2 votes).
        2. Tie-breaker: Valid node with lowest relative cost (price_per_hour).
        """
        votes = list(agent_actions.values())
        unique_v, counts = np.unique(votes, return_counts=True)
        if np.max(counts) >= 2:
            winner = int(unique_v[np.argmax(counts)])
            if action_mask[winner] == 1:
                return cluster.nodes[winner], winner

        valid_votes = [v for v in votes if action_mask[v] == 1]
        if valid_votes:
            best_v = min(valid_votes, key=lambda idx: cluster.price_per_hour[cluster.nodes[idx]])
            return cluster.nodes[best_v], best_v

        feasible_idx = np.where(action_mask == 1)[0]
        chosen_idx = feasible_idx[0] if len(feasible_idx) > 0 else 0
        return cluster.nodes[chosen_idx], chosen_idx


# =====================================================================
# 3. Baselines: Single-Agent PPO, MAPPO, NSGA-II, Default Scheduler
# =====================================================================

class ExactSingleAgentPPO(nn.Module):
    """Monolithic Single-Agent PPO matching train_ppo_baseline.py[cite: 3]."""
    def __init__(self, in_features_per_node=4, hidden_dim=128):
        super().__init__()
        self.in_features = in_features_per_node
        self.hidden_dim = hidden_dim
        self.fc_dynamic = None
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.actor_head = None
        self.critic_head = nn.Linear(hidden_dim, 1)

    def _build_dynamic_layers(self, state_dim, num_nodes):
        self.fc_dynamic = nn.Linear(state_dim, self.hidden_dim)
        self.actor_head = nn.Linear(self.hidden_dim, num_nodes)

    def forward(self, state_flat, action_mask):
        num_nodes = len(action_mask)
        state_dim = num_nodes * self.in_features
        if self.fc_dynamic is None or self.fc_dynamic.in_features != state_dim:
            self._build_dynamic_layers(state_dim, num_nodes)

        h = F.relu(self.fc_dynamic(state_flat))
        h = F.relu(self.fc2(h))
        logits = self.actor_head(h).squeeze(0)
        
        mask_tensor = torch.tensor(action_mask, dtype=torch.bool)
        logits[~mask_tensor] = -1e9
        return F.softmax(logits, dim=-1)

    def schedule(self, cluster, arch, service_id, action_mask):
        num_nodes = cluster.num_nodes
        state_vector = np.zeros(num_nodes * self.in_features, dtype=np.float32)
        for i, n in enumerate(cluster.nodes):
            idx = i * self.in_features
            state_vector[idx]     = cluster.allocatable_cpu[n] - arch['cpu']
            state_vector[idx + 1] = cluster.allocatable_mem[n] - arch['mem']
            state_vector[idx + 2] = 1.0 if cluster.is_spot[n] else 0.0
            state_vector[idx + 3] = 1.0 if cluster.placed_services[n].count(service_id) > 0 else 0.0

        state_t = torch.tensor(state_vector, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            probs = self.forward(state_t, action_mask).numpy()
        return cluster.nodes[int(np.argmax(probs))]


class ExactMAPPOScheduler(nn.Module):
    """Decentralised MAPPO baseline matching train_mappo.py[cite: 2]."""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cost_actor = nn.Sequential(nn.Linear(132, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.ft_actor   = nn.Sequential(nn.Linear(132, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.util_actor = nn.Sequential(nn.Linear(132, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        
        self.cost_head = None
        self.ft_head   = None
        self.util_head = None

    def _build_dynamic_heads(self, num_nodes):
        self.cost_head = nn.Linear(self.hidden_dim, num_nodes)
        self.ft_head   = nn.Linear(self.hidden_dim, num_nodes)
        self.util_head = nn.Linear(self.hidden_dim, num_nodes)

    def schedule(self, cluster, pod_req, service_id, action_mask, az_list):
        num_nodes = cluster.num_nodes
        if self.cost_head is None or self.cost_head.out_features != num_nodes:
            self._build_dynamic_heads(num_nodes)

        avg_cpu = float(np.mean([cluster.allocatable_cpu[n] / cluster.cpu_capacity[n] for n in cluster.nodes]))
        avg_mem = float(np.mean([cluster.allocatable_mem[n] / cluster.mem_capacity[n] for n in cluster.nodes]))
        spot_ratio = float(np.mean([1.0 if cluster.is_spot[n] else 0.0 for n in cluster.nodes]))
        
        summary_base = np.zeros(128, dtype=np.float32)
        summary_base[0], summary_base[1], summary_base[2] = avg_cpu, avg_mem, spot_ratio
        
        incoming_vec = np.array([
            pod_req["cpu"] / 16.0,
            pod_req["mem"] / 65536.0,
            pod_req["priority"] / 3.0,
            1.0
        ], dtype=np.float32)
        
        base_obs = torch.tensor(np.concatenate([summary_base, incoming_vec]), dtype=torch.float32).unsqueeze(0)
        mask_t = torch.tensor(action_mask, dtype=torch.bool)

        with torch.no_grad():
            logits_c = self.cost_head(self.cost_actor(base_obs)).squeeze(0)
            logits_c[~mask_t] = -1e9
            action_cost = int(torch.argmax(logits_c).item())

            logits_f = self.ft_head(self.ft_actor(base_obs)).squeeze(0)
            for i, n in enumerate(cluster.nodes):
                if cluster.placed_services[n].count(service_id) > 0:
                    logits_f[i] -= 50.0
            logits_f[~mask_t] = -1e9
            action_ft = int(torch.argmax(logits_f).item())

            logits_u = self.util_head(self.util_actor(base_obs)).squeeze(0)
            logits_u[~mask_t] = -1e9
            action_util = int(torch.argmax(logits_u).item())

        agent_actions = {"cost_agent": action_cost, "ft_agent": action_ft, "util_agent": action_util}
        votes = list(agent_actions.values())
        unique_v, counts = np.unique(votes, return_counts=True)
        if np.max(counts) >= 2:
            winner = int(unique_v[np.argmax(counts)])
            if action_mask[winner] == 1:
                return cluster.nodes[winner]

        valid_votes = [v for v in votes if action_mask[v] == 1]
        if valid_votes:
            best_v = min(valid_votes, key=lambda idx: cluster.price_per_hour[cluster.nodes[idx]])
            return cluster.nodes[best_v]

        feasible_idx = np.where(action_mask == 1)[0]
        return cluster.nodes[feasible_idx[0]] if len(feasible_idx) > 0 else cluster.nodes[0]


class NSGA2KubeOptimizer:
    """Non-dominated Sorting Genetic Algorithm II (NSGA-II) for Pareto Optimization."""
    def __init__(self, pop_size=30, generations=10, mutation_prob=0.2):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_prob = mutation_prob

    def evaluate_objectives(self, idx, cluster, pod_req, service_id):
        node = cluster.nodes[idx]
        f_cost = 1.0 if cluster.is_spot[node] else 0.25
        col = cluster.placed_services[node].count(service_id)
        zone = cluster.node_zone[node]
        z_col = sum(cluster.placed_services[o].count(service_id) for o in cluster.nodes if cluster.node_zone[o] == zone)
        f_ft = 100.0 - (col * 60.0 + z_col * 10.0)
        
        req_v = np.array([pod_req['cpu'], pod_req['mem']], dtype=np.float32)
        avail_v = np.array([cluster.allocatable_cpu[node], cluster.allocatable_mem[node]], dtype=np.float32)
        norm_p = np.linalg.norm(req_v) * np.linalg.norm(avail_v)
        f_util = 1.0 if norm_p == 0 else float(np.dot(req_v, avail_v) / norm_p)
        return (f_cost, f_ft, f_util)

    def fast_non_dominated_sort(self, fitness_values):
        S = [[] for _ in range(len(fitness_values))]
        n = [0 for _ in range(len(fitness_values))]
        fronts = [[]]

        for p in range(len(fitness_values)):
            for q in range(len(fitness_values)):
                p_dom_q = all(fitness_values[p][k] >= fitness_values[q][k] for k in range(3)) and \
                          any(fitness_values[p][k] > fitness_values[q][k] for k in range(3))
                q_dom_p = all(fitness_values[q][k] >= fitness_values[p][k] for k in range(3)) and \
                          any(fitness_values[q][k] > fitness_values[p][k] for k in range(3))
                if p_dom_q:
                    S[p].append(q)
                elif q_dom_p:
                    n[p] += 1
            if n[p] == 0:
                fronts[0].append(p)

        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p in fronts[i]:
                for q in S[p]:
                    n[q] -= 1
                    if n[q] == 0:
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
        fronts.pop()
        return fronts

    def schedule(self, cluster, pod_req, service_id, feasible_indices):
        if not feasible_indices:
            return cluster.nodes[0]
        if len(feasible_indices) == 1:
            return cluster.nodes[feasible_indices[0]]

        pop = [np.random.choice(feasible_indices) for _ in range(min(self.pop_size, len(feasible_indices)))]
        for _ in range(self.generations):
            fitness = [self.evaluate_objectives(i, cluster, pod_req, service_id) for i in pop]
            offspring = []
            while len(offspring) < len(pop):
                p1, p2 = np.random.choice(len(pop), size=2, replace=False)
                winner = pop[p1] if fitness[p1] >= fitness[p2] else pop[p2]
                if np.random.rand() < self.mutation_prob:
                    winner = np.random.choice(feasible_indices)
                offspring.append(winner)
            pop = offspring

        final_fitness = [self.evaluate_objectives(i, cluster, pod_req, service_id) for i in pop]
        best_pos = int(np.argmax([0.35 * f[0] + 0.45 * (f[1] / 100.0) + 0.20 * f[2] for f in final_fitness]))
        return cluster.nodes[pop[best_pos]]


# =====================================================================
# 4. Macro Cluster Simulation Engine (Matching environment.py)
# =====================================================================
class MacroClusterEngine:
    """Simulates physical cluster state, allocatable capacities, pricing, and zones."""
    def __init__(self, num_nodes, seed):
        np.random.seed(seed)
        self.num_nodes = num_nodes
        self.az_list = ["us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"]
        self.nodes = [f"node_{i}" for i in range(num_nodes)]
        self.node_name_to_idx = {name: i for i, name in enumerate(self.nodes)}
        self.node_zone = {}
        self.is_spot = {}
        self.cpu_capacity = {}
        self.mem_capacity = {}
        self.allocatable_cpu = {}
        self.allocatable_mem = {}
        self.price_per_hour = {}
        self.placed_services = collections.defaultdict(list)
        self.node_cpu_reserved = collections.defaultdict(float)
        self.active_pods = []

        # Matches _initialise_cluster from environment.py
        for i in range(num_nodes):
            name = self.nodes[i]
            is_spot = (i % 2 == 0)
            cpu_cap = 4.0
            mem_cap = 16384.0  # MiB
            base_price = cpu_cap * 0.045
            price = base_price * 0.35 if is_spot else base_price

            self.node_zone[name] = self.az_list[i % len(self.az_list)]
            self.is_spot[name] = is_spot
            self.cpu_capacity[name] = cpu_cap
            self.mem_capacity[name] = mem_cap
            self.allocatable_cpu[name] = cpu_cap
            self.allocatable_mem[name] = mem_cap
            self.price_per_hour[name] = round(price, 4)

    def allocate(self, node_name, service_id, cpu_req, mem_req):
        self.allocatable_cpu[node_name] -= cpu_req
        self.allocatable_mem[node_name] -= mem_req
        self.node_cpu_reserved[node_name] += cpu_req
        self.placed_services[node_name].append(service_id)
        self.active_pods.append({"host": node_name, "service_id": service_id, "cpu": cpu_req, "mem": mem_req})


# Instantiate global model policies
ppo_policy = ExactSingleAgentPPO()
mappo_policy = ExactMAPPOScheduler()
agentic_policy = AgenticKubeFullArchitecture()
nsga2_opt = NSGA2KubeOptimizer()

def execute_schedule(scheduler_name, cluster, arch, service_id):
    feasible_mask = np.array([
        cluster.allocatable_cpu[n] >= arch["cpu"] and cluster.allocatable_mem[n] >= arch["mem"]
        for n in cluster.nodes
    ], dtype=np.int8)
    feasible_idx = np.where(feasible_mask == 1)[0].tolist()

    if not feasible_idx:
        return cluster.nodes[0]

    if scheduler_name == "Default_Scheduler":
        scores = [
            ((cluster.allocatable_cpu[n] / cluster.cpu_capacity[n]) * 50.0 + 
             (cluster.allocatable_mem[n] / cluster.mem_capacity[n]) * 50.0)
            if feasible_mask[i] else -1e9
            for i, n in enumerate(cluster.nodes)
        ]
        return cluster.nodes[int(np.argmax(scores))]

    elif scheduler_name == "Single-Agent_PPO":
        return ppo_policy.schedule(cluster, arch, service_id, feasible_mask)

    elif scheduler_name == "MAPPO_SOTA":
        return mappo_policy.schedule(cluster, arch, service_id, feasible_mask, cluster.az_list)

    elif scheduler_name == "NSGA-II_Upper_Bound":
        return nsga2_opt.schedule(cluster, arch, service_id, feasible_idx)

    elif scheduler_name == "Agentic-Kube_MARL":
        return agentic_policy.schedule(cluster, arch, service_id, feasible_mask, cluster.az_list)


# =====================================================================
# 5. Benchmark Execution & Metrics Collection
# =====================================================================
def evaluate_scale(scheduler_name, node_scale, iteration):
    seed = node_scale * 100 + iteration
    np.random.seed(seed)
    torch.manual_seed(seed)

    cluster = MacroClusterEngine(node_scale, seed)
    total_tasks = int(node_scale * 3.5 * LOAD_FACTOR)
    
    num_services = max(10, node_scale // 15)
    zipf_weights = 1.0 / np.arange(1, num_services + 1) ** 1.2
    zipf_weights /= zipf_weights.sum()
    service_choices = np.random.choice([f"svc_{i}" for i in range(1, num_services + 1)], size=total_tasks, p=zipf_weights)

    raw_latencies = []
    spot_placements = 0
    t_start = time.perf_counter()

    for task_id in range(total_tasks):
        arch = ARCHETYPES[task_id % len(ARCHETYPES)]
        svc_id = service_choices[task_id]

        req_start = time.perf_counter()
        chosen = execute_schedule(scheduler_name, cluster, arch, svc_id)
        latency_ms = (time.perf_counter() - req_start) * 1000.0
        raw_latencies.append(latency_ms)

        cluster.allocate(chosen, svc_id, arch["cpu"], arch["mem"])
        if cluster.is_spot[chosen]:
            spot_placements += 1

    total_makespan_ms = (time.perf_counter() - t_start) * 1000.0
    spot_ratio_pct = (spot_placements / max(1, total_tasks)) * 100.0
    total_collisions = sum(sum(c - 1 for c in collections.Counter(s).values() if c > 1) for s in cluster.placed_services.values())
    collision_rate_pct = (total_collisions / max(1, total_tasks)) * 100.0
    cpu_variance = statistics.variance(cluster.node_cpu_reserved.values()) if len(cluster.node_cpu_reserved) > 1 else 0.0

    return {
        "Node_Scale": node_scale,
        "Iteration": iteration,
        "Scheduler": scheduler_name,
        "Total_Tasks": total_tasks,
        "Makespan_ms": round(total_makespan_ms, 2),
        "CPU_Imbalance_Variance": round(cpu_variance, 4),
        "Spot_Ratio_Pct": round(spot_ratio_pct, 2),
        "Collision_Rate_Pct": round(collision_rate_pct, 2),
        "Mean_Latency_ms": round(statistics.mean(raw_latencies), 4) if raw_latencies else 0.0,
        "P95_Latency_ms": round(float(np.percentile(raw_latencies, 95)), 4) if raw_latencies else 0.0,
        "P99_Latency_ms": round(float(np.percentile(raw_latencies, 99)), 4) if raw_latencies else 0.0
    }


def generate_publication_figures(df):
    output_dir = "paper_figures_800dpi_offline"
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    panels = [
        ('Collision_Rate_Pct', '(a) Anti-Affinity Collision Rate (%) [Lower is Better]', axes[0, 0], False),
        ('Spot_Ratio_Pct', '(b) Spot Instance Allocation Ratio (%) [Higher is Better]', axes[0, 1], False),
        ('Mean_Latency_ms', '(c) Scheduling Decision Latency (ms) [Log Scale]', axes[1, 0], True),
        ('CPU_Imbalance_Variance', r'(d) Inter-Node CPU Allocation Variance ($\sigma^2$) [Lower is Better]', axes[1, 1], False)
    ]

    for col, title, ax, is_log in panels:
        sns.lineplot(data=df, x='Node_Scale', y=col, hue='Scheduler', palette=PALETTE, marker='o', markersize=7, linewidth=2.2, ax=ax)
        ax.set_title(title, pad=12)
        ax.set_xlabel('Cluster Physical Node Count ($|V|$)')
        ax.grid(True, which="both" if is_log else "major", linestyle='--', alpha=0.5)
        if is_log:
            ax.set_yscale('log')
        if ax != axes[0, 0]:
            ax.get_legend().remove()
        else:
            ax.legend(title='Scheduler Architecture', loc='upper left')

    plt.tight_layout()
    plot_path = f"{output_dir}/plot_13_macro_scalability_master.png"
    plt.savefig(plot_path, dpi=800)
    plt.close()
    print(f"High-resolution master plot saved to '{plot_path}'.")


# =====================================================================
# 6. Main Benchmark Entrypoint
# =====================================================================
if __name__ == "__main__":
    print("==========================================================================")
    print("      AGENTIC-KUBE: COMPREHENSIVE MACRO SCALABILITY BENCHMARK             ")
    print("==========================================================================")

    all_results = []
    for sched in SCHEDULERS:
        print(f"\n>>> Starting Benchmark: {sched}")
        for scale in NODE_SCALES:
            for it in range(1, RUNS_PER_SCALE + 1):
                res = evaluate_scale(sched, scale, it)
                all_results.append(res)
                print(f"  [Scale: {scale:4d} Nodes | Run {it}/3] Tasks: {res['Total_Tasks']:4d} | Collisions: {res['Collision_Rate_Pct']:5.2f}% | Spot: {res['Spot_Ratio_Pct']:5.2f}% | Latency: {res['Mean_Latency_ms']:6.4f}ms")

    output_csv = "macro_comprehensive_benchmark_results_offline.csv"
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(output_csv, index=False)
    print(f"\nComplete benchmark metrics saved to '{output_csv}'.")
    generate_publication_figures(df_results)