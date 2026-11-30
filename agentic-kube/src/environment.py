import numpy as np
import torch
from pettingzoo import ParallelEnv
from gymnasium.spaces import Box, Discrete, Dict

from models import gcn_model

class KubeSchedulerEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "agentic_kube_v2"}

    def __init__(self, num_nodes=10):
        super().__init__()
        self.possible_agents = ["cost_agent", "ft_agent", "util_agent"]
        self.agents = self.possible_agents[:]
        self._agent_ids = set(self.possible_agents)
        self.num_nodes = num_nodes
        self.az_list = ["us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"]
        
        # State tracking
        self.scheduled_pods_count = 0
        self.current_pod = None
        self.cluster_state = None
        self.cluster_full = False
        
        self.action_spaces = {
            agent: Discrete(self.num_nodes) for agent in self.possible_agents
        }
        
        # Observation space: 128 (GCN) + 4 (Pod features) + num_nodes (Collision flags)
        self.obs_dim = 128 + 4 + self.num_nodes
        self.observation_spaces = {
            agent: Dict({
                "obs": Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32),
                "action_mask": Box(low=0, high=1, shape=(self.num_nodes,), dtype=np.int8)
            }) for agent in self.possible_agents
        }

    def reset(self, seed=None, return_info=False, options=None, **kwargs):
        self.agents = self.possible_agents[:]
        self.scheduled_pods_count = 0
        self.cluster_full = False
        
        self.cluster_state = self._initialise_cluster()
        self.current_pod = self._generate_pod_request()
        
        initial_embedding = self._get_graph_embedding(self.cluster_state, self.current_pod)
        mask = self._get_action_mask(self.current_pod)
        
        observations = {
            agent: {"obs": initial_embedding, "action_mask": mask}
            for agent in self.agents
        }
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos

    def step(self, actions):
        # 1. Multi-Agent Consensus Resolution Mechanism
        chosen_node_idx = self._resolve_consensus_action(actions)
        
        # 2. Execute scheduling on physical cluster state
        is_valid = self._schedule_pod(chosen_node_idx)
        
        # 3. Calculate normalised cooperative reward payoffs
        r_cost = self._calculate_cost_reward(chosen_node_idx)
        r_ft = self._calculate_ft_reward(chosen_node_idx)
        r_util = self._calculate_util_reward(chosen_node_idx)
        
        # Consensus alignment incentive
        votes = list(actions.values())
        agreement_count = sum(1 for v in votes if v == chosen_node_idx)
        r_consensus = 0.2 * (agreement_count / len(self.possible_agents))
        
        invalid_penalty = 0.0 if is_valid else -1.0
        
        rewards = {
            "cost_agent": float(np.clip(r_cost + r_consensus + invalid_penalty, -1.0, 1.0)),
            "ft_agent": float(np.clip(r_ft + r_consensus + invalid_penalty, -1.0, 1.0)),
            "util_agent": float(np.clip(r_util + r_consensus + invalid_penalty, -1.0, 1.0))
        }
        
        terminations = {agent: self._is_episode_done() for agent in self.agents}
        truncations = {agent: False for agent in self.agents}
        
        if all(terminations.values()):
            self.agents = []
            observations = {
                agent: {
                    "obs": np.zeros(self.obs_dim, dtype=np.float32),
                    "action_mask": np.ones(self.num_nodes, dtype=np.int8)
                } for agent in self.possible_agents
            }
        else:
            self.current_pod = self._generate_pod_request()
            next_embedding = self._get_graph_embedding(self.cluster_state, self.current_pod)
            mask = self._get_action_mask(self.current_pod)
            
            observations = {
                agent: {"obs": next_embedding, "action_mask": mask}
                for agent in self.agents
            }
            
        infos = {agent: {} for agent in self.agents}
        return observations, rewards, terminations, truncations, infos

    def _resolve_consensus_action(self, actions):
        """Resolves individual agent decisions via plurality voting with utility tie-breaking."""
        votes = [actions[agent] for agent in self.possible_agents]
        unique_votes, counts = np.unique(votes, return_counts=True)
        
        # Majority vote winner
        if np.max(counts) >= 2:
            return int(unique_votes[np.argmax(counts)])
            
        # Tie-breaker: Select the valid node with lowest relative cost and sufficient capacity
        mask = self._get_action_mask(self.current_pod)
        valid_actions = [v for v in votes if mask[v] == 1]
        
        if valid_actions:
            return int(min(valid_actions, key=lambda idx: self.cluster_state["nodes"][idx]["price_per_hour"]))
        return int(votes[0])

    def _get_action_mask(self, pod):
        mask = np.zeros(self.num_nodes, dtype=np.int8)
        for i, node in self.cluster_state["nodes"].items():
            if node["cpu_avail"] >= pod["cpu_req"] and node["mem_avail"] >= pod["mem_req"]:
                mask[i] = 1
        if np.sum(mask) == 0:
            mask[:] = 1  # Fallback to prevent environment deadlock
        return mask

    def _initialise_cluster(self):
        nodes = {}
        for i in range(self.num_nodes):
            is_spot = (i % 2 == 0)
            cpu_cap = float(np.random.choice([4.0, 8.0, 16.0]))
            mem_cap = float((cpu_cap * 4.0) * 1024.0)  # MiB
            base_price = cpu_cap * 0.045
            price = base_price * 0.35 if is_spot else base_price
            
            nodes[i] = {
                "node_id": f"node_{i}",
                "az": self.az_list[i % len(self.az_list)],
                "is_spot": is_spot,
                "cpu_capacity": cpu_cap,
                "mem_capacity": mem_cap,
                "cpu_avail": cpu_cap,
                "mem_avail": mem_cap,
                "price_per_hour": round(price, 4)
            }
        return {"nodes": nodes, "pods": {}}

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _generate_pod_request(self):
        profiles = [
            {"type": "frontend", "cpu_base": 0.5, "mem_base": 512.0},
            {"type": "backend_api", "cpu_base": 1.0, "mem_base": 1024.0},
            {"type": "data_worker", "cpu_base": 2.0, "mem_base": 4096.0},
            {"type": "edge_cache", "cpu_base": 0.25, "mem_base": 256.0}
        ]
        selected = profiles[np.random.choice(len(profiles))]
        var = float(np.random.uniform(0.9, 1.1))
        
        return {
            "pod_id": f"pod_{self.scheduled_pods_count}",
            "service_id": f"svc_{np.random.randint(1, 11)}",  # 10 core microservices
            "type": selected["type"],
            "cpu_req": round(selected["cpu_base"] * var, 2),
            "mem_req": round(selected["mem_base"] * var, 2),
            "priority": float(np.random.randint(1, 4))
        }

    def _schedule_pod(self, chosen_node_idx):
        target = self.cluster_state["nodes"][chosen_node_idx]
        pod = self.current_pod
        
        valid = (target["cpu_avail"] >= pod["cpu_req"]) and (target["mem_avail"] >= pod["mem_req"])
        possible_nodes = sum(
            1 for n in self.cluster_state["nodes"].values()
            if n["cpu_avail"] >= pod["cpu_req"] and n["mem_avail"] >= pod["mem_req"]
        )
        
        if valid:
            target["cpu_avail"] -= pod["cpu_req"]
            target["mem_avail"] -= pod["mem_req"]
            pod["host_node_idx"] = chosen_node_idx
            self.cluster_state["pods"][pod["pod_id"]] = pod
            self.scheduled_pods_count += 1
            self.cluster_full = False
            return True
        else:
            if possible_nodes == 0:
                self.cluster_full = True
            return False

    def _get_graph_embedding(self, cluster_state, incoming_pod):
        node_features = []
        edge_indices = [[], []]
        
        # 1. Construct Node Feature Matrix (8-dimensional)
        for node_id, metrics in cluster_state["nodes"].items():
            cpu_ratio = float(metrics["cpu_avail"] / metrics["cpu_capacity"])
            mem_ratio = float(metrics["mem_avail"] / metrics["mem_capacity"])
            spot_flag = 1.0 if metrics["is_spot"] else 0.0
            
            # One-hot encoded Availability Zone (4 dimensions)
            az_one_hot = [1.0 if metrics["az"] == az else 0.0 for az in self.az_list]
            
            # Anti-affinity conflict indicator (1.0 if node already hosts target service)
            has_service_conflict = 0.0
            for pod in cluster_state["pods"].values():
                if pod["host_node_idx"] == node_id and pod["service_id"] == incoming_pod["service_id"]:
                    has_service_conflict = 1.0
                    break
                    
            feat = [cpu_ratio, mem_ratio, spot_flag] + az_one_hot + [has_service_conflict]
            node_features.append(feat)
            
        # 2. Build Bipartite Host-Pod Edges
        current_idx = len(cluster_state["nodes"])
        for pod_id, pod_data in cluster_state["pods"].items():
            # Pad pod features to 8 dimensions for graph convolution alignment
            pod_feat = [
                float(pod_data["cpu_req"] / 16.0),
                float(pod_data["mem_req"] / 65536.0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ]
            node_features.append(pod_feat)
            host_idx = pod_data["host_node_idx"]
            
            edge_indices[0].extend([current_idx, host_idx])
            edge_indices[1].extend([host_idx, current_idx])
            current_idx += 1

        x = torch.tensor(node_features, dtype=torch.float32)
        if len(edge_indices[0]) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long)
            
        with torch.no_grad():
            cluster_embedding = gcn_model(x, edge_index).squeeze(0).cpu().numpy()
            
        # 3. Dynamic Service Anti-Affinity Conflict Vector across all nodes
        conflict_vector = np.zeros(self.num_nodes, dtype=np.float32)
        for pod in cluster_state["pods"].values():
            if pod["service_id"] == incoming_pod["service_id"]:
                conflict_vector[pod["host_node_idx"]] = 1.0
                
        incoming_pod_vec = np.array([
            incoming_pod["cpu_req"] / 16.0,
            incoming_pod["mem_req"] / 65536.0,
            incoming_pod["priority"] / 3.0,
            1.0
        ], dtype=np.float32)
        
        return np.concatenate((cluster_embedding, incoming_pod_vec, conflict_vector)).astype(np.float32)

    def _calculate_cost_reward(self, chosen_node_idx):
        node = self.cluster_state["nodes"][chosen_node_idx]
        prices = [n["price_per_hour"] for n in self.cluster_state["nodes"].values()]
        min_p, max_p = min(prices), max(prices)
        
        # Normalised cost savings [0, 1]
        cost_savings = 1.0 - ((node["price_per_hour"] - min_p) / (max_p - min_p + 1e-6))
        spot_bonus = 0.2 if node["is_spot"] else 0.0
        return (cost_savings * 0.8) + spot_bonus

    def _calculate_ft_reward(self, chosen_node_idx):
        target_node = self.cluster_state["nodes"][chosen_node_idx]
        target_az = target_node["az"]
        incoming_service_id = self.current_pod["service_id"]
        
        same_node_collisions = 0
        same_az_count = 0
        
        for pod in self.cluster_state["pods"].values():
            if pod["service_id"] == incoming_service_id:
                if pod["host_node_idx"] == chosen_node_idx:
                    same_node_collisions += 1
                elif self.cluster_state["nodes"][pod["host_node_idx"]]["az"] == target_az:
                    same_az_count += 1
                    
        # Severe penalty for co-locating same service on the exact same host
        reward = 1.0 - (0.8 * same_node_collisions) - (0.2 * same_az_count)
        return float(np.clip(reward, -1.0, 1.0))

    def _calculate_util_reward(self, chosen_node_idx):
        node = self.cluster_state["nodes"][chosen_node_idx]
        
        # Compute multi-dimensional cosine similarity for vector packing
        req_vector = np.array([self.current_pod["cpu_req"], self.current_pod["mem_req"]])
        avail_vector = np.array([node["cpu_avail"], node["mem_avail"]])
        
        norm_product = np.linalg.norm(req_vector) * np.linalg.norm(avail_vector)
        if norm_product == 0:
            alignment = 1.0
        else:
            alignment = np.dot(req_vector, avail_vector) / norm_product
            
        return float(alignment)

    def _is_episode_done(self):
        return self.scheduled_pods_count >= 1000 or self.cluster_full