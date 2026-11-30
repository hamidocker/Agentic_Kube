import os
import torch
import numpy as np
import ray
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

from models import gcn_model
from environment import KubeSchedulerEnv

def parse_k8s_cpu(cpu_str):
    """Converts Kubernetes CPU resource strings (e.g. '500m', '4') to float cores."""
    if not cpu_str:
        return 0.0
    cpu_str = str(cpu_str)
    if cpu_str.endswith('m'):
        return float(cpu_str[:-1]) / 1000.0
    return float(cpu_str)

def parse_k8s_memory(mem_str):
    """Converts Kubernetes memory resource strings (e.g. '512Mi', '4Gi') to float MiB."""
    if not mem_str:
        return 0.0
    mem_str = str(mem_str)
    if mem_str.endswith('Ki'):
        return float(mem_str[:-2]) / 1024.0
    if mem_str.endswith('Mi'):
        return float(mem_str[:-2])
    if mem_str.endswith('Gi'):
        return float(mem_str[:-2]) * 1024.0
    if mem_str.endswith('Ti'):
        return float(mem_str[:-2]) * 1024.0 * 1024.0
    try:
        return float(mem_str) / (1024.0 * 1024.0)
    except ValueError:
        return 0.0

def extract_pod_resources(incoming_pod):
    """
    Robustly extracts total CPU and Memory requests from a Kubernetes Pod specification,
    handling single container dicts, container lists, or missing spec fields.
    """
    spec = incoming_pod.get("spec", {}) if isinstance(incoming_pod, dict) else {}
    containers = spec.get("containers", []) if isinstance(spec, dict) else []
    
    if isinstance(containers, dict):
        containers = [containers]
    elif not isinstance(containers, list):
        containers = []

    total_cpu = 0.0
    total_mem = 0.0
    for c in containers:
        if isinstance(c, dict):
            res = c.get("resources", {})
            if isinstance(res, dict):
                reqs = res.get("requests", {})
                if isinstance(reqs, dict):
                    total_cpu += parse_k8s_cpu(reqs.get("cpu", "0"))
                    total_mem += parse_k8s_memory(reqs.get("memory", "0"))
    return total_cpu, total_mem

def construct_graph_embedding(incoming_pod, available_nodes, az_list=None, target_node_dim=10):
    """
    Constructs the GNN topological feature matrix. If the live cluster has fewer 
    nodes than target_node_dim (e.g., 8 vs 10), it dynamically zero-pads the feature matrix.
    """
    if az_list is None:
        az_list = ["us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"]
        
    node_features = []
    
    # 1. Parse real physical nodes (e.g., 8 nodes)
    for node in available_nodes:
        allocatable = node.get("status", {}).get("allocatable", {}) if isinstance(node, dict) else {}
        labels = node.get("metadata", {}).get("labels", {}) if isinstance(node, dict) else {}
        
        cpu_avail = parse_k8s_cpu(allocatable.get("cpu", "4"))
        mem_avail = parse_k8s_memory(allocatable.get("memory", "16Gi"))
        
        cpu_ratio = float(np.clip(cpu_avail / 4.0, 0.0, 1.0))
        mem_ratio = float(np.clip(mem_avail / 16384.0, 0.0, 1.0))
        
        # Detect spot instances via GKE label or pool name
        is_spot = 1.0 if ("spot" in str(labels.get("cloud.google.com/gke-provisioning", "")).lower() or 
                          "spot" in str(node.get("metadata", {}).get("name", "")).lower()) else 0.0
        
        node_az = labels.get("topology.kubernetes.io/zone", az_list[0])
        az_one_hot = [1.0 if node_az == az else 0.0 for az in az_list]
        has_conflict = 0.0
        
        feat = [cpu_ratio, mem_ratio, is_spot] + az_one_hot + [has_conflict]
        node_features.append(feat)
        
    # 2. Zero-pad virtual nodes if cluster size < target_node_dim
    feat_dim = len(node_features[0]) if node_features else 8
    while len(node_features) < target_node_dim:
        node_features.append([0.0] * feat_dim)
        
    x = torch.tensor(node_features[:target_node_dim], dtype=torch.float32)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    
    gcn_model.eval()
    with torch.no_grad():
        cluster_embedding = gcn_model(x, edge_index).squeeze(0).cpu().numpy()
        
    total_cpu_req, total_mem_req = extract_pod_resources(incoming_pod)
    priority = float(incoming_pod.get("spec", {}).get("priority", 1.0)) if isinstance(incoming_pod, dict) else 1.0
    
    incoming_vec = np.array([
        total_cpu_req / 4.0,
        total_mem_req / 16384.0,
        priority / 3.0,
        1.0
    ], dtype=np.float32)
    
    conflict_vector = np.zeros(target_node_dim, dtype=np.float32)
    return np.concatenate((cluster_embedding, incoming_vec, conflict_vector)).astype(np.float32)

def _env_creator(args=None):
    raw_env = KubeSchedulerEnv(num_nodes=10)
    rllib_env = ParallelPettingZooEnv(raw_env)
    qmix_grouping = {"kube_cluster_group": ["cost_agent", "ft_agent", "util_agent"]}
    return rllib_env.with_agent_groups(groups=qmix_grouping)

def load_ray_model(checkpoint_path):
    """
    Initialises Ray, registers the cluster environment, and restores 
    the trained QMIX model from checkpoint.
    """
    from ray.rllib.algorithms.qmix import QMix

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    register_env("kube_scheduler_env", _env_creator)

    abs_path = os.path.abspath(checkpoint_path)
    agent = QMix.from_checkpoint(abs_path)
    return agent