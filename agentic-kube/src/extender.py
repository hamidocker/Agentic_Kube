import os
import sys
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import ray
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

from environment import KubeSchedulerEnv
from utils import construct_graph_embedding, extract_pod_resources, load_ray_model, parse_k8s_cpu, parse_k8s_memory

app = FastAPI(title="Kubernetes MARL-GCN Scheduler Extender", version="2.0.0")

trained_agent = None
blank_memory_state = None
NUM_NODES = 10

def env_creator(args):
    raw_env = KubeSchedulerEnv(num_nodes=NUM_NODES)
    rllib_env = ParallelPettingZooEnv(raw_env)
    qmix_grouping = {"kube_cluster_group": ["cost_agent", "ft_agent", "util_agent"]}
    return rllib_env.with_agent_groups(groups=qmix_grouping)

@app.on_event("startup")
def startup_event():
    global trained_agent, blank_memory_state
    print("⏳ Initialising Ray Engine...")
    ray.init(ignore_reinit_error=True)
    
    print("⏳ Registering Environment Topology...")
    register_env("kube_scheduler_env", env_creator)
    
    checkpoint_dir = os.path.abspath("./deployment_model")
    if not os.path.exists(checkpoint_dir):
        print(f"⚠️ Checkpoint path '{checkpoint_dir}' not found. Initialising in fallback mode.")
        return

    print("⏳ Loading Multi-Agent Policy Checkpoint...")
    trained_agent = load_ray_model(checkpoint_dir)
    blank_memory_state = trained_agent.get_policy("shared_policy").get_initial_state()
    print("✅ Model weights and recurrent memory state initialised successfully.")

@app.post("/filter")
async def filter_nodes(request: Request):
    """Kubernetes Predicate Filter stage: excludes nodes violating hard compute constraints."""
    payload = await request.json()
    pod = payload.get("Pod", {})
    nodes_container = payload.get("Nodes", {})
    nodes = nodes_container.get("items", []) or nodes_container.get("Items", [])
    
    req_cpu, req_mem = extract_pod_resources(pod)
    
    feasible_nodes = []
    failed_nodes = {}
    
    for node in nodes:
        node_name = node.get("metadata", {}).get("name", "unknown")
        allocatable = node.get("status", {}).get("allocatable", {})
        avail_cpu = parse_k8s_cpu(allocatable.get("cpu", "0"))
        avail_mem = parse_k8s_memory(allocatable.get("memory", "0"))
        
        if avail_cpu >= req_cpu and avail_mem >= req_mem:
            feasible_nodes.append(node)
        else:
            failed_nodes[node_name] = "Insufficient CPU or Memory allocatable."
            
    return JSONResponse(content={
        "Nodes": {"items": feasible_nodes},
        "FailedNodes": failed_nodes,
        "Error": ""
    })

@app.post("/prioritize")
async def prioritize(request: Request):
    """
    Kubernetes Priority Scoring endpoint:
    Constructs GNN topological state embeddings, applies 8-node action masking 
    to match the 10-node QMIX action space, executes cooperative consensus voting,
    and returns a valid Kubernetes HostPriorityList.
    """
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(content={"HostPriorityList": [], "Error": "Invalid JSON payload"}, status_code=400)

    pod = payload.get("Pod", {}) if isinstance(payload, dict) else {}
    nodes_container = payload.get("Nodes", {}) if isinstance(payload, dict) else {}
    nodes = nodes_container.get("items", []) or nodes_container.get("Items", []) if isinstance(nodes_container, dict) else []

    if not nodes:
        return JSONResponse(content={"HostPriorityList": []})

    num_physical_nodes = len(nodes)
    req_cpu, req_mem = extract_pod_resources(pod)

    # 1. Construct 142-dim GNN graph state embedding (padded to NUM_NODES=10)
    state_vector = construct_graph_embedding(pod, nodes, target_node_dim=NUM_NODES)

    # 2. Build action mask (Strictly mask out indices >= num_physical_nodes)
    action_mask = np.zeros(NUM_NODES, dtype=np.int8)
    for i in range(min(num_physical_nodes, NUM_NODES)):
        node = nodes[i]
        allocatable = node.get("status", {}).get("allocatable", {}) if isinstance(node, dict) else {}
        avail_cpu = parse_k8s_cpu(allocatable.get("cpu", "0"))
        avail_mem = parse_k8s_memory(allocatable.get("memory", "0"))
        
        if avail_cpu >= req_cpu and avail_mem >= req_mem:
            action_mask[i] = 1

    # Fallback: if all physical nodes are fully saturated, activate all physical nodes
    if np.sum(action_mask[:num_physical_nodes]) == 0:
        action_mask[:min(num_physical_nodes, NUM_NODES)] = 1

    # 3. Formulate Joint Multi-Agent Observations for [cost_agent, ft_agent, util_agent]
    single_agent_obs = {
        "obs": state_vector,
        "action_mask": action_mask
    }
    joint_obs = (single_agent_obs, single_agent_obs, single_agent_obs)

    # 4. Multi-Agent Inference & Consensus Voting
    if trained_agent is not None:
        try:
            joint_action, _, _ = trained_agent.compute_single_action(
                joint_obs,
                state=blank_memory_state,
                policy_id="shared_policy",
                explore=False
            )
            
            # Plurality voting across the 3 cooperative sub-agents
            votes = [int(a) for a in joint_action]
            unique_votes, counts = np.unique(votes, return_counts=True)
            if np.max(counts) >= 2:
                winning_node = int(unique_votes[np.argmax(counts)])
            else:
                winning_node = votes[0]

            # Ensure chosen action is a valid physical node and satisfies the action mask
            if winning_node < num_physical_nodes and action_mask[winning_node] == 1:
                optimal_node_idx = winning_node
            else:
                optimal_node_idx = int(np.argmax(action_mask[:num_physical_nodes]))
        except Exception:
            optimal_node_idx = int(np.argmax(action_mask[:num_physical_nodes]))
    else:
        optimal_node_idx = int(np.argmax(action_mask[:num_physical_nodes]))

    # 5. Format HostPriorityList response for kube-scheduler (0-100 scale)
    host_priorities = []
    for i, node in enumerate(nodes):
        node_name = node.get("metadata", {}).get("name", f"node-{i}") if isinstance(node, dict) else f"node-{i}"
        score = 100 if i == optimal_node_idx else 10
        host_priorities.append({
            "Host": node_name,
            "Score": score
        })

    return JSONResponse(content={"HostPriorityList": host_priorities})

@app.get("/healthz")
def healthz():
    return {"status": "healthy", "engine": "Ray-RLlib-QMIX"}