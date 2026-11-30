import os
import sys
import numpy as np

# --- NumPy 1.x <-> 2.x Pickling Compatibility Shim ---
# Bridges the numpy._core namespace used by NumPy 2.x checkpoints
if not hasattr(np, "_core"):
    import numpy.core as _core
    import numpy.core.numeric as _core_numeric
    import numpy.core.multiarray as _core_multiarray
    sys.modules["numpy._core"] = _core
    sys.modules["numpy._core.numeric"] = _core_numeric
    sys.modules["numpy._core.multiarray"] = _core_multiarray
# -----------------------------------------------------

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from ray.rllib.policy.policy import Policy
from utils import construct_graph_embedding, parse_k8s_cpu, parse_k8s_memory

app = FastAPI()
cost_policy = None
NUM_NODES = 10 

@app.on_event("startup")
def startup_event():
    global cost_policy
    print("\n⏳ Initialising MAPPO Policy for Extender...")
    
    checkpoint_path = os.path.join(
        os.path.dirname(__file__), 
        "mappo_results", 
        "checkpoint_000001", 
        "policies", 
        "cost_policy"
    )
    
    if not os.path.exists(checkpoint_path):
        print(f"\n❌ FATAL ERROR: Policy checkpoint missing at {checkpoint_path}")
        sys.exit(1) 

    cost_policy = Policy.from_checkpoint(checkpoint_path)
    print("✅ MAPPO Policy loaded successfully!\n")

@app.post("/prioritize")
async def prioritize(request: Request):
    payload = await request.json()
    incoming_pod = payload.get("Pod", {})
    available_nodes = payload.get("Nodes", {}).get("Items", [])
    
    if not available_nodes:
        return JSONResponse(content={"HostPriorityList": []})

    state_vector = construct_graph_embedding(incoming_pod, available_nodes)
    action_mask = np.zeros(NUM_NODES, dtype=np.int8)
    
    containers = incoming_pod.get("spec", {}).get("containers", [])
    pod_cpu_req = sum(parse_k8s_cpu(c.get("resources", {}).get("requests", {}).get("cpu", "0")) for c in containers)
    pod_mem_req = sum(parse_k8s_memory(c.get("resources", {}).get("requests", {}).get("memory", "0")) for c in containers)
    
    for i, node in enumerate(available_nodes):
        if i >= NUM_NODES: 
            break
        allocatable = node.get("status", {}).get("allocatable", {})
        if parse_k8s_cpu(allocatable.get("cpu", "0")) >= pod_cpu_req and \
           parse_k8s_memory(allocatable.get("memory", "0")) >= pod_mem_req:
            action_mask[i] = 1
            
    if np.sum(action_mask) == 0:
        action_mask[:min(len(available_nodes), NUM_NODES)] = 1
    
    single_agent_obs = {
        "obs": state_vector,
        "action_mask": action_mask
    }
    
    action, _, _ = cost_policy.compute_single_action(
        obs=single_agent_obs, 
        explore=False
    )
    optimal_node_idx = int(action)
    
    host_priority_list = []
    for i, node in enumerate(available_nodes):
        if i >= NUM_NODES: 
            break
        score = 10 if i == optimal_node_idx else 0
        host_priority_list.append({"Host": node["metadata"]["name"], "Score": score})
        
    return JSONResponse(content={"HostPriorityList": host_priority_list})