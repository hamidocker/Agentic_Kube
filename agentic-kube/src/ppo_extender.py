import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import numpy as np

# Re-use your existing parsing utilities
from utils import parse_k8s_cpu, parse_k8s_memory

app = FastAPI()

MAX_NODES = 8
STATE_FEATURES = 4
STATE_DIM = MAX_NODES * STATE_FEATURES
ACTION_DIM = MAX_NODES

# --- PPO Actor-Critic Network (Must match training script exactly) ---
class ActorCriticPPO(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCriticPPO, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.actor = nn.Linear(128, action_dim)
        self.critic = nn.Linear(128, 1)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

# Initialise model and load offline-trained weights
model = ActorCriticPPO(state_dim=STATE_DIM, action_dim=ACTION_DIM)
try:
    # Map the weights directly to the CPU
    model.load_state_dict(torch.load("ppo_baseline.pt", map_location=torch.device('cpu'), weights_only=True))
    print("\n✅ Successfully loaded offline-trained PPO weights.\n")
except Exception as e:
    print(f"\n❌ Failed to load PPO weights: {e}\n")
model.eval()

@app.on_event("startup")
def startup_event():
    print("✅ Single-Agent PPO Baseline API is ready for inference.")

@app.post("/prioritize")
async def prioritize(request: Request):
    payload = await request.json()
    
    incoming_pod = payload.get("Pod", {})
    available_nodes = payload.get("Nodes", {}).get("Items", [])
    
    if not available_nodes:
        return JSONResponse(content={"HostPriorityList": []})

    service_id = str(incoming_pod.get("metadata", {}).get("labels", {}).get("service_id", "unknown"))
    containers = incoming_pod.get("spec", {}).get("containers", [])
    pod_cpu_req = sum(parse_k8s_cpu(c.get("resources", {}).get("requests", {}).get("cpu", "0")) for c in containers)
    pod_mem_req = sum(parse_k8s_memory(c.get("resources", {}).get("requests", {}).get("memory", "0")) for c in containers)

    # Construct the global state vector
    state_vector = np.zeros(STATE_DIM, dtype=np.float32)
    node_names = []
    
    for i, node in enumerate(available_nodes[:MAX_NODES]):
        node_name = node["metadata"]["name"]
        node_names.append(node_name)
        
        allocatable = node.get("status", {}).get("allocatable", {})
        node_cpu = parse_k8s_cpu(allocatable.get("cpu", "0"))
        node_mem = parse_k8s_memory(allocatable.get("memory", "0"))
        is_spot = 1.0 if "spot-pool" in node_name else 0.0
        
        # In a full deployment, you would query the real node state for existing service IDs
        has_collision = 0.0 
        
        idx = i * STATE_FEATURES
        state_vector[idx] = node_cpu - pod_cpu_req
        state_vector[idx+1] = node_mem - pod_mem_req
        state_vector[idx+2] = is_spot
        state_vector[idx+3] = has_collision

    # Execute Inference
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
        # Extract features and pass to the actor head for node scoring
        features = model.forward(state_tensor)
        scores = F.softmax(model.actor(features), dim=-1).squeeze(0).numpy()

    # Format the Kubernetes Response
    host_priority_list = []
    for i, node_name in enumerate(node_names):
        # Convert the probability distribution to a 0-10 K8s scoring scale
        score = int(np.clip(scores[i] * 10, 0, 10))
        host_priority_list.append({"Host": node_name, "Score": score})
        
    return JSONResponse(content={"HostPriorityList": host_priority_list})

@app.get("/healthz")
def healthz():
    return {"status": "ok"}