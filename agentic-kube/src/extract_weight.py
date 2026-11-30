import pickle

# --- CRITICAL PATCH START ---
# Inject the missing deserialisation method into Ray's vendored cloudpickle
import ray.cloudpickle.cloudpickle as cp

def _class_setstate(obj, state):
    if isinstance(state, dict):
        obj.__dict__.update(state)

setattr(cp, '_class_setstate', _class_setstate)
# --- CRITICAL PATCH END ---

from ray.rllib.algorithms.algorithm import Algorithm

def extract_weights():
    checkpoint_path = "./mappo_results/checkpoint_000001"
    print(f"Loading checkpoint from {checkpoint_path}...")
    
    # 1. Load the algorithm (the patch will intercept and resolve the unpickling error)
    agent = Algorithm.from_checkpoint(checkpoint_path)
    
    # 2. Extract weights for all multi-agent policies
    extracted_weights = {
        "cost_policy": agent.get_policy("cost_policy").get_weights(),
        "ft_policy": agent.get_policy("ft_policy").get_weights(),
        "util_policy": agent.get_policy("util_policy").get_weights(),
    }
    
    # 3. Save the platform-agnostic weights
    output_path = "./mappo_results/extracted_weights.pkl"
    with open(output_path, "wb") as f:
        pickle.dump(extracted_weights, f)
        
    print(f"✅ Weights successfully extracted and saved to {output_path}")

if __name__ == "__main__":
    extract_weights()