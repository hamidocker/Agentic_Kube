import os
import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

# 1. Import your existing environment strictly unchanged
from environment import KubeSchedulerEnv 

def env_creator(args):
    """
    Wraps the existing PettingZoo environment.
    Notice we DO NOT use the QMIX agent grouping here, 
    as MAPPO requires explicit, decentralised actors.
    """
    raw_env = KubeSchedulerEnv() # Parameter removed to match your original environment
    return ParallelPettingZooEnv(raw_env)

if __name__ == "__main__":
    print("⏳ Initialising Ray Engine for MAPPO Baseline...")
    ray.init(ignore_reinit_error=True)
    
    register_env("kube_scheduler_env", env_creator)
    
    # 2. Extract observation and action spaces for policy definitions
    # 2. Extract observation and action spaces for a SINGLE agent
    temp_env = env_creator({})
    
    # NEW: Index into a specific agent to get the correct structural footprint
    obs_space = temp_env.observation_space["cost_agent"]
    act_space = temp_env.action_space["cost_agent"]

    # 3. Define individual, non-mixed policies for MAPPO
    policies = {
        "cost_policy": (None, obs_space, act_space, {}),
        "ft_policy": (None, obs_space, act_space, {}),
        "util_policy": (None, obs_space, act_space, {}),
    }

    def policy_mapping_fn(agent_id, *args, **kwargs):
        if agent_id == "cost_agent":
            return "cost_policy"
        elif agent_id == "ft_agent":
            return "ft_policy"
        else:
            return "util_policy"

 
    # 4. Configure the MAPPO Algorithm using PPOConfig
    config = (
        PPOConfig()
        .environment("kube_scheduler_env")
        .framework("torch")
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
        )
        .training(
            gamma=0.99,
            lr=5e-5,
            use_critic=True,
            use_gae=True
        )
        .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0")))
        .env_runners(num_env_runners=2)
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )  # <-- Bypasses the experimental RLModule stack to support action masking
    )

    print("🚀 Commencing MAPPO (Multi-Agent PPO) Offline Training on 10,000-record Alibaba Trace...")
    
    tune.run(
        "PPO",
        name="MAPPO_SOTA_Baseline",
        stop={"training_iteration": 100},  # Set to 100 iterations
        checkpoint_freq=50,                # Saves checkpoints at iteration 50 and 100
        storage_path=os.path.abspath("./mappo_results"),
        config=config.to_dict(),
    )