import os
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.algorithms.qmix import QMixConfig
from ray.rllib.policy.policy import PolicySpec
from gymnasium.spaces import Tuple

from environment import KubeSchedulerEnv

def env_creator(args):
    raw_env = KubeSchedulerEnv(num_nodes=10)
    rllib_env = ParallelPettingZooEnv(raw_env)
    
    # QMIX joint agent grouping
    qmix_grouping = {
        "kube_cluster_group": ["cost_agent", "ft_agent", "util_agent"]
    }
    return rllib_env.with_agent_groups(groups=qmix_grouping)

register_env("kube_scheduler_env", env_creator)

def main():
    ray.init(ignore_reinit_error=True)
    
    raw_env = KubeSchedulerEnv(num_nodes=10)
    group_agents = ["cost_agent", "ft_agent", "util_agent"]
    
    # Grouped Tuple Spaces for QMIX
    obs_space = Tuple([raw_env.observation_space(agent) for agent in group_agents])
    act_space = Tuple([raw_env.action_space(agent) for agent in group_agents])
    
    storage_dir = os.path.abspath("./training_results")
    os.makedirs(storage_dir, exist_ok=True)

    config = (
        QMixConfig()
        .environment(
            "kube_scheduler_env",
            disable_env_checking=True,
            action_mask_key="action_mask"
        )
        .framework("torch")
        .training(
            mixer="qmix",
            mixing_embed_dim=64,
            train_batch_size=64,
            lr=0.0003,
            target_network_update_freq=500,
            _enable_learner_api=False
        )
        .exploration(
            exploration_config={
                "type": "EpsilonGreedy",
                "initial_epsilon": 1.0,
                "final_epsilon": 0.02,
                "epsilon_timesteps": 50000
            }
        )
        .rl_module(_enable_rl_module_api=False)
        .rollouts(
            num_rollout_workers=2,
            rollout_fragment_length=100
        )
        .multi_agent(
            policies={
                "shared_policy": PolicySpec(
                    observation_space=obs_space,
                    action_space=act_space
                )
            },
            policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: "shared_policy"
        )
    )

    print("🚀 Initiating Springer JCC Multi-Agent QMIX Training Pipeline...")
    tune.run(
        "QMIX",
        config=config.to_dict(),
        stop={"training_iteration": 500},
        checkpoint_freq=10,
        checkpoint_at_end=True,
        storage_path=storage_dir
    )

if __name__ == "__main__":
    main()