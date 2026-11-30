import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.distributions import Categorical

# --- Environment & Hyperparameters ---
MAX_NODES = 8
STATE_FEATURES = 4  # CPU, Mem, Is_Spot, Collision_Count
STATE_DIM = MAX_NODES * STATE_FEATURES
ACTION_DIM = MAX_NODES

LEARNING_RATE = 3e-4
GAMMA = 0.99
EPS_CLIP = 0.2
EPOCHS = 1000  # Number of passes over the Alibaba trace

# --- PPO Actor-Critic Network ---
class ActorCriticPPO(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCriticPPO, self).__init__()
        
        # Shared feature extractor
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        
        # Actor head (Policy)
        self.actor = nn.Linear(128, action_dim)
        # Critic head (Value)
        self.critic = nn.Linear(128, 1)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

    def act(self, state):
        x = self.forward(state)
        action_probs = F.softmax(self.actor(x), dim=-1)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        return action.detach(), action_logprob.detach()
    
    def evaluate(self, state, action):
        x = self.forward(state)
        action_probs = F.softmax(self.actor(x), dim=-1)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(x)
        return action_logprobs, state_values, dist_entropy

# --- Simulated Kubernetes Environment ---
class SimK8sEnv:
    def __init__(self, trace_file):
        # Load the Alibaba trace
        self.tasks = pd.read_csv(trace_file).to_dict('records')
        self.reset()
        
    def reset(self):
        self.current_step = 0
        self.nodes = []
        # Initialise 8 nodes (Half Spot, Half On-Demand)
        for i in range(MAX_NODES):
            is_spot = 1.0 if i < 4 else 0.0
            self.nodes.append({
                "cpu": 8.0, "mem": 32.0, "is_spot": is_spot, "services": []
            })
        return self._get_state()
    
    def _get_state(self):
        if self.current_step >= len(self.tasks):
            return np.zeros(STATE_DIM, dtype=np.float32)
            
        task = self.tasks[self.current_step]
        pod_cpu, pod_mem = task['cpu_cores'], task['mem_gib']
        service_id = str(task.get('job_id', task.get('service_id', 'unknown')))
        
        state_vector = np.zeros(STATE_DIM, dtype=np.float32)
        for i, n in enumerate(self.nodes):
            idx = i * STATE_FEATURES
            state_vector[idx] = n['cpu'] - pod_cpu
            state_vector[idx+1] = n['mem'] - pod_mem
            state_vector[idx+2] = n['is_spot']
            state_vector[idx+3] = 1.0 if service_id in n['services'] else 0.0
            
        return state_vector

    def step(self, action):
        task = self.tasks[self.current_step]
        pod_cpu, pod_mem = task['cpu_cores'], task['mem_gib']
        service_id = str(task.get('job_id', task.get('service_id', 'unknown')))
        node = self.nodes[action]
        
        # Calculate Reward (Multi-Objective Dilution)
        reward = 0.0
        done = False
        
        # 1. Capacity Constraint Penalty
        if node['cpu'] < pod_cpu or node['mem'] < pod_mem:
            reward -= 10.0
        else:
            # 2. Cost Reward
            reward += 2.0 if node['is_spot'] == 1.0 else 0.5
            
            # 3. Fault Tolerance Penalty (Topological Collision)
            if service_id in node['services']:
                reward -= 5.0
            
            # Apply state transition
            node['cpu'] -= pod_cpu
            node['mem'] -= pod_mem
            node['services'].append(service_id)
            
        self.current_step += 1
        if self.current_step >= len(self.tasks):
            done = True
            
        return self._get_state(), reward, done

# --- PPO Training Loop ---
if __name__ == "__main__":
    print("==========================================================")
    print("   TRAINING SINGLE-AGENT PPO SCHEDULER (OFFLINE)          ")
    print("==========================================================")
    
    env = SimK8sEnv("alibaba_extreme_trace.csv")
    policy = ActorCriticPPO(STATE_DIM, ACTION_DIM)
    optimizer = optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(EPOCHS):
        state = env.reset()
        log_probs = []
        values = []
        rewards = []
        states = []
        actions = []
        
        done = False
        epoch_reward = 0
        
        # Collect Trajectory
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action, log_prob = policy.act(state_tensor)
            
            next_state, reward, done = env.step(action.item())
            
            states.append(state_tensor)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            
            state = next_state
            epoch_reward += reward
            
        # PPO Update
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        old_states = torch.cat(states)
        old_actions = torch.cat(actions)
        old_logprobs = torch.cat(log_probs)
        
        # Calculate Discounted Returns
        returns = []
        discounted_reward = 0
        for r in reversed(rewards_tensor):
            discounted_reward = r + (GAMMA * discounted_reward)
            returns.insert(0, discounted_reward)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-7)
        
        # Evaluate actions to get advantages
        new_logprobs, state_values, dist_entropy = policy.evaluate(old_states, old_actions)
        advantages = returns - state_values.detach().squeeze()
        
        # Policy Loss
        ratios = torch.exp(new_logprobs - old_logprobs.detach())
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        # Value Loss
        critic_loss = F.mse_loss(state_values.squeeze(), returns)
        
        # Total Loss
        loss = actor_loss + 0.5 * critic_loss - 0.01 * dist_entropy.mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Total Reward: {epoch_reward:.2f}")

    # Save the trained parameters
    torch.save(policy.state_dict(), "ppo_baseline.pt")
    print("\n✅ Training Complete. Model weights saved to 'ppo_baseline.pt'.")
    print("==========================================================")