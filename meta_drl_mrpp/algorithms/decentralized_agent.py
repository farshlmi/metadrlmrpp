import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import copy
from pathlib import Path
from meta_drl_mrpp.algorithms.networks import Actor, Critic
from meta_drl_mrpp.algorithms.buffer import ReplayBuffer

class DecentralizedTD3Agent:

    def __init__(self, state_dim, action_dim, max_action,
                 lr_actor=1e-4, lr_critic=1e-3, 
                 discount=0.99, tau=0.005,
                 policy_noise=0.2, noise_clip=0.5, policy_freq=2,
                 load_model_filename=None): 
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # --- Establish Networks ---
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict()) 
        
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict()) 

        # --- Establish Optimizers ---
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # --- Private Memory ---
        self.replay_buffer = ReplayBuffer(state_dim, action_dim)

        # --- Algorithm Hyperparameters ---
        self.max_action = max_action
        self.discount = discount
        self.tau = tau 
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip 
        self.policy_freq = policy_freq
        
        self.total_it = 0
        self.state_dim = state_dim

        # --- Load Model (Testing) ---
        if load_model_filename is not None:
            self.load(load_model_filename)

    def get_action(self, state, add_noise=True, noise_scale=0.1):
        state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state)
        self.actor.train()
        
        if add_noise:
            noise = torch.randn_like(action) * noise_scale
            action = action + noise
        
        action = action.clamp(-self.max_action, self.max_action)
        return action.cpu().data.numpy().flatten()

    def train(self, batch_size=100):
        self.total_it += 1

        # Sample batch 
        state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)

        # Target Policy Smoothing
        with torch.no_grad(): 
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            # Target Q-values
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.discount * target_Q

        # Current Q-values
        current_Q1, current_Q2 = self.critic(state, action)

        # Critic Loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        # Update Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Delayed Actor Update
        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic(state, self.actor(state))[0].mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Soft Update Targets
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def prepare_state(self, raw_state_data, laser_scan):
        distance = raw_state_data["distance"]
        cos = raw_state_data["cos"]
        sin = raw_state_data["sin"]
        action = raw_state_data["prev_action"]

        if np.random.rand() < 0.05 and distance > 0.1:
            print(f"DEBUG | Dist: {distance:.2f} | Cos (Forward): {cos:.2f} | Sin (Turn): {sin:.2f}")

        latest_scan = np.array(laser_scan)
        # Handle empty scan
        if len(latest_scan) == 0:
             latest_scan = np.array([7.0] * 180) 

        inf_mask = np.isinf(latest_scan)
        latest_scan[inf_mask] = 7.0 
        latest_scan /= 7.0 

        if self.state_dim > 5:
            max_bins = self.state_dim - 5
            bin_size = int(np.ceil(len(latest_scan) / max_bins))
            min_values = []
            for i in range(0, len(latest_scan), bin_size):
                bin = latest_scan[i : i + min(bin_size, len(latest_scan) - i)]
                if len(bin) > 0:
                    min_values.append(min(bin))
                else:
                    min_values.append(1.0) 
            binned_scan = np.array(min_values)
            
            if len(binned_scan) > max_bins:
                binned_scan = binned_scan[:max_bins]
            elif len(binned_scan) < max_bins:
                 padding = np.ones(max_bins - len(binned_scan))
                 binned_scan = np.concatenate([binned_scan, padding])
        else:
            binned_scan = np.array([])

        norm_distance = distance/10.0
        
        lin_vel = (action[0] + 1) / 8
        ang_vel = action[1]

        state = np.concatenate([binned_scan, [norm_distance, cos, sin, lin_vel, ang_vel]])
        return state

    # --- SAVE AND LOAD ---
    def save(self, filename):
        checkpoint_dir = Path(f"checkpoints/{filename}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.critic.state_dict(), checkpoint_dir / "critic.pth")
        torch.save(self.critic_optimizer.state_dict(), checkpoint_dir / "critic_optimizer.pth")
        torch.save(self.actor.state_dict(), checkpoint_dir / "actor.pth")
        torch.save(self.actor_optimizer.state_dict(), checkpoint_dir / "actor_optimizer.pth")
        print(f"--- Model saved to {checkpoint_dir} ---")

    def load(self, filename):
        checkpoint_dir = Path(f"checkpoints/{filename}")
        if not checkpoint_dir.exists():
            print(f"Error: Checkpoint directory not found: {checkpoint_dir}")
            return

        self.critic.load_state_dict(torch.load(checkpoint_dir / "critic.pth", map_location=self.device, weights_only=True))
        self.critic_optimizer.load_state_dict(torch.load(checkpoint_dir / "critic_optimizer.pth", map_location=self.device, weights_only=True))
        self.critic_target = copy.deepcopy(self.critic)

        self.actor.load_state_dict(torch.load(checkpoint_dir / "actor.pth", map_location=self.device, weights_only=True))
        self.actor_optimizer.load_state_dict(torch.load(checkpoint_dir / "actor_optimizer.pth", map_location=self.device, weights_only=True))
        self.actor_target = copy.deepcopy(self.actor)
        print(f"--- Model loaded from {checkpoint_dir} ---")
