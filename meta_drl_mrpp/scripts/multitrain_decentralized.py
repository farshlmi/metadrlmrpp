import os
import argparse
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import time

from meta_drl_mrpp.envs.multirobotenv import MyMultiEnv
from meta_drl_mrpp.algorithms.decentralized_agent import DecentralizedTD3Agent

# --- HYPERPARAMETERS ---
MAX_EPISODES = 5000
MAX_STEPS_PER_EPISODE = 150
BATCH_SIZE = 256
EXPLORATION_STEPS = 10000

# Define SD (Lidar bins & Kinematic variables)
STATE_DIM = 24

def get_world_path(env_name):
    """Constructs the absolute path to the requested YAML world file."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    world_path = os.path.join(script_dir, "..", "worlds", f"{env_name}.yaml")
    
    if not os.path.exists(world_path):
        raise FileNotFoundError(f"Could not find environment file: {world_path}")
    
    return world_path

def main():
    parser = argparse.ArgumentParser(description="Train Decentralized Agents")
    parser.add_argument(
        '--env', 
        type=str, 
        default='test_world', 
        choices=['open_env', 'ladder_env', 'loop_env', 'inline_env', 'test_world'],
        help='Name of the YAML world file to load'
    )
    args = parser.parse_args()

    world_file = get_world_path(args.env)

    print(f"Initializing Decentralized Multi-Robot environment on: {args.env}.yaml...")
    env = MyMultiEnv(world_file, disable_plotting=False)
    
    num_robots = env.env.robot_number
    print(f"Robots detected: {num_robots}")

    action_dim = 2 # [v, w]
    max_action = 1.0

    # --- INITIALIZE ---
    agents = []
    for i in range(num_robots):
        print(f"Initializing Brain for Robot {i}...")
        agent = DecentralizedTD3Agent(STATE_DIM, action_dim, max_action)
        agents.append(agent)

    # Tensorboard logger
    timestamp = int(time.time())
    writer = SummaryWriter(log_dir=f"runs/TD3_Decentralized_{timestamp}")

    total_steps = 0

    print(f"--- Starting Decentralized Training: TD3_Decentralized_{timestamp} ---")

    for episode in range(MAX_EPISODES):
        # --- RESET & PREPARE INITIAL STATES ---
        raw_states = env.reset()
        states = []
        for i in range(num_robots):
            # Extract laser scan  
            scan = raw_states[i].get('scan', raw_states[i].get('laser_scan', []))
            # 1D math array
            flat_state = agents[i].prepare_state(raw_states[i], scan)
            states.append(flat_state)
            
        episode_rewards = [0.0 for _ in range(num_robots)]
        episode_steps = 0
        
        # Track if each robot is done individually
        dones = [False for _ in range(num_robots)]

        while not all(dones) and episode_steps < MAX_STEPS_PER_EPISODE:
            actions = []
            
            # --- 2. INDEPENDENT ACTION SELECTION ---
            for i in range(num_robots):
                if dones[i]:
                    # If robot is done (crashed or reached goal), stop.
                    actions.append(np.array([0.0, 0.0])) 
                    continue

                if total_steps < EXPLORATION_STEPS:
                    # Random exploration
                    action = np.random.uniform(-max_action, max_action, size=action_dim)
                else:
                    # Brain takes control using the correct method name and built-in noise
                    action = agents[i].get_action(states[i], add_noise=True, noise_scale=max_action * 0.1)
                
                actions.append(action)

            # --- 3. ENVIRONMENT CYCLE ---
            raw_next_states, rewards, step_dones = env.step(actions)

            # --- Handle Single Boolean Done Flag ---
            if isinstance(step_dones, bool):
                step_dones = [step_dones for _ in range(num_robots)]

            # --- PROCESS NEXT STATES ---
            next_states = []
            for i in range(num_robots):
                if not dones[i]: 
                    scan = raw_next_states[i].get('scan', raw_next_states[i].get('laser_scan', []))
                    flat_next_state = agents[i].prepare_state(raw_next_states[i], scan)
                    next_states.append(flat_next_state)
                else:
                    # If the robot is done, its state doesn't matter
                    next_states.append(states[i])

            # --- 4. INDEPENDENT MEMORY & TRAINING ---
            for i in range(num_robots):
                if not dones[i]: # Only train if ROBOT IS ACTIVE
                    # Store transition 
                    agents[i].replay_buffer.add(states[i], actions[i], rewards[i], next_states[i], step_dones[i])
                    
                    episode_rewards[i] += rewards[i]
                    
                    # Training
                    if total_steps > BATCH_SIZE:
                        agents[i].train(BATCH_SIZE)

            states = next_states
            dones = [d or sd for d, sd in zip(dones, step_dones)] # Doneness
            
            episode_steps += 1
            total_steps += 1

        # --- LOG ---
        avg_reward = np.mean(episode_rewards)
        print(f"Episode: {episode + 1}, Total Steps: {total_steps}, Ep Steps: {episode_steps}, Avg Reward: {avg_reward:.2f}")
        
        for i in range(num_robots):
            writer.add_scalar(f"Reward/Robot_{i}", episode_rewards[i], episode)
        writer.add_scalar("Reward/Average", avg_reward, episode)
        writer.add_scalar("Steps_per_Episode", episode_steps, episode)

        # --- SAVE ---
        if (episode + 1) % 50 == 0:
            for i in range(num_robots):
                # Pass folder name (Avoid nested checkpoints/checkpoints)
                agents[i].save(f"TD3_Decentralized_R{i}")
            print("--- Models saved ---")

if __name__ == "__main__":
    # Create checkpoints dir if it doesn't exist
    if not os.path.exists("checkpoints"):
        os.makedirs("checkpoints")
    main()
