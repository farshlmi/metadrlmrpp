import irsim
import numpy as np
import random

class MyMultiEnv:

    def __init__(self, world_file_path, disable_plotting=False):
        print("Initializing Multi-Robot environment...")
        self.env = irsim.make(
            world_file_path, 
            disable_all_plot=disable_plotting, 
            display=not disable_plotting
        )

        # In sim env, fetch robot_list
        if hasattr(self.env, 'robot_list'):
            self.robots = self.env.robot_list
        else:
            # Fallback if only 1 robot exists 
            self.robots = [self.env.robot]

        self.num_robots = len(self.robots)
        
        # Initialize previous_distance as a list of zeros (one per robot)
        self.previous_distances = [0.0] * self.num_robots
        
        print(f"Environment initialized with {self.num_robots} robots.")

    def step(self, actions):
        # 1. Action Filtering
        action_array = []
        for i, robot in enumerate(self.robots):
            robot_pos = robot.state[0:2].flatten()
            goal_pos = robot.goal[0:2].flatten()
            dist_to_goal = np.linalg.norm(robot_pos - goal_pos)

            if robot.arrive or dist_to_goal < 0.5:
                action_array.append(np.array([[0.0], [0.0]]))
            else:
                # --- SCALE ACTIONS HERE ---
                # action[0] is linear: scale (-1 to 1) -> (0 to 0.5 m/s) -> (0 to 0.25 m/s)
                v = (actions[i][0] + 1) / 8 
                
                # action[1] is angular: keep (-1 to 1 rad/s)
                w = actions[i][1] 
                
                action_array.append(np.array([[v], [w]]))
            
        # 2. Execute step in sim
        self.env.step(action_array)
        self.env.render()

        # 3. Gather Data 
        state_list = []
        reward_list = []
        
        scans = self.env.get_lidar_scan()
        
        for i, robot in enumerate(self.robots):
            # --- INITIALIZE LATEST_SCAN ---
            latest_scan = [] 

            # --- Sensor Data Extraction ---
            scan = None
            if isinstance(scans, list) and i < len(scans):
                scan = scans[i]
            elif isinstance(scans, dict):
                possible_keys = [i, f"r{i}", f"robot_{i}", f"robot{i}"]
                for key in possible_keys:
                    if key in scans:
                        scan = scans[key]
                        break
            
            if isinstance(scan, dict) and "ranges" in scan:
                latest_scan = scan["ranges"]

            # --- State Data ---
            robot_state = robot.state
            robot_goal = robot.goal
            goal_pos = robot_goal[0:2].flatten()
            robot_pos = robot_state[0:2].flatten()
            goal_vector = goal_pos - robot_pos
            distance = np.linalg.norm(goal_vector)

            theta = robot_state[2].item()
            pose_vector = [np.cos(theta), np.sin(theta)]
            cos, sin = self.cossin(pose_vector, goal_vector)

            # --- Status Flags & Arrival Check ---
            collision = robot.collision
            
            # Manual arrival check (Threshold: 0.5m)
            if distance < 0.5:
                arrive = True
                robot.color = 'lightgreen' # Visual indicator
            else:
                arrive = robot.arrive
                if not hasattr(robot, 'original_color'):
                    robot.original_color = robot.color
                robot.color = robot.original_color

            # --- Check scanner input ---
            if i == 0 and len(latest_scan) > 0:
                min_reading = min(latest_scan)
                if min_reading < 1.0:
                    # Print when close to walls
                    pass
            # --------------------------
            
            # --- Calculate Reward ---
            reward = self.get_reward(i, arrive, collision, actions[i], latest_scan, distance)

            # --- Pack Data ---
            raw_state_data = {
                "scan": latest_scan, "distance": distance, "cos": cos, "sin": sin, "prev_action": actions[i]
            }
            state_list.append(raw_state_data)
            reward_list.append(reward)

        # 4. Async Termination Logic
        any_collision = any([r.collision for r in self.robots])
        
        # Check CONDITIONS to end the episode safely
        all_arrived = all([(np.linalg.norm(r.state[0:2].flatten() - r.goal[0:2].flatten()) < 0.5) for r in self.robots])
        all_done = any_collision or all_arrived

        return state_list, reward_list, all_done

    def reset(self):
        """
        Resets all robots to fixed positions.
        """
        start_poses = [
            [[1.0], [4.0], [0.0]], 
            [[1.0], [6.0], [0.0]]
        ]
        goals = [
            [[3.0], [6.2], [0.0]],
            [[3.0], [3.8], [0.0]]
        ]

        # Reset robot
        for i, robot in enumerate(self.robots):
            if i < len(start_poses):
                robot.set_state(state=np.array(start_poses[i]), init=True)
                robot.set_goal(goal=np.array(goals[i]), init=True)

        self.env.reset()

        # Get Initial Observations (dummy step)
        initial_actions = [[0.0, 0.0] for _ in range(self.num_robots)]
        state_list, _, _ = self.step(initial_actions)

        # Reset Previous Distances
        for i, state_data in enumerate(state_list):
            self.previous_distances[i] = state_data['distance']

        return state_list

    def get_reward(self, robot_index, goal, collision, action, laser_scan, current_distance):
        # 1. Terminal States
        if goal:
            return 500.0
        if collision:
            return -500.0

        # 2. Progress Reward
        prev_dist = self.previous_distances[robot_index]
        diff = prev_dist - current_distance
        
        if diff > 0:
            reward_for_progress = diff * 60  
        else:
            reward_for_progress = diff * 5 

        # 3. Proximity Penalty 
        min_scan = min(laser_scan) if len(laser_scan) > 0 else 7.0
        
        fear_threshold = 1.5
        
        if min_scan < fear_threshold: 
            proximity_penalty = (fear_threshold - min_scan) * 40 
        else:
            proximity_penalty = 0.0

        # 4. Time Penalty
        time_penalty = -0.1 

        self.previous_distances[robot_index] = current_distance
        final_reward = reward_for_progress - proximity_penalty + time_penalty
        return final_reward

    def cossin(self, vec1, vec2):
        # 1. Extract raw angles (Radians)
        current_theta = np.arctan2(vec1[1], vec1[0]) 
        goal_theta = np.arctan2(vec2[1], vec2[0])
    
        # 2. Exact error 
        diff = goal_theta - current_theta
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
    
        return np.cos(diff), np.sin(diff)