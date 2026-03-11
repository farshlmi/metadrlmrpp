import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    """
    The Actor network (the "policy").
    It takes a state as input and outputs an action.
    """
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__() # Call the parent class constructor

        # Define the network layers
        self.layer_1 = nn.Linear(state_dim, 400) # 400 is a common hidden size
        self.layer_2 = nn.Linear(400, 300)       # 300 is the next hidden size
        self.layer_3 = nn.Linear(300, action_dim)

        self.max_action = max_action

    def forward(self, state):
        """
        This defines the forward pass of the network.
        state -> layer_1 -> ReLU -> layer_2 -> ReLU -> layer_3 -> Tanh
        """
        # Pass state through layers 1 and 2 with ReLU activation
        x = F.relu(self.layer_1(state))
        x = F.relu(self.layer_2(x))

        # Pass through final layer and use Tanh activation
        # Tanh scales the output to be between -1 and 1
        x = torch.tanh(self.layer_3(x))

        # Scale the output from [-1, 1] to [-max_action, max_action]
        x = x * self.max_action

        return x


class Critic(nn.Module):
    """
    The Critic network (the "Q-value" estimator).
    It takes a state AND an action as input and outputs a single Q-value.

    TD3 uses "Twin" Critics, so this class defines *two* identical networks
    (Q1 and Q2) to prevent overestimation.
    """
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        # --- Q1 Network ---
        self.layer_1 = nn.Linear(state_dim + action_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, 1) # Outputs a single Q-value

        # --- Q2 Network ---
        self.layer_4 = nn.Linear(state_dim + action_dim, 400)
        self.layer_5 = nn.Linear(400, 300)
        self.layer_6 = nn.Linear(300, 1) # Outputs a single Q-value

    def forward(self, state, action):
        """
        Forward pass for both Q1 and Q2 networks.
        """
        # Concatenate the state and action to form the input
        state_action = torch.cat([state, action], dim=1)

        # --- Q1 Forward Pass ---
        q1 = F.relu(self.layer_1(state_action))
        q1 = F.relu(self.layer_2(q1))
        q1 = self.layer_3(q1) # No activation on the final Q-value

        # --- Q2 Forward Pass ---
        q2 = F.relu(self.layer_4(state_action))
        q2 = F.relu(self.layer_5(q2))
        q2 = self.layer_6(q2) # No activation on the final Q-value

        return q1, q2