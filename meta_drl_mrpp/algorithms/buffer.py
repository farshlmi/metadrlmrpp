import numpy as np
import torch

class ReplayBuffer:
    """
    A simple fixed-size buffer for storing and sampling experiences.
    """

    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        """
        Initializes the buffer.

        Args:
            state_dim (int): Dimension of the state vector.
            action_dim (int): Dimension of the action vector.
            max_size (int): Maximum number of experiences to store.
        """
        self.max_size = max_size
        self.ptr = 0  # Pointer to the current storage index
        self.size = 0 # Current number of experiences in buffer

        # Initialize numpy arrays to store data
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.reward = np.zeros((max_size, 1))
        self.next_state = np.zeros((max_size, state_dim))
        self.done = np.zeros((max_size, 1))

        # Check for CUDA (GPU) availability
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def add(self, state, action, reward, next_state, done):
        """
        Adds a new experience to the buffer.
        """
        # Store the experience at the current pointer index
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.done[self.ptr] = float(done) # Store done as 0.0 or 1.0

        # Increment the pointer, wrapping around if we reach max_size
        self.ptr = (self.ptr + 1) % self.max_size

        # Increment the size, capping at max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        """
        Samples a random batch of experiences from the buffer.

        Args:
            batch_size (int): The number of experiences to sample.

        Returns:
            tuple: A tuple of PyTorch tensors (state, action, reward, next_state, done).
        """
        # Generate random indices for the batch
        indices = np.random.randint(0, self.size, size=batch_size)

        # Retrieve the data at those indices and convert to PyTorch tensors
        # .to(self.device) moves the data to the GPU if available
        return (
            torch.FloatTensor(self.state[indices]).to(self.device),
            torch.FloatTensor(self.action[indices]).to(self.device),
            torch.FloatTensor(self.reward[indices]).to(self.device),
            torch.FloatTensor(self.next_state[indices]).to(self.device),
            torch.FloatTensor(self.done[indices]).to(self.device),
        )