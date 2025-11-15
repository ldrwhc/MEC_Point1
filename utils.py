import numpy as np
import time
import torch
from tqdm import tqdm

def calculate_distance(pos1, pos2):
    """Calculate Euclidean distance between two 3D positions"""
    return np.linalg.norm(pos1 - pos2)

def normalize_data(data):
    """Normalize data to [0, 1] range"""
    data_np = np.asarray(data)
    data_min = np.min(data_np)
    data_max = np.max(data_np)
    
    if data_max == data_min:
        return np.ones_like(data_np) * 0.5
    
    return (data_np - data_min) / (data_max - data_min)

def generate_tqdm_bar(iterable, desc=''):
    """Generate a tqdm progress bar with elapsed time display"""
    return tqdm(iterable, desc=desc)

def soft_update(target, source, tau):
    """
    Perform soft update of target network parameters
    θ_target = τ*θ_source + (1-τ)*θ_target
    """
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau
        )

class ReplayBuffer:
    """Experience replay buffer for RL"""
    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0
        
        self.state = np.zeros((self.capacity, state_dim))
        self.action = np.zeros((self.capacity, action_dim))
        self.next_state = np.zeros((self.capacity, state_dim))
        self.reward = np.zeros((self.capacity, 1))
        self.not_done = np.zeros((self.capacity, 1))
        
    def add(self, state, action, next_state, reward, done):
        """Add a new experience to the buffer"""
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size):
        """Sample a batch of experiences"""
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.state[ind],
            self.action[ind],
            self.next_state[ind],
            self.reward[ind],
            self.not_done[ind]
        )