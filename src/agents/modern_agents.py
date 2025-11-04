"""
Modern Reinforcement Learning Agents for Healthcare Decision Making

This module provides various RL agents including Q-learning, DQN variants,
and policy gradient methods optimized for healthcare applications.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Any
from abc import ABC, abstractmethod
import random
from collections import deque
import pickle
import os


class BaseAgent(ABC):
    """Base class for all RL agents."""
    
    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    @abstractmethod
    def select_action(self, state: Any, training: bool = True) -> Any:
        """Select an action given a state."""
        pass
    
    @abstractmethod
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Update the agent with new experience."""
        pass
    
    @abstractmethod
    def save(self, filepath: str) -> None:
        """Save the agent to file."""
        pass
    
    @abstractmethod
    def load(self, filepath: str) -> None:
        """Load the agent from file."""
        pass


class ModernQLearningAgent(BaseAgent):
    """
    Enhanced Q-learning agent with experience replay and target network.
    """
    
    def __init__(self, 
                 state_dim: int, 
                 action_dim: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 epsilon: float = 0.1,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01,
                 memory_size: int = 10000,
                 batch_size: int = 32,
                 target_update_freq: int = 100):
        super().__init__(state_dim, action_dim)
        
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Neural network for Q-function approximation
        self.q_network = self._build_network().to(self.device)
        self.target_network = self._build_network().to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay buffer
        self.memory = deque(maxlen=memory_size)
        self.update_count = 0
        
        # Initialize target network
        self._update_target_network()
    
    def _build_network(self) -> nn.Module:
        """Build the Q-network architecture."""
        return nn.Sequential(
            nn.Linear(self.state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.action_dim)
        )
    
    def select_action(self, state: int, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            # Convert scalar state to one-hot vector
            state_vector = torch.zeros(self.state_dim)
            state_vector[state] = 1.0
            state_tensor = state_vector.unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_experience(self, state: int, action: int, reward: float, 
                        next_state: int, done: bool) -> None:
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))
    
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Update the agent using experience replay."""
        # Store the experience
        self.store_experience(
            experience['state'], experience['action'], experience['reward'],
            experience['next_state'], experience['done']
        )
        
        if len(self.memory) < self.batch_size:
            return {"loss": 0.0}
        
        # Sample batch from memory
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors with one-hot encoding
        states_tensor = torch.zeros(len(states), self.state_dim)
        for i, s in enumerate(states):
            states_tensor[i, s] = 1.0
        states_tensor = states_tensor.to(self.device)
        
        next_states_tensor = torch.zeros(len(next_states), self.state_dim)
        for i, s in enumerate(next_states):
            next_states_tensor[i, s] = 1.0
        next_states_tensor = next_states_tensor.to(self.device)
        
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states_tensor).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states_tensor).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self._update_target_network()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return {"loss": loss.item(), "epsilon": self.epsilon}
    
    def _update_target_network(self) -> None:
        """Update target network with current network weights."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, filepath: str) -> None:
        """Save agent state."""
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'update_count': self.update_count,
            'memory': list(self.memory)
        }
        torch.save(checkpoint, filepath)
    
    def load(self, filepath: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.update_count = checkpoint['update_count']
        self.memory = deque(checkpoint['memory'], maxlen=len(self.memory))


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent with Double DQN and Dueling architecture.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 epsilon: float = 0.1,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01,
                 memory_size: int = 100000,
                 batch_size: int = 64,
                 target_update_freq: int = 1000,
                 dueling: bool = True):
        super().__init__(state_dim, action_dim)
        
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.dueling = dueling
        
        # Networks
        self.q_network = self._build_dueling_network() if dueling else self._build_network()
        self.target_network = self._build_dueling_network() if dueling else self._build_network()
        
        self.q_network = self.q_network.to(self.device)
        self.target_network = self.target_network.to(self.device)
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay
        self.memory = deque(maxlen=memory_size)
        self.update_count = 0
        
        self._update_target_network()
    
    def _build_network(self) -> nn.Module:
        """Build standard DQN network."""
        return nn.Sequential(
            nn.Linear(self.state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_dim)
        )
    
    def _build_dueling_network(self) -> nn.Module:
        """Build dueling DQN network."""
        class DuelingDQN(nn.Module):
            def __init__(self, state_dim, action_dim):
                super().__init__()
                self.feature_layer = nn.Sequential(
                    nn.Linear(state_dim, 256),
                    nn.ReLU(),
                    nn.Linear(256, 256),
                    nn.ReLU()
                )
                
                self.value_stream = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1)
                )
                
                self.advantage_stream = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, action_dim)
                )
            
            def forward(self, x):
                features = self.feature_layer(x)
                value = self.value_stream(features)
                advantage = self.advantage_stream(features)
                
                # Combine value and advantage
                q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
                return q_values
        
        return DuelingDQN(self.state_dim, self.action_dim)
    
    def select_action(self, state: int, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            # Convert scalar state to one-hot vector
            state_vector = torch.zeros(self.state_dim)
            state_vector[state] = 1.0
            state_tensor = state_vector.unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_experience(self, state: int, action: int, reward: float,
                        next_state: int, done: bool) -> None:
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))
    
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Update using Double DQN."""
        self.store_experience(
            experience['state'], experience['action'], experience['reward'],
            experience['next_state'], experience['done']
        )
        
        if len(self.memory) < self.batch_size:
            return {"loss": 0.0}
        
        # Sample batch
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors with one-hot encoding
        states_tensor = torch.zeros(len(states), self.state_dim)
        for i, s in enumerate(states):
            states_tensor[i, s] = 1.0
        states_tensor = states_tensor.to(self.device)
        
        next_states_tensor = torch.zeros(len(next_states), self.state_dim)
        for i, s in enumerate(next_states):
            next_states_tensor[i, s] = 1.0
        next_states_tensor = next_states_tensor.to(self.device)
        
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states_tensor).gather(1, actions.unsqueeze(1))
        
        # Double DQN: use main network to select actions, target network to evaluate
        with torch.no_grad():
            next_actions = self.q_network(next_states_tensor).argmax(1)
            next_q_values = self.target_network(next_states_tensor).gather(1, next_actions.unsqueeze(1))
            target_q_values = rewards.unsqueeze(1) + (self.gamma * next_q_values * ~dones.unsqueeze(1))
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self._update_target_network()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return {"loss": loss.item(), "epsilon": self.epsilon}
    
    def _update_target_network(self) -> None:
        """Update target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, filepath: str) -> None:
        """Save agent state."""
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'update_count': self.update_count
        }
        torch.save(checkpoint, filepath)
    
    def load(self, filepath: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.update_count = checkpoint['update_count']


class PolicyGradientAgent(BaseAgent):
    """
    Policy Gradient agent using REINFORCE algorithm.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 hidden_dim: int = 128):
        super().__init__(state_dim, action_dim)
        
        self.learning_rate = learning_rate
        self.gamma = gamma
        
        # Policy network
        self.policy_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)
        
        # Episode storage
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
    
    def select_action(self, state: int, training: bool = True) -> int:
        """Select action using policy network."""
        with torch.no_grad():
            # Convert scalar state to one-hot vector
            state_vector = torch.zeros(self.state_dim)
            state_vector[state] = 1.0
            state_tensor = state_vector.unsqueeze(0).to(self.device)
            action_probs = self.policy_network(state_tensor)
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            return action.item()
    
    def store_episode_step(self, state: int, action: int, reward: float) -> None:
        """Store episode step for later training."""
        self.episode_states.append(state)
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)
    
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Update policy using REINFORCE."""
        # Store the experience
        self.store_episode_step(
            experience['state'], experience['action'], experience['reward']
        )
        
        # Only update at episode end
        if not experience.get('done', False):
            return {"loss": 0.0}
        
        # Calculate discounted rewards
        discounted_rewards = self._calculate_discounted_rewards()
        
        # Convert to tensors with one-hot encoding
        states_tensor = torch.zeros(len(self.episode_states), self.state_dim)
        for i, s in enumerate(self.episode_states):
            states_tensor[i, s] = 1.0
        states_tensor = states_tensor.to(self.device)
        
        actions = torch.LongTensor(self.episode_actions).to(self.device)
        rewards = torch.FloatTensor(discounted_rewards).to(self.device)
        
        # Calculate policy loss
        action_probs = self.policy_network(states_tensor)
        action_dist = torch.distributions.Categorical(action_probs)
        log_probs = action_dist.log_prob(actions)
        
        # REINFORCE loss
        loss = -(log_probs * rewards).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Clear episode data
        self.episode_states.clear()
        self.episode_actions.clear()
        self.episode_rewards.clear()
        
        return {"loss": loss.item()}
    
    def _calculate_discounted_rewards(self) -> List[float]:
        """Calculate discounted rewards for the episode."""
        discounted = []
        running_total = 0
        
        for reward in reversed(self.episode_rewards):
            running_total = reward + self.gamma * running_total
            discounted.insert(0, running_total)
        
        # Normalize rewards
        discounted = np.array(discounted)
        if len(discounted) > 1:
            discounted = (discounted - discounted.mean()) / (discounted.std() + 1e-8)
        
        return discounted.tolist()
    
    def save(self, filepath: str) -> None:
        """Save agent state."""
        checkpoint = {
            'policy_network_state_dict': self.policy_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }
        torch.save(checkpoint, filepath)
    
    def load(self, filepath: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


# Agent factory function
def create_agent(agent_type: str, state_dim: int, action_dim: int, **kwargs) -> BaseAgent:
    """Factory function to create agents."""
    agents = {
        'q_learning': ModernQLearningAgent,
        'dqn': DQNAgent,
        'policy_gradient': PolicyGradientAgent
    }
    
    if agent_type not in agents:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    return agents[agent_type](state_dim, action_dim, **kwargs)


if __name__ == "__main__":
    # Test agents
    print("Testing RL Agents...")
    
    # Test Q-learning agent
    q_agent = ModernQLearningAgent(state_dim=5, action_dim=2)
    print(f"Q-Learning Agent created: {q_agent}")
    
    # Test DQN agent
    dqn_agent = DQNAgent(state_dim=5, action_dim=2)
    print(f"DQN Agent created: {dqn_agent}")
    
    # Test Policy Gradient agent
    pg_agent = PolicyGradientAgent(state_dim=5, action_dim=2)
    print(f"Policy Gradient Agent created: {pg_agent}")
    
    print("All agents created successfully!")
