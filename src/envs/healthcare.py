"""
Healthcare Decision Making Environment

A gymnasium-compatible environment for simulating healthcare treatment decisions.
The agent learns to make optimal treatment decisions based on patient health states.
"""

import gymnasium as gym
import numpy as np
from typing import Tuple, Dict, Any, Optional
from gymnasium import spaces
import random


class HealthcareEnvironment(gym.Env):
    """
    Healthcare treatment decision environment.
    
    States: Patient health levels (0=critical, 1=poor, 2=fair, 3=good, 4=healthy)
    Actions: Treatment decisions (0=no treatment, 1=treat)
    Rewards: Health improvement minus treatment costs
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, 
                 max_episode_steps: int = 50,
                 treatment_success_prob: float = 0.8,
                 deterioration_prob: float = 0.5,
                 treatment_cost: float = 2.0,
                 render_mode: Optional[str] = None):
        """
        Initialize the healthcare environment.
        
        Args:
            max_episode_steps: Maximum steps per episode
            treatment_success_prob: Probability of successful treatment
            deterioration_prob: Probability of health deterioration without treatment
            treatment_cost: Cost penalty for treatment
            render_mode: Rendering mode
        """
        super().__init__()
        
        self.max_episode_steps = max_episode_steps
        self.treatment_success_prob = treatment_success_prob
        self.deterioration_prob = deterioration_prob
        self.treatment_cost = treatment_cost
        self.render_mode = render_mode
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(2)  # 0: no treatment, 1: treat
        self.observation_space = spaces.Discrete(5)  # Health states 0-4
        
        # Episode tracking
        self.current_step = 0
        self.state = None
        
        # Health state descriptions
        self.state_descriptions = {
            0: "Critical",
            1: "Poor", 
            2: "Fair",
            3: "Good",
            4: "Healthy"
        }
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Start with a sick patient (states 0-2)
        self.state = random.randint(0, 2)
        self.current_step = 0
        
        info = {
            "health_state": self.state_descriptions[self.state],
            "episode_step": self.current_step
        }
        
        return self.state, info
    
    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() first.")
        
        # Validate action
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Must be 0 or 1.")
        
        # Apply treatment dynamics
        if action == 1:  # Treatment
            if self.state < 4:  # Can only improve if not already healthy
                # Treatment success with given probability
                if np.random.random() < self.treatment_success_prob:
                    self.state = min(4, self.state + 1)
        else:  # No treatment
            if self.state > 0:  # Can only deteriorate if not already critical
                # Health deterioration with given probability
                if np.random.random() < self.deterioration_prob:
                    self.state = max(0, self.state - 1)
        
        # Calculate reward
        reward = self._calculate_reward(action)
        
        # Check termination conditions
        terminated = self.state == 4 or self.state == 0  # Healthy or critical
        truncated = self.current_step >= self.max_episode_steps - 1
        
        self.current_step += 1
        
        info = {
            "health_state": self.state_descriptions[self.state],
            "episode_step": self.current_step,
            "action_taken": "Treatment" if action == 1 else "No Treatment",
            "reward_components": {
                "health_value": self.state,
                "treatment_cost": -self.treatment_cost if action == 1 else 0
            }
        }
        
        return self.state, reward, terminated, truncated, info
    
    def _calculate_reward(self, action: int) -> float:
        """Calculate reward based on health state and action."""
        # Base reward from health state
        health_reward = self.state
        
        # Treatment cost penalty
        treatment_cost = self.treatment_cost if action == 1 else 0
        
        # Bonus for reaching healthy state
        health_bonus = 10 if self.state == 4 else 0
        
        # Penalty for critical state
        critical_penalty = -5 if self.state == 0 else 0
        
        total_reward = health_reward - treatment_cost + health_bonus + critical_penalty
        return total_reward
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            print(f"Step {self.current_step}: Health State = {self.state_descriptions[self.state]} (Level {self.state})")
        elif self.render_mode == "rgb_array":
            # For future RGB array rendering
            pass
    
    def close(self):
        """Close the environment."""
        pass
    
    def get_state_info(self) -> Dict[str, Any]:
        """Get detailed information about current state."""
        return {
            "state": self.state,
            "state_description": self.state_descriptions[self.state],
            "step": self.current_step,
            "max_steps": self.max_episode_steps
        }


# Additional environment variants
class ContinuousHealthcareEnvironment(gym.Env):
    """
    Continuous action space version of healthcare environment.
    Actions represent treatment intensity (0.0 to 1.0).
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 4}
    
    def __init__(self, max_episode_steps: int = 50, render_mode: Optional[str] = None):
        super().__init__()
        
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        
        # Continuous action space (treatment intensity)
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        # Continuous observation space (health state + additional features)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0]), 
            high=np.array([4.0, 1.0, 1.0]), 
            dtype=np.float32
        )
        
        self.current_step = 0
        self.state = None
        self.health_history = []
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment with continuous state representation."""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize continuous state
        self.state = np.array([
            np.random.uniform(0, 2),  # Health level
            np.random.uniform(0, 1),  # Treatment resistance
            np.random.uniform(0, 1)   # Recovery potential
        ], dtype=np.float32)
        
        self.current_step = 0
        self.health_history = [self.state[0]]
        
        info = {"episode_step": self.current_step}
        return self.state, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute step with continuous actions."""
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() first.")
        
        treatment_intensity = float(action[0])
        
        # Update health based on treatment intensity
        health_change = treatment_intensity * 0.5 - (1 - treatment_intensity) * 0.2
        self.state[0] = np.clip(self.state[0] + health_change, 0, 4)
        
        # Update other state components
        self.state[1] += np.random.normal(0, 0.05)  # Treatment resistance
        self.state[1] = np.clip(self.state[1], 0, 1)
        
        self.state[2] += np.random.normal(0, 0.03)  # Recovery potential
        self.state[2] = np.clip(self.state[2], 0, 1)
        
        # Calculate reward
        reward = self.state[0] - treatment_intensity * 2.0
        
        # Termination conditions
        terminated = self.state[0] >= 3.5 or self.state[0] <= 0.5
        truncated = self.current_step >= self.max_episode_steps - 1
        
        self.current_step += 1
        self.health_history.append(self.state[0])
        
        info = {
            "episode_step": self.current_step,
            "treatment_intensity": treatment_intensity,
            "health_level": self.state[0]
        }
        
        return self.state, reward, terminated, truncated, info
    
    def render(self):
        """Render continuous environment."""
        if self.render_mode == "human":
            print(f"Step {self.current_step}: Health = {self.state[0]:.2f}, "
                  f"Treatment Resistance = {self.state[1]:.2f}, "
                  f"Recovery Potential = {self.state[2]:.2f}")
    
    def close(self):
        """Close environment."""
        pass


# Environment registration for gymnasium
def register_healthcare_envs():
    """Register healthcare environments with gymnasium."""
    gym.register(
        id="Healthcare-v1",
        entry_point="src.envs.healthcare:HealthcareEnvironment",
        max_episode_steps=50,
    )
    
    gym.register(
        id="ContinuousHealthcare-v1", 
        entry_point="src.envs.healthcare:ContinuousHealthcareEnvironment",
        max_episode_steps=50,
    )


if __name__ == "__main__":
    # Test the environment
    env = HealthcareEnvironment(render_mode="human")
    
    print("Testing Healthcare Environment:")
    state, info = env.reset(seed=42)
    print(f"Initial state: {state}, Info: {info}")
    
    for step in range(10):
        action = env.action_space.sample()
        state, reward, terminated, truncated, info = env.step(action)
        env.render()
        print(f"Reward: {reward:.2f}, Terminated: {terminated}, Truncated: {truncated}")
        
        if terminated or truncated:
            break
    
    env.close()
