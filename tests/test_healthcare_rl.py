"""
Unit Tests for Healthcare RL Project

This module contains comprehensive unit tests for all core components
including environments, agents, and training utilities.
"""

import pytest
import numpy as np
import torch
import gymnasium as gym
from unittest.mock import Mock, patch
import tempfile
import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.envs.healthcare import HealthcareEnvironment, ContinuousHealthcareEnvironment
from src.agents.modern_agents import (
    ModernQLearningAgent, DQNAgent, PolicyGradientAgent, create_agent
)
from src.training.trainer import HealthcareTrainer, create_default_config


class TestHealthcareEnvironment:
    """Test cases for HealthcareEnvironment."""
    
    def setup_method(self):
        """Setup test environment."""
        self.env = HealthcareEnvironment(render_mode="human")
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        assert self.env.action_space.n == 2
        assert self.env.observation_space.n == 5
        assert self.env.max_episode_steps == 50
    
    def test_reset(self):
        """Test environment reset."""
        state, info = self.env.reset(seed=42)
        assert 0 <= state <= 4
        assert isinstance(info, dict)
        assert 'health_state' in info
        assert 'episode_step' in info
    
    def test_step(self):
        """Test environment step."""
        state, _ = self.env.reset(seed=42)
        
        # Test valid action
        next_state, reward, terminated, truncated, info = self.env.step(0)
        assert 0 <= next_state <= 4
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    
    def test_invalid_action(self):
        """Test invalid action handling."""
        self.env.reset()
        with pytest.raises(ValueError):
            self.env.step(2)  # Invalid action
    
    def test_episode_termination(self):
        """Test episode termination conditions."""
        # Test critical state termination
        self.env.state = 0
        _, _, terminated, _, _ = self.env.step(0)
        assert terminated
        
        # Test healthy state termination
        self.env.state = 4
        _, _, terminated, _, _ = self.env.step(0)
        assert terminated
    
    def test_reward_calculation(self):
        """Test reward calculation."""
        self.env.state = 2
        
        # Test no treatment reward
        _, reward_no_treatment, _, _, _ = self.env.step(0)
        
        # Test treatment reward
        self.env.state = 2
        _, reward_treatment, _, _, _ = self.env.step(1)
        
        # Treatment should have higher cost
        assert reward_treatment < reward_no_treatment


class TestContinuousHealthcareEnvironment:
    """Test cases for ContinuousHealthcareEnvironment."""
    
    def setup_method(self):
        """Setup test environment."""
        self.env = ContinuousHealthcareEnvironment(render_mode="human")
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        assert self.env.action_space.shape == (1,)
        assert self.env.observation_space.shape == (3,)
        assert self.env.max_episode_steps == 50
    
    def test_reset(self):
        """Test environment reset."""
        state, info = self.env.reset(seed=42)
        assert state.shape == (3,)
        assert 0 <= state[0] <= 4  # Health level
        assert 0 <= state[1] <= 1  # Treatment resistance
        assert 0 <= state[2] <= 1  # Recovery potential
    
    def test_step(self):
        """Test environment step."""
        state, _ = self.env.reset(seed=42)
        action = np.array([0.5])  # 50% treatment intensity
        
        next_state, reward, terminated, truncated, info = self.env.step(action)
        assert next_state.shape == (3,)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)


class TestModernQLearningAgent:
    """Test cases for ModernQLearningAgent."""
    
    def setup_method(self):
        """Setup test agent."""
        self.agent = ModernQLearningAgent(state_dim=5, action_dim=2)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        assert self.agent.state_dim == 5
        assert self.agent.action_dim == 2
        assert self.agent.epsilon > 0
        assert len(self.agent.memory) == 0
    
    def test_action_selection(self):
        """Test action selection."""
        state = 2
        action = self.agent.select_action(state, training=True)
        assert 0 <= action <= 1
        
        # Test deterministic action selection
        action_det = self.agent.select_action(state, training=False)
        assert 0 <= action_det <= 1
    
    def test_experience_storage(self):
        """Test experience storage."""
        initial_memory_size = len(self.agent.memory)
        
        self.agent.store_experience(0, 1, 1.0, 1, False)
        assert len(self.agent.memory) == initial_memory_size + 1
    
    def test_update(self):
        """Test agent update."""
        # Add some experiences to memory
        for _ in range(50):
            self.agent.store_experience(
                np.random.randint(0, 5),
                np.random.randint(0, 2),
                np.random.random(),
                np.random.randint(0, 5),
                np.random.choice([True, False])
            )
        
        experience = {
            'state': 0,
            'action': 1,
            'reward': 1.0,
            'next_state': 1,
            'done': False
        }
        
        update_info = self.agent.update(experience)
        assert 'loss' in update_info
        assert isinstance(update_info['loss'], (int, float))
    
    def test_save_load(self):
        """Test agent save and load."""
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp_file:
            filepath = tmp_file.name
        
        try:
            # Save agent
            self.agent.save(filepath)
            assert os.path.exists(filepath)
            
            # Create new agent and load
            new_agent = ModernQLearningAgent(state_dim=5, action_dim=2)
            new_agent.load(filepath)
            
            # Check if loaded correctly
            assert new_agent.epsilon == self.agent.epsilon
            assert new_agent.update_count == self.agent.update_count
            
        finally:
            if os.path.exists(filepath):
                os.unlink(filepath)


class TestDQNAgent:
    """Test cases for DQNAgent."""
    
    def setup_method(self):
        """Setup test agent."""
        self.agent = DQNAgent(state_dim=5, action_dim=2)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        assert self.agent.state_dim == 5
        assert self.agent.action_dim == 2
        assert self.agent.dueling == True  # Default is True
        assert len(self.agent.memory) == 0
    
    def test_action_selection(self):
        """Test action selection."""
        state = 2
        action = self.agent.select_action(state, training=True)
        assert 0 <= action <= 1
    
    def test_update(self):
        """Test agent update."""
        # Add experiences to memory
        for _ in range(100):
            self.agent.store_experience(
                np.random.randint(0, 5),
                np.random.randint(0, 2),
                np.random.random(),
                np.random.randint(0, 5),
                np.random.choice([True, False])
            )
        
        experience = {
            'state': 0,
            'action': 1,
            'reward': 1.0,
            'next_state': 1,
            'done': False
        }
        
        update_info = self.agent.update(experience)
        assert 'loss' in update_info
        assert isinstance(update_info['loss'], (int, float))


class TestPolicyGradientAgent:
    """Test cases for PolicyGradientAgent."""
    
    def setup_method(self):
        """Setup test agent."""
        self.agent = PolicyGradientAgent(state_dim=5, action_dim=2)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        assert self.agent.state_dim == 5
        assert self.agent.action_dim == 2
        assert len(self.agent.episode_states) == 0
        assert len(self.agent.episode_actions) == 0
        assert len(self.agent.episode_rewards) == 0
    
    def test_action_selection(self):
        """Test action selection."""
        state = 2
        action = self.agent.select_action(state, training=True)
        assert 0 <= action <= 1
    
    def test_episode_storage(self):
        """Test episode step storage."""
        initial_length = len(self.agent.episode_states)
        
        self.agent.store_episode_step(0, 1, 1.0)
        assert len(self.agent.episode_states) == initial_length + 1
        assert len(self.agent.episode_actions) == initial_length + 1
        assert len(self.agent.episode_rewards) == initial_length + 1
    
    def test_update(self):
        """Test policy update."""
        # Add episode steps
        for i in range(10):
            self.agent.store_episode_step(i % 5, i % 2, 1.0)
        
        experience = {
            'state': 0,
            'action': 1,
            'reward': 1.0,
            'done': True  # End of episode
        }
        
        update_info = self.agent.update(experience)
        assert 'loss' in update_info
        assert isinstance(update_info['loss'], (int, float))
        
        # Episode data should be cleared after update
        assert len(self.agent.episode_states) == 0


class TestAgentFactory:
    """Test cases for agent factory function."""
    
    def test_create_q_learning_agent(self):
        """Test Q-learning agent creation."""
        agent = create_agent('q_learning', state_dim=5, action_dim=2)
        assert isinstance(agent, ModernQLearningAgent)
    
    def test_create_dqn_agent(self):
        """Test DQN agent creation."""
        agent = create_agent('dqn', state_dim=5, action_dim=2)
        assert isinstance(agent, DQNAgent)
    
    def test_create_policy_gradient_agent(self):
        """Test policy gradient agent creation."""
        agent = create_agent('policy_gradient', state_dim=5, action_dim=2)
        assert isinstance(agent, PolicyGradientAgent)
    
    def test_invalid_agent_type(self):
        """Test invalid agent type handling."""
        with pytest.raises(ValueError):
            create_agent('invalid_type', state_dim=5, action_dim=2)


class TestHealthcareTrainer:
    """Test cases for HealthcareTrainer."""
    
    def setup_method(self):
        """Setup test trainer."""
        self.config = create_default_config()
        self.trainer = HealthcareTrainer(
            config=self.config,
            log_dir="test_logs",
            use_wandb=False,
            use_tensorboard=False
        )
    
    def test_trainer_initialization(self):
        """Test trainer initialization."""
        assert self.trainer.config == self.config
        assert self.trainer.log_dir.exists()
        assert self.trainer.use_wandb == False
        assert self.trainer.use_tensorboard == False
    
    def test_create_environment(self):
        """Test environment creation."""
        env = self.trainer.create_environment(self.config['environment'])
        assert isinstance(env, HealthcareEnvironment)
    
    def test_create_custom_agent(self):
        """Test custom agent creation."""
        env = self.trainer.create_environment(self.config['environment'])
        agent = self.trainer.create_agent({'type': 'q_learning'}, env)
        assert isinstance(agent, ModernQLearningAgent)
    
    def test_evaluate_agent(self):
        """Test agent evaluation."""
        env = self.trainer.create_environment(self.config['environment'])
        agent = self.trainer.create_agent({'type': 'q_learning'}, env)
        
        eval_reward = self.trainer._evaluate_agent(agent, env, n_episodes=5)
        assert isinstance(eval_reward, (int, float))
    
    def test_save_config(self):
        """Test configuration saving."""
        self.trainer.save_config()
        config_path = self.trainer.log_dir / 'config.yaml'
        assert config_path.exists()


class TestConfiguration:
    """Test cases for configuration management."""
    
    def test_create_default_config(self):
        """Test default configuration creation."""
        config = create_default_config()
        
        assert 'seed' in config
        assert 'environment' in config
        assert 'agent' in config
        assert 'training' in config
        assert 'logging' in config
        
        assert config['environment']['type'] == 'healthcare'
        assert config['agent']['type'] == 'ppo'
    
    def test_config_structure(self):
        """Test configuration structure."""
        config = create_default_config()
        
        # Environment config
        env_config = config['environment']
        assert 'type' in env_config
        assert 'params' in env_config
        
        # Agent config
        agent_config = config['agent']
        assert 'type' in agent_config
        assert 'learning_rate' in agent_config
        assert 'gamma' in agent_config
        
        # Training config
        training_config = config['training']
        assert 'total_timesteps' in training_config
        assert 'eval_freq' in training_config


# Integration tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_healthcare_training_loop(self):
        """Test complete training loop with healthcare environment."""
        config = create_default_config()
        config['agent']['type'] = 'q_learning'
        config['training'] = {'episodes': 10, 'max_steps': 50}
        
        trainer = HealthcareTrainer(
            config=config,
            log_dir="test_logs_integration",
            use_wandb=False,
            use_tensorboard=False
        )
        
        env = trainer.create_environment(config['environment'])
        agent = trainer.create_agent(config['agent'], env)
        
        # Run short training
        metrics = trainer.train_custom_agent(agent, env, config['training'])
        
        assert 'episode_rewards' in metrics
        assert 'episode_lengths' in metrics
        assert len(metrics['episode_rewards']) == 10
    
    def test_environment_agent_interaction(self):
        """Test environment-agent interaction."""
        env = HealthcareEnvironment()
        agent = ModernQLearningAgent(state_dim=5, action_dim=2)
        
        state, _ = env.reset()
        episode_reward = 0
        
        for _ in range(10):
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            experience = {
                'state': state,
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': terminated or truncated
            }
            
            agent.update(experience)
            state = next_state
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        assert episode_reward is not None
        assert isinstance(episode_reward, (int, float))


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
