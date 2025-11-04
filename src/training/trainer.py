"""
Training Module for Healthcare RL Agents

This module provides training utilities and integration with stable-baselines3
for state-of-the-art RL algorithms including PPO, SAC, TD3, and Rainbow DQN.
"""

import numpy as np
import torch
import gymnasium as gym
from typing import Dict, List, Tuple, Optional, Any, Callable
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import yaml
from datetime import datetime
import logging
from tqdm import tqdm
import wandb
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    try:
        from tensorboardX import SummaryWriter
    except ImportError:
        SummaryWriter = None

# Stable Baselines3 imports
from stable_baselines3 import PPO, SAC, TD3, DQN, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.utils import set_random_seed

# Local imports
from src.envs.healthcare import HealthcareEnvironment, ContinuousHealthcareEnvironment
from src.agents.modern_agents import create_agent


class HealthcareTrainingCallback(BaseCallback):
    """Custom callback for healthcare training monitoring."""
    
    def __init__(self, 
                 eval_env: gym.Env,
                 eval_freq: int = 10000,
                 n_eval_episodes: int = 10,
                 verbose: int = 1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.eval_rewards = []
        self.eval_episode_lengths = []
        
    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            self._evaluate_model()
        return True
    
    def _evaluate_model(self):
        """Evaluate the current model."""
        episode_rewards = []
        episode_lengths = []
        
        for _ in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        mean_length = np.mean(episode_lengths)
        
        self.eval_rewards.append(mean_reward)
        self.eval_episode_lengths.append(mean_length)
        
        if self.verbose > 0:
            print(f"Eval: Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}, "
                  f"Mean length = {mean_length:.2f}")


class HealthcareTrainer:
    """
    Main trainer class for healthcare RL agents.
    Supports both custom agents and stable-baselines3 algorithms.
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 log_dir: str = "logs",
                 use_wandb: bool = False,
                 use_tensorboard: bool = True):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration dictionary
            log_dir: Directory for logging
            use_wandb: Whether to use Weights & Biases logging
            use_tensorboard: Whether to use TensorBoard logging
        """
        self.config = config
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Setup experiment tracking
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        
        if self.use_wandb:
            wandb.init(
                project="healthcare-rl",
                config=config,
                name=f"healthcare_rl_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        
        if self.use_tensorboard and SummaryWriter is not None:
            self.tb_writer = SummaryWriter(self.log_dir / "tensorboard")
        else:
            self.tb_writer = None
        
        # Training metrics
        self.training_metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'eval_rewards': [],
            'eval_lengths': []
        }
        
        # Set random seeds
        set_random_seed(config.get('seed', 42))
        
    def _setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_dir / 'training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def create_environment(self, env_config: Dict[str, Any]) -> gym.Env:
        """Create and configure the training environment."""
        env_type = env_config.get('type', 'healthcare')
        
        if env_type == 'healthcare':
            env = HealthcareEnvironment(**env_config.get('params', {}))
        elif env_type == 'continuous_healthcare':
            env = ContinuousHealthcareEnvironment(**env_config.get('params', {}))
        elif env_type == 'gymnasium':
            env = gym.make(env_config['name'], **env_config.get('params', {}))
        else:
            raise ValueError(f"Unknown environment type: {env_type}")
        
        # Wrap with Monitor for episode statistics
        env = Monitor(env, self.log_dir / "monitor")
        
        return env
    
    def create_agent(self, agent_config: Dict[str, Any], env: gym.Env) -> Any:
        """Create the RL agent."""
        agent_type = agent_config.get('type', 'ppo')
        
        if agent_type in ['ppo', 'sac', 'td3', 'dqn', 'a2c']:
            return self._create_sb3_agent(agent_type, agent_config, env)
        else:
            return self._create_custom_agent(agent_type, agent_config, env)
    
    def _create_sb3_agent(self, agent_type: str, config: Dict[str, Any], env: gym.Env) -> Any:
        """Create stable-baselines3 agent."""
        policy = config.get('policy', 'MlpPolicy')
        learning_rate = config.get('learning_rate', 3e-4)
        
        # Create vectorized environment
        vec_env = DummyVecEnv([lambda: env])
        
        # Normalize observations if specified
        if config.get('normalize_obs', False):
            vec_env = VecNormalize(vec_env)
        
        # Create agent based on type
        if agent_type == 'ppo':
            agent = PPO(
                policy=policy,
                env=vec_env,
                learning_rate=learning_rate,
                n_steps=config.get('n_steps', 2048),
                batch_size=config.get('batch_size', 64),
                n_epochs=config.get('n_epochs', 10),
                gamma=config.get('gamma', 0.99),
                gae_lambda=config.get('gae_lambda', 0.95),
                clip_range=config.get('clip_range', 0.2),
                ent_coef=config.get('ent_coef', 0.0),
                vf_coef=config.get('vf_coef', 0.5),
                max_grad_norm=config.get('max_grad_norm', 0.5),
                verbose=1,
                tensorboard_log=str(self.log_dir / "tensorboard") if self.use_tensorboard and SummaryWriter is not None else None
            )
        elif agent_type == 'sac':
            agent = SAC(
                policy=policy,
                env=vec_env,
                learning_rate=learning_rate,
                buffer_size=config.get('buffer_size', 100000),
                learning_starts=config.get('learning_starts', 100),
                batch_size=config.get('batch_size', 256),
                tau=config.get('tau', 0.005),
                gamma=config.get('gamma', 0.99),
                train_freq=config.get('train_freq', 1),
                gradient_steps=config.get('gradient_steps', 1),
                ent_coef=config.get('ent_coef', 'auto'),
                target_update_interval=config.get('target_update_interval', 1),
                target_entropy=config.get('target_entropy', 'auto'),
                verbose=1,
                tensorboard_log=str(self.log_dir / "tensorboard") if self.use_tensorboard and SummaryWriter is not None else None
            )
        elif agent_type == 'td3':
            agent = TD3(
                policy=policy,
                env=vec_env,
                learning_rate=learning_rate,
                buffer_size=config.get('buffer_size', 100000),
                learning_starts=config.get('learning_starts', 100),
                batch_size=config.get('batch_size', 256),
                tau=config.get('tau', 0.005),
                gamma=config.get('gamma', 0.99),
                train_freq=config.get('train_freq', 1),
                gradient_steps=config.get('gradient_steps', 1),
                policy_delay=config.get('policy_delay', 2),
                target_policy_noise=config.get('target_policy_noise', 0.2),
                target_noise_clip=config.get('target_noise_clip', 0.5),
                verbose=1,
                tensorboard_log=str(self.log_dir / "tensorboard") if self.use_tensorboard and SummaryWriter is not None else None
            )
        elif agent_type == 'dqn':
            agent = DQN(
                policy=policy,
                env=vec_env,
                learning_rate=learning_rate,
                buffer_size=config.get('buffer_size', 10000),
                learning_starts=config.get('learning_starts', 500),
                batch_size=config.get('batch_size', 32),
                tau=config.get('tau', 1.0),
                gamma=config.get('gamma', 0.99),
                train_freq=config.get('train_freq', 4),
                gradient_steps=config.get('gradient_steps', 1),
                target_update_interval=config.get('target_update_interval', 1000),
                exploration_fraction=config.get('exploration_fraction', 0.1),
                exploration_initial_eps=config.get('exploration_initial_eps', 1.0),
                exploration_final_eps=config.get('exploration_final_eps', 0.05),
                max_grad_norm=config.get('max_grad_norm', 10),
                verbose=1,
                tensorboard_log=str(self.log_dir / "tensorboard") if self.use_tensorboard and SummaryWriter is not None else None
            )
        elif agent_type == 'a2c':
            agent = A2C(
                policy=policy,
                env=vec_env,
                learning_rate=learning_rate,
                n_steps=config.get('n_steps', 5),
                gamma=config.get('gamma', 0.99),
                gae_lambda=config.get('gae_lambda', 1.0),
                ent_coef=config.get('ent_coef', 0.0),
                vf_coef=config.get('vf_coef', 0.25),
                max_grad_norm=config.get('max_grad_norm', 0.5),
                verbose=1,
                tensorboard_log=str(self.log_dir / "tensorboard") if self.use_tensorboard and SummaryWriter is not None else None
            )
        
        return agent
    
    def _create_custom_agent(self, agent_type: str, config: Dict[str, Any], env: gym.Env) -> Any:
        """Create custom agent."""
        state_dim = env.observation_space.n if hasattr(env.observation_space, 'n') else env.observation_space.shape[0]
        action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
        
        return create_agent(agent_type, state_dim, action_dim, **config.get('params', {}))
    
    def train_custom_agent(self, agent: Any, env: gym.Env, training_config: Dict[str, Any]) -> Dict[str, List[float]]:
        """Train a custom agent."""
        episodes = training_config.get('episodes', 1000)
        max_steps = training_config.get('max_steps', 1000)
        eval_freq = training_config.get('eval_freq', 100)
        save_freq = training_config.get('save_freq', 500)
        
        self.logger.info(f"Starting training for {episodes} episodes")
        
        for episode in tqdm(range(episodes), desc="Training"):
            state, _ = env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(max_steps):
                action = agent.select_action(state, training=True)
                next_state, reward, terminated, truncated, info = env.step(action)
                
                # Update agent
                experience = {
                    'state': state,
                    'action': action,
                    'reward': reward,
                    'next_state': next_state,
                    'done': terminated or truncated
                }
                
                update_info = agent.update(experience)
                
                state = next_state
                episode_reward += reward
                episode_length += 1
                
                if terminated or truncated:
                    break
            
            # Store metrics
            self.training_metrics['episode_rewards'].append(episode_reward)
            self.training_metrics['episode_lengths'].append(episode_length)
            if update_info:
                self.training_metrics['losses'].append(update_info.get('loss', 0))
            
            # Logging
            if episode % 100 == 0:
                avg_reward = np.mean(self.training_metrics['episode_rewards'][-100:])
                avg_length = np.mean(self.training_metrics['episode_lengths'][-100:])
                self.logger.info(f"Episode {episode}: Avg Reward = {avg_reward:.2f}, Avg Length = {avg_length:.2f}")
                
                if self.use_wandb:
                    wandb.log({
                        "episode": episode,
                        "avg_reward": avg_reward,
                        "avg_length": avg_length,
                        "epsilon": update_info.get('epsilon', 0) if update_info else 0
                    })
            
            # Evaluation
            if episode % eval_freq == 0 and episode > 0:
                eval_reward = self._evaluate_agent(agent, env, n_episodes=10)
                self.training_metrics['eval_rewards'].append(eval_reward)
                self.logger.info(f"Evaluation at episode {episode}: Reward = {eval_reward:.2f}")
            
            # Save checkpoint
            if episode % save_freq == 0 and episode > 0:
                checkpoint_path = self.log_dir / f"checkpoint_episode_{episode}.pkl"
                agent.save(str(checkpoint_path))
        
        return self.training_metrics
    
    def train_sb3_agent(self, agent: Any, training_config: Dict[str, Any]) -> Dict[str, List[float]]:
        """Train a stable-baselines3 agent."""
        total_timesteps = training_config.get('total_timesteps', 100000)
        eval_freq = training_config.get('eval_freq', 10000)
        save_freq = training_config.get('save_freq', 50000)
        
        # Create evaluation environment
        eval_env = self.create_environment(self.config['environment'])
        eval_env = Monitor(eval_env, self.log_dir / "eval_monitor")
        
        # Setup callbacks
        callbacks = []
        
        # Evaluation callback
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=self.log_dir / "best_model",
            log_path=self.log_dir / "eval_logs",
            eval_freq=eval_freq,
            deterministic=True,
            render=False,
            verbose=1
        )
        callbacks.append(eval_callback)
        
        # Custom callback for additional monitoring
        custom_callback = HealthcareTrainingCallback(
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=10
        )
        callbacks.append(custom_callback)
        
        self.logger.info(f"Starting training for {total_timesteps} timesteps")
        
        # Train the agent
        agent.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
        
        # Save final model
        final_model_path = self.log_dir / "final_model"
        agent.save(str(final_model_path))
        
        # Load evaluation results
        try:
            eval_results = load_results(self.log_dir / "eval_logs")
            self.training_metrics['eval_rewards'] = eval_results['r'].tolist()
            self.training_metrics['eval_lengths'] = eval_results['l'].tolist()
        except:
            self.logger.warning("Could not load evaluation results")
        
        return self.training_metrics
    
    def _evaluate_agent(self, agent: Any, env: gym.Env, n_episodes: int = 10) -> float:
        """Evaluate agent performance."""
        episode_rewards = []
        
        for _ in range(n_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = agent.select_action(state, training=False)
                state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
        
        return np.mean(episode_rewards)
    
    def plot_training_results(self, save_path: Optional[str] = None):
        """Plot training results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        if self.training_metrics['episode_rewards']:
            axes[0, 0].plot(self.training_metrics['episode_rewards'])
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)
        
        # Episode lengths
        if self.training_metrics['episode_lengths']:
            axes[0, 1].plot(self.training_metrics['episode_lengths'])
            axes[0, 1].set_title('Episode Lengths')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Length')
            axes[0, 1].grid(True)
        
        # Losses
        if self.training_metrics['losses']:
            axes[1, 0].plot(self.training_metrics['losses'])
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_xlabel('Update')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].grid(True)
        
        # Evaluation rewards
        if self.training_metrics['eval_rewards']:
            axes[1, 1].plot(self.training_metrics['eval_rewards'])
            axes[1, 1].set_title('Evaluation Rewards')
            axes[1, 1].set_xlabel('Evaluation')
            axes[1, 1].set_ylabel('Reward')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.log_dir / 'training_results.png', dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_config(self):
        """Save training configuration."""
        config_path = self.log_dir / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def cleanup(self):
        """Cleanup resources."""
        if self.tb_writer is not None:
            self.tb_writer.close()
        
        if self.use_wandb:
            wandb.finish()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_default_config() -> Dict[str, Any]:
    """Create default training configuration."""
    return {
        'seed': 42,
        'environment': {
            'type': 'healthcare',
            'params': {
                'max_episode_steps': 50,
                'treatment_success_prob': 0.8,
                'deterioration_prob': 0.5,
                'treatment_cost': 2.0
            }
        },
        'agent': {
            'type': 'ppo',
            'policy': 'MlpPolicy',
            'learning_rate': 3e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'gamma': 0.99,
            'clip_range': 0.2
        },
        'training': {
            'total_timesteps': 100000,
            'eval_freq': 10000,
            'save_freq': 50000
        },
        'logging': {
            'use_wandb': False,
            'use_tensorboard': True
        }
    }


if __name__ == "__main__":
    # Example usage
    config = create_default_config()
    
    trainer = HealthcareTrainer(
        config=config,
        log_dir="logs/healthcare_rl",
        use_wandb=False,
        use_tensorboard=True
    )
    
    # Create environment and agent
    env = trainer.create_environment(config['environment'])
    agent = trainer.create_agent(config['agent'], env)
    
    # Train agent
    if config['agent']['type'] in ['ppo', 'sac', 'td3', 'dqn', 'a2c']:
        metrics = trainer.train_sb3_agent(agent, config['training'])
    else:
        metrics = trainer.train_custom_agent(agent, env, config['training'])
    
    # Plot results
    trainer.plot_training_results()
    
    # Save configuration
    trainer.save_config()
    
    # Cleanup
    trainer.cleanup()
    
    print("Training completed successfully!")
