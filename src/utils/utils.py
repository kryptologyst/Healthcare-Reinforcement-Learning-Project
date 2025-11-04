"""
Utility functions for Healthcare RL Project

This module provides common utility functions used across the project.
"""

import numpy as np
import torch
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger("healthcare_rl")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_yaml_config(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        filepath: Path to YAML file
    
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def save_yaml_config(config: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save YAML file
    """
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def load_json_config(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        filepath: Path to JSON file
    
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json_config(config: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """
    Save configuration to JSON file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save JSON file
    """
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)


def set_random_seeds(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_directory_structure(base_path: Union[str, Path]) -> None:
    """
    Create standard directory structure for the project.
    
    Args:
        base_path: Base path for the project
    """
    base_path = Path(base_path)
    
    directories = [
        "logs",
        "models",
        "checkpoints",
        "config",
        "data",
        "notebooks",
        "tests",
        "src/agents",
        "src/envs",
        "src/training",
        "src/ui",
        "src/utils"
    ]
    
    for directory in directories:
        (base_path / directory).mkdir(parents=True, exist_ok=True)


def calculate_moving_average(data: List[float], window_size: int = 10) -> List[float]:
    """
    Calculate moving average of data.
    
    Args:
        data: Input data
        window_size: Window size for moving average
    
    Returns:
        Moving average values
    """
    if len(data) < window_size:
        return data
    
    moving_avg = []
    for i in range(len(data)):
        start_idx = max(0, i - window_size + 1)
        moving_avg.append(np.mean(data[start_idx:i+1]))
    
    return moving_avg


def plot_learning_curves(metrics: Dict[str, List[float]], 
                        save_path: Optional[str] = None,
                        title: str = "Learning Curves") -> None:
    """
    Plot learning curves from training metrics.
    
    Args:
        metrics: Dictionary containing training metrics
        save_path: Optional path to save the plot
        title: Plot title
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(title, fontsize=16)
    
    # Episode rewards
    if 'episode_rewards' in metrics and metrics['episode_rewards']:
        axes[0, 0].plot(metrics['episode_rewards'], alpha=0.7, label='Raw')
        if len(metrics['episode_rewards']) > 10:
            moving_avg = calculate_moving_average(metrics['episode_rewards'], 50)
            axes[0, 0].plot(moving_avg, label='Moving Average (50)', linewidth=2)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
    
    # Episode lengths
    if 'episode_lengths' in metrics and metrics['episode_lengths']:
        axes[0, 1].plot(metrics['episode_lengths'], alpha=0.7)
        axes[0, 1].set_title('Episode Lengths')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Length')
        axes[0, 1].grid(True)
    
    # Losses
    if 'losses' in metrics and metrics['losses']:
        axes[1, 0].plot(metrics['losses'], alpha=0.7)
        axes[1, 0].set_title('Training Loss')
        axes[1, 0].set_xlabel('Update')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True)
    
    # Evaluation rewards
    if 'eval_rewards' in metrics and metrics['eval_rewards']:
        axes[1, 1].plot(metrics['eval_rewards'], marker='o', linewidth=2)
        axes[1, 1].set_title('Evaluation Rewards')
        axes[1, 1].set_xlabel('Evaluation')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def calculate_performance_metrics(episode_rewards: List[float]) -> Dict[str, float]:
    """
    Calculate performance metrics from episode rewards.
    
    Args:
        episode_rewards: List of episode rewards
    
    Returns:
        Dictionary containing performance metrics
    """
    if not episode_rewards:
        return {}
    
    rewards = np.array(episode_rewards)
    
    metrics = {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'min_reward': np.min(rewards),
        'max_reward': np.max(rewards),
        'final_reward': rewards[-1],
        'total_episodes': len(rewards)
    }
    
    # Calculate improvement percentage
    if len(rewards) > 1:
        initial_reward = rewards[0]
        final_reward = rewards[-1]
        if initial_reward != 0:
            metrics['improvement_percentage'] = ((final_reward - initial_reward) / abs(initial_reward)) * 100
        else:
            metrics['improvement_percentage'] = 0
    
    # Calculate convergence episode (first episode where reward is within 5% of final reward)
    if len(rewards) > 10:
        final_reward = rewards[-1]
        threshold = 0.05 * abs(final_reward)
        convergence_idx = None
        
        for i, reward in enumerate(rewards):
            if abs(reward - final_reward) <= threshold:
                convergence_idx = i
                break
        
        metrics['convergence_episode'] = convergence_idx if convergence_idx is not None else len(rewards) - 1
    
    return metrics


def format_time_duration(seconds: float) -> str:
    """
    Format time duration in a human-readable format.
    
    Args:
        seconds: Duration in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def get_device() -> torch.device:
    """
    Get the appropriate device (CPU or GPU) for PyTorch operations.
    
    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def save_checkpoint(model: Any, 
                   optimizer: Any, 
                   epoch: int, 
                   loss: float, 
                   filepath: Union[str, Path]) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        loss: Current loss
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'timestamp': datetime.now().isoformat()
    }
    
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        filepath: Path to checkpoint file
    
    Returns:
        Checkpoint dictionary
    """
    return torch.load(filepath, map_location=get_device())


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration dictionary.
    
    Args:
        config: Configuration dictionary
    
    Returns:
        True if valid, False otherwise
    """
    required_keys = ['environment', 'agent', 'training']
    
    for key in required_keys:
        if key not in config:
            print(f"Missing required key: {key}")
            return False
    
    # Validate environment config
    env_config = config['environment']
    if 'type' not in env_config:
        print("Missing environment type")
        return False
    
    # Validate agent config
    agent_config = config['agent']
    if 'type' not in agent_config:
        print("Missing agent type")
        return False
    
    # Validate training config
    training_config = config['training']
    if 'total_timesteps' not in training_config and 'episodes' not in training_config:
        print("Missing training duration (total_timesteps or episodes)")
        return False
    
    return True


def create_experiment_name(config: Dict[str, Any]) -> str:
    """
    Create experiment name from configuration.
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Experiment name string
    """
    env_type = config['environment']['type']
    agent_type = config['agent']['type']
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    return f"{env_type}_{agent_type}_{timestamp}"


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test logging setup
    logger = setup_logging("INFO")
    logger.info("Logger setup successful")
    
    # Test random seeds
    set_random_seeds(42)
    logger.info("Random seeds set")
    
    # Test device detection
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Test directory creation
    create_directory_structure("test_project")
    logger.info("Directory structure created")
    
    # Test moving average
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    moving_avg = calculate_moving_average(data, 3)
    logger.info(f"Moving average: {moving_avg}")
    
    # Test performance metrics
    rewards = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    metrics = calculate_performance_metrics(rewards)
    logger.info(f"Performance metrics: {metrics}")
    
    print("All utility functions tested successfully!")
