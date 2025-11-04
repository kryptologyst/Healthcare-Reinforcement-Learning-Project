#!/usr/bin/env python3
"""
Main entry point for Healthcare RL Project

This script provides a command-line interface for training, testing,
and evaluating healthcare RL agents.
"""

import argparse
import sys
import os
from pathlib import Path
import logging

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.training.trainer import HealthcareTrainer, load_config, create_default_config
from src.utils.utils import setup_logging, validate_config, create_experiment_name


def train_command(args):
    """Handle training command."""
    print(f"🚀 Starting training with config: {args.config}")
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = create_default_config()
        print("Using default configuration")
    
    # Validate configuration
    if not validate_config(config):
        print("❌ Invalid configuration")
        return 1
    
    # Setup logging
    log_dir = Path(args.log_dir)
    log_dir.mkdir(exist_ok=True)
    
    logger = setup_logging(
        log_level=args.log_level,
        log_file=log_dir / "training.log"
    )
    
    # Create experiment name
    experiment_name = create_experiment_name(config)
    logger.info(f"Experiment: {experiment_name}")
    
    # Initialize trainer
    trainer = HealthcareTrainer(
        config=config,
        log_dir=str(log_dir),
        use_wandb=args.wandb,
        use_tensorboard=args.tensorboard
    )
    
    try:
        # Create environment and agent
        logger.info("Creating environment and agent...")
        env = trainer.create_environment(config['environment'])
        agent = trainer.create_agent(config['agent'], env)
        
        # Train agent
        logger.info("Starting training...")
        if config['agent']['type'] in ['ppo', 'sac', 'td3', 'dqn', 'a2c']:
            metrics = trainer.train_sb3_agent(agent, config['training'])
        else:
            metrics = trainer.train_custom_agent(agent, env, config['training'])
        
        # Plot results
        logger.info("Plotting training results...")
        trainer.plot_training_results()
        
        # Save configuration
        trainer.save_config()
        
        logger.info("✅ Training completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
        return 1
    
    finally:
        trainer.cleanup()


def test_command(args):
    """Handle testing command."""
    print(f"🧪 Testing agent with config: {args.config}")
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = create_default_config()
    
    # Setup logging
    logger = setup_logging(log_level=args.log_level)
    
    try:
        # Create environment and agent
        trainer = HealthcareTrainer(config=config, log_dir="test_logs")
        env = trainer.create_environment(config['environment'])
        agent = trainer.create_agent(config['agent'], env)
        
        # Load model if specified
        if args.model:
            logger.info(f"Loading model from: {args.model}")
            agent.load(args.model)
        
        # Run test episodes
        logger.info(f"Running {args.episodes} test episodes...")
        test_rewards = []
        
        for episode in range(args.episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = agent.select_action(state, training=False)
                state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                done = terminated or truncated
            
            test_rewards.append(episode_reward)
            logger.info(f"Episode {episode + 1}: Reward = {episode_reward:.2f}")
        
        # Calculate statistics
        avg_reward = sum(test_rewards) / len(test_rewards)
        std_reward = (sum((r - avg_reward) ** 2 for r in test_rewards) / len(test_rewards)) ** 0.5
        
        logger.info(f"Test Results:")
        logger.info(f"  Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
        logger.info(f"  Min Reward: {min(test_rewards):.2f}")
        logger.info(f"  Max Reward: {max(test_rewards):.2f}")
        
        return 0
        
    except Exception as e:
        logger.error(f"❌ Testing failed: {str(e)}")
        return 1


def ui_command(args):
    """Handle UI command."""
    print("🎨 Launching Streamlit UI...")
    
    try:
        import subprocess
        import sys
        
        # Launch Streamlit app
        cmd = [sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py"]
        
        if args.port:
            cmd.extend(["--server.port", str(args.port)])
        
        if args.host:
            cmd.extend(["--server.address", args.host])
        
        subprocess.run(cmd)
        return 0
        
    except Exception as e:
        print(f"❌ Failed to launch UI: {str(e)}")
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Healthcare RL Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default configuration
  python main.py train
  
  # Train with custom configuration
  python main.py train --config config/ppo_healthcare.yaml
  
  # Test trained model
  python main.py test --model models/best_model.pkl --episodes 10
  
  # Launch UI
  python main.py ui
  
  # Launch UI on custom port
  python main.py ui --port 8502
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train RL agent')
    train_parser.add_argument('--config', '-c', help='Configuration file path')
    train_parser.add_argument('--log-dir', '-l', default='logs', help='Log directory')
    train_parser.add_argument('--log-level', default='INFO', 
                             choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                             help='Logging level')
    train_parser.add_argument('--wandb', action='store_true', 
                             help='Use Weights & Biases logging')
    train_parser.add_argument('--tensorboard', action='store_true', default=True,
                             help='Use TensorBoard logging')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test RL agent')
    test_parser.add_argument('--config', '-c', help='Configuration file path')
    test_parser.add_argument('--model', '-m', help='Model file path')
    test_parser.add_argument('--episodes', '-e', type=int, default=10,
                           help='Number of test episodes')
    test_parser.add_argument('--log-level', default='INFO',
                             choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                             help='Logging level')
    
    # UI command
    ui_parser = subparsers.add_parser('ui', help='Launch Streamlit UI')
    ui_parser.add_argument('--port', '-p', type=int, default=8501,
                          help='Port for Streamlit server')
    ui_parser.add_argument('--host', default='localhost',
                          help='Host for Streamlit server')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Execute command
    if args.command == 'train':
        return train_command(args)
    elif args.command == 'test':
        return test_command(args)
    elif args.command == 'ui':
        return ui_command(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
