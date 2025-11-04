#!/usr/bin/env python3
"""
Healthcare RL Project - Quick Demo

This script demonstrates the key features of the modernized healthcare RL project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.envs.healthcare import HealthcareEnvironment
from src.agents.modern_agents import create_agent
from src.training.trainer import HealthcareTrainer, create_default_config
from src.utils.utils import setup_logging, calculate_performance_metrics


def demo_environment():
    """Demonstrate the healthcare environment."""
    print("🏥 Healthcare Environment Demo")
    print("=" * 40)
    
    env = HealthcareEnvironment(render_mode="human")
    
    print(f"Action Space: {env.action_space}")
    print(f"Observation Space: {env.observation_space}")
    print(f"State Descriptions: {env.state_descriptions}")
    
    # Run a few episodes
    print("\nRunning sample episodes...")
    for episode in range(3):
        state, info = env.reset()
        print(f"\nEpisode {episode + 1}:")
        print(f"  Initial state: {state} ({env.state_descriptions[state]})")
        
        total_reward = 0
        step = 0
        
        while step < 10:  # Limit steps for demo
            action = env.action_space.sample()  # Random action
            next_state, reward, terminated, truncated, info = env.step(action)
            
            action_name = "No Treatment" if action == 0 else "Treatment"
            print(f"  Step {step + 1}: Action={action_name}, Reward={reward:.2f}, "
                  f"Next State={next_state} ({env.state_descriptions[next_state]})")
            
            total_reward += reward
            step += 1
            
            if terminated or truncated:
                break
        
        print(f"  Total Reward: {total_reward:.2f}")
    
    env.close()
    print("\n✅ Environment demo completed!")


def demo_agent():
    """Demonstrate RL agents."""
    print("\n🤖 RL Agent Demo")
    print("=" * 40)
    
    env = HealthcareEnvironment()
    
    # Test different agent types
    agent_types = ['q_learning', 'policy_gradient']
    
    for agent_type in agent_types:
        print(f"\nTesting {agent_type} agent...")
        
        # Create agent
        agent = create_agent(agent_type, state_dim=5, action_dim=2)
        
        # Quick training
        episode_rewards = []
        for episode in range(100):
            state, _ = env.reset()
            episode_reward = 0
            
            while True:
                action = agent.select_action(state, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                
                # Update agent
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
            
            episode_rewards.append(episode_reward)
        
        # Calculate performance metrics
        metrics = calculate_performance_metrics(episode_rewards)
        
        print(f"  Final Performance:")
        print(f"    Mean Reward: {metrics['mean_reward']:.2f}")
        print(f"    Final Reward: {metrics['final_reward']:.2f}")
        print(f"    Improvement: {metrics.get('improvement_percentage', 0):.1f}%")
    
    env.close()
    print("\n✅ Agent demo completed!")


def demo_training():
    """Demonstrate the training framework."""
    print("\n🚀 Training Framework Demo")
    print("=" * 40)
    
    # Create configuration
    config = create_default_config()
    config['agent']['type'] = 'q_learning'
    config['training'] = {
        'episodes': 200,
        'max_steps': 100,
        'eval_freq': 50,
        'save_freq': 100
    }
    
    print("Configuration:")
    print(f"  Agent: {config['agent']['type']}")
    print(f"  Episodes: {config['training']['episodes']}")
    print(f"  Environment: {config['environment']['type']}")
    
    # Setup logging
    logger = setup_logging("INFO")
    
    # Initialize trainer
    trainer = HealthcareTrainer(
        config=config,
        log_dir="demo_logs",
        use_wandb=False,
        use_tensorboard=False
    )
    
    try:
        # Create environment and agent
        env = trainer.create_environment(config['environment'])
        agent = trainer.create_agent(config['agent'], env)
        
        print("\nStarting training...")
        
        # Train agent
        metrics = trainer.train_custom_agent(agent, env, config['training'])
        
        print("\nTraining Results:")
        print(f"  Episodes completed: {len(metrics['episode_rewards'])}")
        
        if metrics['episode_rewards']:
            final_performance = calculate_performance_metrics(metrics['episode_rewards'])
            print(f"  Mean reward: {final_performance['mean_reward']:.2f}")
            print(f"  Final reward: {final_performance['final_reward']:.2f}")
            print(f"  Improvement: {final_performance.get('improvement_percentage', 0):.1f}%")
        
        # Save configuration
        trainer.save_config()
        print("\n✅ Configuration saved!")
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return 1
    
    finally:
        trainer.cleanup()
    
    print("\n✅ Training demo completed!")
    return 0


def demo_streamlit():
    """Demonstrate Streamlit UI."""
    print("\n🎨 Streamlit UI Demo")
    print("=" * 40)
    
    print("To launch the Streamlit UI, run:")
    print("  streamlit run src/ui/streamlit_app.py")
    print("\nOr use the command line:")
    print("  python main.py ui")
    print("\nThe UI provides:")
    print("  • Interactive training configuration")
    print("  • Real-time training visualization")
    print("  • Agent testing interface")
    print("  • Performance analysis tools")
    print("  • Configuration management")


def main():
    """Run all demos."""
    print("🏥 Healthcare RL Project - Complete Demo")
    print("=" * 50)
    
    try:
        # Demo 1: Environment
        demo_environment()
        
        # Demo 2: Agents
        demo_agent()
        
        # Demo 3: Training
        result = demo_training()
        if result != 0:
            return result
        
        # Demo 4: Streamlit UI info
        demo_streamlit()
        
        print("\n🎉 All demos completed successfully!")
        print("\nNext steps:")
        print("  1. Run 'python main.py train' to train with custom config")
        print("  2. Run 'python main.py ui' to launch the interactive UI")
        print("  3. Run 'pytest tests/' to run the test suite")
        print("  4. Check the README.md for detailed usage instructions")
        
        return 0
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
