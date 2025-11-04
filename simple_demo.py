#!/usr/bin/env python3
"""
Healthcare RL Project - Simple Demo (No Heavy Dependencies)

This script demonstrates the core functionality without requiring
stable-baselines3, tensorboard, or other heavy dependencies.
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.envs.healthcare import HealthcareEnvironment
from src.agents.modern_agents import create_agent


def simple_demo():
    """Run a simple demo of the core functionality."""
    print("🏥 Healthcare RL Project - Simple Demo")
    print("=" * 50)
    
    # Create environment
    print("\n1. Creating Healthcare Environment...")
    env = HealthcareEnvironment(render_mode="human")
    
    print(f"   Action Space: {env.action_space}")
    print(f"   Observation Space: {env.observation_space}")
    print(f"   State Descriptions: {env.state_descriptions}")
    
    # Test environment
    print("\n2. Testing Environment...")
    state, info = env.reset(seed=42)
    print(f"   Initial state: {state} ({env.state_descriptions[state]})")
    
    for step in range(5):
        action = env.action_space.sample()  # Random action
        next_state, reward, terminated, truncated, info = env.step(action)
        
        action_name = "No Treatment" if action == 0 else "Treatment"
        print(f"   Step {step + 1}: Action={action_name}, Reward={reward:.2f}, "
              f"Next State={next_state} ({env.state_descriptions[next_state]})")
        
        if terminated or truncated:
            print(f"   Episode ended: {'Terminated' if terminated else 'Truncated'}")
            break
    
    # Test Q-learning agent
    print("\n3. Testing Q-Learning Agent...")
    agent = create_agent('q_learning', state_dim=5, action_dim=2)
    
    # Quick training
    episode_rewards = []
    for episode in range(50):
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
        
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"   Episode {episode}: Average reward = {avg_reward:.2f}")
    
    # Final performance
    final_avg = np.mean(episode_rewards[-10:])
    initial_avg = np.mean(episode_rewards[:10])
    improvement = ((final_avg - initial_avg) / abs(initial_avg)) * 100 if initial_avg != 0 else 0
    
    print(f"\n   Training Results:")
    print(f"   - Initial average reward: {initial_avg:.2f}")
    print(f"   - Final average reward: {final_avg:.2f}")
    print(f"   - Improvement: {improvement:.1f}%")
    
    # Test trained agent
    print("\n4. Testing Trained Agent...")
    test_rewards = []
    for test_episode in range(5):
        state, _ = env.reset()
        episode_reward = 0
        
        while True:
            action = agent.select_action(state, training=False)  # No exploration
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            state = next_state
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        test_rewards.append(episode_reward)
        print(f"   Test episode {test_episode + 1}: Reward = {episode_reward:.2f}")
    
    avg_test_reward = np.mean(test_rewards)
    print(f"   Average test reward: {avg_test_reward:.2f}")
    
    env.close()
    
    print("\n✅ Simple demo completed successfully!")
    print("\nKey Features Demonstrated:")
    print("  ✓ Healthcare environment with realistic dynamics")
    print("  ✓ Q-learning agent with neural network approximation")
    print("  ✓ Training loop with experience replay")
    print("  ✓ Agent performance improvement")
    print("  ✓ Trained agent evaluation")
    
    print("\nNext Steps:")
    print("  • Install full dependencies: pip install -r requirements.txt")
    print("  • Run full demo: python demo.py")
    print("  • Launch UI: streamlit run src/ui/streamlit_app.py")
    print("  • Train with PPO: python main.py train --config config/ppo_healthcare.yaml")
    
    return 0


if __name__ == "__main__":
    try:
        sys.exit(simple_demo())
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        print("\nThis might be due to missing dependencies.")
        print("Try installing the requirements: pip install -r requirements.txt")
        sys.exit(1)
