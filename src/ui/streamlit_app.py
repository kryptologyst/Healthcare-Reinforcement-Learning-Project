"""
Streamlit UI for Healthcare RL Project

This module provides an interactive web interface for training, visualizing,
and testing healthcare RL agents.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yaml
import json
from pathlib import Path
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.envs.healthcare import HealthcareEnvironment, ContinuousHealthcareEnvironment
from src.agents.modern_agents import create_agent
from src.training.trainer import HealthcareTrainer, create_default_config, load_config


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Healthcare RL Dashboard",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🏥 Healthcare Reinforcement Learning Dashboard")
    st.markdown("---")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Environment selection
        st.subheader("Environment")
        env_type = st.selectbox(
            "Environment Type",
            ["healthcare", "continuous_healthcare", "gymnasium"],
            help="Choose the environment type"
        )
        
        if env_type == "healthcare":
            max_steps = st.slider("Max Episode Steps", 10, 100, 50)
            success_prob = st.slider("Treatment Success Probability", 0.1, 1.0, 0.8)
            deterioration_prob = st.slider("Deterioration Probability", 0.1, 1.0, 0.5)
            treatment_cost = st.slider("Treatment Cost", 0.0, 5.0, 2.0)
            
            env_config = {
                'type': 'healthcare',
                'params': {
                    'max_episode_steps': max_steps,
                    'treatment_success_prob': success_prob,
                    'deterioration_prob': deterioration_prob,
                    'treatment_cost': treatment_cost
                }
            }
        elif env_type == "continuous_healthcare":
            max_steps = st.slider("Max Episode Steps", 10, 100, 50)
            env_config = {
                'type': 'continuous_healthcare',
                'params': {'max_episode_steps': max_steps}
            }
        else:  # gymnasium
            gym_env = st.selectbox(
                "Gymnasium Environment",
                ["CartPole-v1", "MountainCar-v0", "Acrobot-v1", "LunarLander-v2"]
            )
            env_config = {
                'type': 'gymnasium',
                'name': gym_env,
                'params': {}
            }
        
        # Agent selection
        st.subheader("Agent")
        agent_type = st.selectbox(
            "Agent Type",
            ["ppo", "sac", "td3", "dqn", "a2c", "q_learning", "policy_gradient"],
            help="Choose the RL algorithm"
        )
        
        learning_rate = st.slider("Learning Rate", 1e-5, 1e-2, 3e-4, format="%.2e")
        gamma = st.slider("Discount Factor (Gamma)", 0.8, 0.99, 0.99)
        
        agent_config = {
            'type': agent_type,
            'learning_rate': learning_rate,
            'gamma': gamma
        }
        
        # Training parameters
        st.subheader("Training")
        if agent_type in ["ppo", "sac", "td3", "dqn", "a2c"]:
            total_timesteps = st.slider("Total Timesteps", 10000, 500000, 100000)
            training_config = {
                'total_timesteps': total_timesteps,
                'eval_freq': 10000,
                'save_freq': 50000
            }
        else:
            episodes = st.slider("Episodes", 100, 5000, 1000)
            max_steps = st.slider("Max Steps per Episode", 50, 1000, 1000)
            training_config = {
                'episodes': episodes,
                'max_steps': max_steps,
                'eval_freq': 100,
                'save_freq': 500
            }
        
        # Logging options
        st.subheader("Logging")
        use_wandb = st.checkbox("Use Weights & Biases", False)
        use_tensorboard = st.checkbox("Use TensorBoard", True)
    
    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏃‍♂️ Training", "📊 Visualization", "🎮 Testing", "📈 Analysis", "⚙️ Configuration"
    ])
    
    with tab1:
        training_tab(env_config, agent_config, training_config, use_wandb, use_tensorboard)
    
    with tab2:
        visualization_tab()
    
    with tab3:
        testing_tab(env_config, agent_config)
    
    with tab4:
        analysis_tab()
    
    with tab5:
        configuration_tab()


def training_tab(env_config, agent_config, training_config, use_wandb, use_tensorboard):
    """Training tab content."""
    st.header("🚀 Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Training Configuration")
        
        # Display current configuration
        config = {
            'seed': 42,
            'environment': env_config,
            'agent': agent_config,
            'training': training_config,
            'logging': {
                'use_wandb': use_wandb,
                'use_tensorboard': use_tensorboard
            }
        }
        
        st.json(config)
        
        # Training controls
        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Training in progress..."):
                try:
                    # Create trainer
                    trainer = HealthcareTrainer(
                        config=config,
                        log_dir="logs/streamlit_training",
                        use_wandb=use_wandb,
                        use_tensorboard=use_tensorboard
                    )
                    
                    # Create environment and agent
                    env = trainer.create_environment(config['environment'])
                    agent = trainer.create_agent(config['agent'], env)
                    
                    # Train agent
                    if config['agent']['type'] in ['ppo', 'sac', 'td3', 'dqn', 'a2c']:
                        metrics = trainer.train_sb3_agent(agent, config['training'])
                    else:
                        metrics = trainer.train_custom_agent(agent, env, config['training'])
                    
                    # Save results
                    trainer.save_config()
                    trainer.cleanup()
                    
                    st.success("✅ Training completed successfully!")
                    st.session_state['training_completed'] = True
                    st.session_state['metrics'] = metrics
                    
                except Exception as e:
                    st.error(f"❌ Training failed: {str(e)}")
    
    with col2:
        st.subheader("Training Status")
        
        if 'training_completed' in st.session_state and st.session_state['training_completed']:
            st.success("✅ Training Completed")
            
            if 'metrics' in st.session_state:
                metrics = st.session_state['metrics']
                
                # Display key metrics
                if metrics['episode_rewards']:
                    avg_reward = np.mean(metrics['episode_rewards'][-100:])
                    st.metric("Average Reward (Last 100)", f"{avg_reward:.2f}")
                
                if metrics['episode_lengths']:
                    avg_length = np.mean(metrics['episode_lengths'][-100:])
                    st.metric("Average Episode Length", f"{avg_length:.2f}")
                
                if metrics['eval_rewards']:
                    best_eval = max(metrics['eval_rewards'])
                    st.metric("Best Evaluation Reward", f"{best_eval:.2f}")
        else:
            st.info("⏳ No training completed yet")


def visualization_tab():
    """Visualization tab content."""
    st.header("📊 Training Visualization")
    
    if 'metrics' not in st.session_state:
        st.warning("⚠️ No training data available. Please complete training first.")
        return
    
    metrics = st.session_state['metrics']
    
    # Create visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Episode Rewards")
        if metrics['episode_rewards']:
            fig = px.line(
                x=list(range(len(metrics['episode_rewards']))),
                y=metrics['episode_rewards'],
                title="Episode Rewards Over Time",
                labels={'x': 'Episode', 'y': 'Reward'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Episode Lengths")
        if metrics['episode_lengths']:
            fig = px.line(
                x=list(range(len(metrics['episode_lengths']))),
                y=metrics['episode_lengths'],
                title="Episode Lengths Over Time",
                labels={'x': 'Episode', 'y': 'Length'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Training Loss")
        if metrics['losses']:
            fig = px.line(
                x=list(range(len(metrics['losses']))),
                y=metrics['losses'],
                title="Training Loss Over Time",
                labels={'x': 'Update', 'y': 'Loss'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Evaluation Rewards")
        if metrics['eval_rewards']:
            fig = px.line(
                x=list(range(len(metrics['eval_rewards']))),
                y=metrics['eval_rewards'],
                title="Evaluation Rewards Over Time",
                labels={'x': 'Evaluation', 'y': 'Reward'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    # Summary statistics
    st.subheader("📈 Summary Statistics")
    
    if metrics['episode_rewards']:
        rewards_df = pd.DataFrame({
            'Metric': ['Mean', 'Std', 'Min', 'Max', 'Final'],
            'Episode Rewards': [
                np.mean(metrics['episode_rewards']),
                np.std(metrics['episode_rewards']),
                np.min(metrics['episode_rewards']),
                np.max(metrics['episode_rewards']),
                metrics['episode_rewards'][-1]
            ]
        })
        st.dataframe(rewards_df, use_container_width=True)


def testing_tab(env_config, agent_config):
    """Testing tab content."""
    st.header("🎮 Agent Testing")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Test Configuration")
        
        n_episodes = st.slider("Number of Test Episodes", 1, 50, 10)
        render_mode = st.selectbox("Render Mode", ["human", "none"])
        
        if st.button("🧪 Run Test", type="primary"):
            with st.spinner("Running test episodes..."):
                try:
                    # Create environment
                    if env_config['type'] == 'healthcare':
                        env = HealthcareEnvironment(**env_config['params'])
                    elif env_config['type'] == 'continuous_healthcare':
                        env = ContinuousHealthcareEnvironment(**env_config['params'])
                    else:
                        import gymnasium as gym
                        env = gym.make(env_config['name'], **env_config['params'])
                    
                    # Create agent (simplified for testing)
                    if agent_config['type'] in ['ppo', 'sac', 'td3', 'dqn', 'a2c']:
                        st.warning("⚠️ Stable-baselines3 agents require trained models. Using random policy for demo.")
                        agent = None
                    else:
                        state_dim = env.observation_space.n if hasattr(env.observation_space, 'n') else env.observation_space.shape[0]
                        action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
                        agent = create_agent(agent_config['type'], state_dim, action_dim)
                    
                    # Run test episodes
                    test_results = []
                    
                    for episode in range(n_episodes):
                        state, _ = env.reset()
                        episode_reward = 0
                        episode_length = 0
                        done = False
                        
                        while not done:
                            if agent:
                                action = agent.select_action(state, training=False)
                            else:
                                action = env.action_space.sample()
                            
                            state, reward, terminated, truncated, info = env.step(action)
                            episode_reward += reward
                            episode_length += 1
                            done = terminated or truncated
                            
                            if render_mode == "human":
                                st.write(f"Step {episode_length}: State={state}, Action={action}, Reward={reward:.2f}")
                        
                        test_results.append({
                            'Episode': episode + 1,
                            'Total Reward': episode_reward,
                            'Episode Length': episode_length
                        })
                    
                    st.session_state['test_results'] = test_results
                    st.success(f"✅ Completed {n_episodes} test episodes!")
                    
                except Exception as e:
                    st.error(f"❌ Testing failed: {str(e)}")
    
    with col2:
        st.subheader("Test Results")
        
        if 'test_results' in st.session_state:
            test_results = st.session_state['test_results']
            
            # Display results table
            results_df = pd.DataFrame(test_results)
            st.dataframe(results_df, use_container_width=True)
            
            # Summary metrics
            avg_reward = np.mean([r['Total Reward'] for r in test_results])
            avg_length = np.mean([r['Episode Length'] for r in test_results])
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Average Reward", f"{avg_reward:.2f}")
            with col2:
                st.metric("Average Episode Length", f"{avg_length:.2f}")
            
            # Plot results
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Episode Rewards", "Episode Lengths")
            )
            
            fig.add_trace(
                go.Scatter(x=[r['Episode'] for r in test_results], 
                          y=[r['Total Reward'] for r in test_results],
                          mode='lines+markers', name='Rewards'),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=[r['Episode'] for r in test_results], 
                          y=[r['Episode Length'] for r in test_results],
                          mode='lines+markers', name='Lengths'),
                row=1, col=2
            )
            
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("ℹ️ No test results available. Run a test first.")


def analysis_tab():
    """Analysis tab content."""
    st.header("📈 Performance Analysis")
    
    if 'metrics' not in st.session_state:
        st.warning("⚠️ No training data available for analysis.")
        return
    
    metrics = st.session_state['metrics']
    
    # Learning curve analysis
    st.subheader("📊 Learning Curve Analysis")
    
    if metrics['episode_rewards']:
        # Calculate moving averages
        window_size = min(50, len(metrics['episode_rewards']) // 10)
        if window_size > 1:
            moving_avg = pd.Series(metrics['episode_rewards']).rolling(window=window_size).mean()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(metrics['episode_rewards']))),
                y=metrics['episode_rewards'],
                mode='lines',
                name='Raw Rewards',
                opacity=0.3
            ))
            fig.add_trace(go.Scatter(
                x=list(range(len(moving_avg))),
                y=moving_avg,
                mode='lines',
                name=f'Moving Average ({window_size})',
                line=dict(width=3)
            ))
            
            fig.update_layout(
                title="Learning Curve with Moving Average",
                xaxis_title="Episode",
                yaxis_title="Reward",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics
    st.subheader("📊 Performance Metrics")
    
    if metrics['episode_rewards']:
        rewards = np.array(metrics['episode_rewards'])
        
        # Calculate performance metrics
        metrics_data = {
            'Metric': [
                'Total Episodes',
                'Mean Reward',
                'Std Reward',
                'Min Reward',
                'Max Reward',
                'Final Reward',
                'Improvement (%)',
                'Convergence Episode'
            ],
            'Value': [
                len(rewards),
                f"{np.mean(rewards):.2f}",
                f"{np.std(rewards):.2f}",
                f"{np.min(rewards):.2f}",
                f"{np.max(rewards):.2f}",
                f"{rewards[-1]:.2f}",
                f"{((rewards[-1] - rewards[0]) / abs(rewards[0]) * 100):.1f}",
                f"{np.argmax(rewards)}"
            ]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)
    
    # Distribution analysis
    st.subheader("📊 Reward Distribution")
    
    if metrics['episode_rewards']:
        fig = px.histogram(
            x=metrics['episode_rewards'],
            title="Reward Distribution",
            labels={'x': 'Reward', 'y': 'Frequency'},
            nbins=30
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


def configuration_tab():
    """Configuration tab content."""
    st.header("⚙️ Configuration Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📁 Load Configuration")
        
        uploaded_file = st.file_uploader(
            "Upload Configuration File",
            type=['yaml', 'yml', 'json'],
            help="Upload a YAML or JSON configuration file"
        )
        
        if uploaded_file:
            try:
                if uploaded_file.name.endswith('.json'):
                    config = json.load(uploaded_file)
                else:
                    config = yaml.safe_load(uploaded_file)
                
                st.success("✅ Configuration loaded successfully!")
                st.json(config)
                
                if st.button("Apply Configuration"):
                    st.session_state['loaded_config'] = config
                    st.success("✅ Configuration applied!")
                    
            except Exception as e:
                st.error(f"❌ Failed to load configuration: {str(e)}")
    
    with col2:
        st.subheader("💾 Save Configuration")
        
        if st.button("Generate Default Configuration"):
            config = create_default_config()
            st.session_state['current_config'] = config
            st.json(config)
        
        if 'current_config' in st.session_state:
            config = st.session_state['current_config']
            
            # Download buttons
            config_yaml = yaml.dump(config, default_flow_style=False)
            config_json = json.dumps(config, indent=2)
            
            st.download_button(
                label="📥 Download YAML",
                data=config_yaml,
                file_name="config.yaml",
                mime="text/yaml"
            )
            
            st.download_button(
                label="📥 Download JSON",
                data=config_json,
                file_name="config.json",
                mime="application/json"
            )
    
    # Configuration templates
    st.subheader("📋 Configuration Templates")
    
    template_type = st.selectbox(
        "Select Template",
        ["Default", "PPO Healthcare", "DQN Healthcare", "SAC Continuous"]
    )
    
    if template_type == "Default":
        template_config = create_default_config()
    elif template_type == "PPO Healthcare":
        template_config = {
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
            }
        }
    elif template_type == "DQN Healthcare":
        template_config = {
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
                'type': 'dqn',
                'policy': 'MlpPolicy',
                'learning_rate': 1e-3,
                'buffer_size': 10000,
                'batch_size': 32,
                'gamma': 0.99,
                'exploration_fraction': 0.1,
                'exploration_initial_eps': 1.0,
                'exploration_final_eps': 0.05
            },
            'training': {
                'total_timesteps': 100000,
                'eval_freq': 10000,
                'save_freq': 50000
            }
        }
    else:  # SAC Continuous
        template_config = {
            'seed': 42,
            'environment': {
                'type': 'continuous_healthcare',
                'params': {
                    'max_episode_steps': 50
                }
            },
            'agent': {
                'type': 'sac',
                'policy': 'MlpPolicy',
                'learning_rate': 3e-4,
                'buffer_size': 100000,
                'batch_size': 256,
                'gamma': 0.99,
                'tau': 0.005,
                'ent_coef': 'auto'
            },
            'training': {
                'total_timesteps': 100000,
                'eval_freq': 10000,
                'save_freq': 50000
            }
        }
    
    st.json(template_config)
    
    if st.button("Use This Template"):
        st.session_state['current_config'] = template_config
        st.success("✅ Template applied!")


if __name__ == "__main__":
    main()
