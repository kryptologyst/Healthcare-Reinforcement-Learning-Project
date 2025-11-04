# Healthcare Reinforcement Learning Project

A comprehensive reinforcement learning framework for healthcare decision-making applications. This project provides state-of-the-art RL algorithms, customizable healthcare environments, and interactive visualization tools.

## Features

- **Modern RL Algorithms**: PPO, SAC, TD3, DQN, A2C, and custom implementations
- **Healthcare Environments**: Discrete and continuous treatment decision simulations
- **Interactive UI**: Streamlit dashboard for training, visualization, and testing
- **Comprehensive Logging**: TensorBoard and Weights & Biases integration
- **Configuration Management**: YAML-based configuration system
- **Unit Tests**: Comprehensive test coverage for all components
- **Type Safety**: Full type hints and PEP8 compliance

## Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/kryptologyst/Healthcare-Reinforcement-Learning-Project.git
cd Healthcare-Reinforcement-Learning-Project
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the Streamlit UI**:
```bash
streamlit run src/ui/streamlit_app.py
```

### Basic Usage

#### Training with Default Configuration
```python
from src.training.trainer import HealthcareTrainer, create_default_config

# Create default configuration
config = create_default_config()

# Initialize trainer
trainer = HealthcareTrainer(config=config, log_dir="logs")

# Create environment and agent
env = trainer.create_environment(config['environment'])
agent = trainer.create_agent(config['agent'], env)

# Train agent
metrics = trainer.train_sb3_agent(agent, config['training'])

# Plot results
trainer.plot_training_results()
```

#### Using Custom Configuration
```python
from src.training.trainer import HealthcareTrainer, load_config

# Load configuration from file
config = load_config("config/ppo_healthcare.yaml")

# Train with custom config
trainer = HealthcareTrainer(config=config)
# ... rest of training code
```

## 📁 Project Structure

```
0271_RL_for_healthcare_decision_making/
├── src/
│   ├── agents/                 # RL agent implementations
│   │   └── modern_agents.py   # Modern RL agents (Q-learning, DQN, Policy Gradient)
│   ├── envs/                  # Environment implementations
│   │   └── healthcare.py      # Healthcare environments
│   ├── training/              # Training utilities
│   │   └── trainer.py         # Main training framework
│   ├── ui/                    # User interface
│   │   └── streamlit_app.py  # Streamlit dashboard
│   └── utils/                 # Utility functions
├── config/                    # Configuration files
│   ├── default.yaml          # Default configuration
│   ├── ppo_healthcare.yaml   # PPO-specific config
│   └── sac_continuous.yaml   # SAC continuous config
├── tests/                     # Unit tests
│   └── test_healthcare_rl.py # Comprehensive test suite
├── notebooks/                 # Jupyter notebooks for analysis
├── logs/                      # Training logs and outputs
├── models/                    # Saved model checkpoints
├── requirements.txt           # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## Healthcare Environments

### Discrete Healthcare Environment
- **States**: Patient health levels (0=critical, 4=healthy)
- **Actions**: Treatment decisions (0=no treatment, 1=treat)
- **Rewards**: Health improvement minus treatment costs
- **Termination**: Reaching healthy or critical states

### Continuous Healthcare Environment
- **States**: Continuous health metrics + treatment resistance + recovery potential
- **Actions**: Treatment intensity (0.0 to 1.0)
- **Rewards**: Health improvement minus treatment costs
- **Termination**: Reaching target health levels

## Available Agents

### Stable-Baselines3 Agents
- **PPO**: Proximal Policy Optimization (recommended for discrete actions)
- **SAC**: Soft Actor-Critic (recommended for continuous actions)
- **TD3**: Twin Delayed Deep Deterministic Policy Gradient
- **DQN**: Deep Q-Network with Double DQN and Dueling architecture
- **A2C**: Advantage Actor-Critic

### Custom Agents
- **Modern Q-Learning**: Enhanced Q-learning with experience replay
- **Policy Gradient**: REINFORCE algorithm implementation

## Configuration

The project uses YAML configuration files for easy customization:

```yaml
# Example configuration
seed: 42
environment:
  type: healthcare
  params:
    max_episode_steps: 50
    treatment_success_prob: 0.8
    deterioration_prob: 0.5
    treatment_cost: 2.0

agent:
  type: ppo
  learning_rate: 3e-4
  gamma: 0.99
  # ... other agent parameters

training:
  total_timesteps: 100000
  eval_freq: 10000
  save_freq: 50000

logging:
  use_wandb: false
  use_tensorboard: true
```

## Visualization and Monitoring

### Streamlit Dashboard
Launch the interactive dashboard:
```bash
streamlit run src/ui/streamlit_app.py
```

Features:
- **Training Tab**: Configure and run training sessions
- **Visualization Tab**: Plot learning curves and metrics
- **Testing Tab**: Test trained agents
- **Analysis Tab**: Performance analysis and statistics
- **Configuration Tab**: Manage configuration files

### TensorBoard Integration
Monitor training progress:
```bash
tensorboard --logdir logs/
```

### Weights & Biases Integration
Enable W&B logging in configuration:
```yaml
logging:
  use_wandb: true
```

## Testing

Run the comprehensive test suite:
```bash
pytest tests/ -v
```

Test coverage includes:
- Environment functionality
- Agent implementations
- Training utilities
- Configuration management
- Integration tests

## Training Examples

### Example 1: PPO Training
```python
from src.training.trainer import HealthcareTrainer, load_config

# Load PPO configuration
config = load_config("config/ppo_healthcare.yaml")

# Initialize trainer
trainer = HealthcareTrainer(config=config, log_dir="logs/ppo_training")

# Create environment and agent
env = trainer.create_environment(config['environment'])
agent = trainer.create_agent(config['agent'], env)

# Train agent
metrics = trainer.train_sb3_agent(agent, config['training'])

# Save results
trainer.plot_training_results()
trainer.save_config()
```

### Example 2: Custom Agent Training
```python
from src.training.trainer import HealthcareTrainer, create_default_config

# Create configuration for custom agent
config = create_default_config()
config['agent']['type'] = 'q_learning'
config['training'] = {
    'episodes': 1000,
    'max_steps': 1000,
    'eval_freq': 100
}

# Train custom agent
trainer = HealthcareTrainer(config=config)
env = trainer.create_environment(config['environment'])
agent = trainer.create_agent(config['agent'], env)

metrics = trainer.train_custom_agent(agent, env, config['training'])
```

## 🔧 Advanced Usage

### Custom Environment
```python
import gymnasium as gym
from gymnasium import spaces

class CustomHealthcareEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(5)
        # ... implement your environment
    
    def reset(self, seed=None, options=None):
        # ... reset logic
        return observation, info
    
    def step(self, action):
        # ... step logic
        return observation, reward, terminated, truncated, info
```

### Custom Agent
```python
from src.agents.modern_agents import BaseAgent

class CustomAgent(BaseAgent):
    def __init__(self, state_dim, action_dim, **kwargs):
        super().__init__(state_dim, action_dim)
        # ... initialize your agent
    
    def select_action(self, state, training=True):
        # ... action selection logic
        return action
    
    def update(self, experience):
        # ... update logic
        return update_info
    
    def save(self, filepath):
        # ... save logic
    
    def load(self, filepath):
        # ... load logic
```

## API Reference

### HealthcareEnvironment
- `reset(seed=None, options=None)`: Reset environment
- `step(action)`: Execute action and return next state
- `render()`: Render environment state
- `close()`: Close environment

### HealthcareTrainer
- `create_environment(config)`: Create environment from config
- `create_agent(config, env)`: Create agent from config
- `train_sb3_agent(agent, config)`: Train stable-baselines3 agent
- `train_custom_agent(agent, env, config)`: Train custom agent
- `plot_training_results()`: Plot training metrics
- `save_config()`: Save training configuration

### Agents
- `select_action(state, training=True)`: Select action for given state
- `update(experience)`: Update agent with experience
- `save(filepath)`: Save agent state
- `load(filepath)`: Load agent state

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **CUDA Issues**: If using GPU, ensure PyTorch CUDA is properly installed
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Memory Issues**: Reduce batch size or buffer size in configuration

4. **Training Not Converging**: Try adjusting learning rate or exploration parameters

### Debug Mode
Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for RL algorithms
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) for environment interface
- [Streamlit](https://streamlit.io/) for interactive UI
- [PyTorch](https://pytorch.org/) for deep learning framework

## Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Check the documentation
- Review the test cases for usage examples


# Healthcare-Reinforcement-Learning-Project
