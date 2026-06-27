# Autonomous Snake Optimization via Deep Q-Networks (DQN)

A self-learning Reinforcement Learning agent built from scratch using Python, PyTorch, and Pygame. The agent learns to navigate the classic Snake game environment, avoid self-collision/walls, and maximize its score using Deep Q-Learning optimization patterns.

## 🚀 Visual Demo
![Snake AI Training Progress](snake_training.gif)

## 🧠 Core Architecture & Workflow
The system completely decouples the environment physics from the model training loops across three specialized layers:
- **`game.py` (The Environment):** Handles custom rendering grids, directional vector physics, and returns reward matrices mapping to real-time events (+10 for food, -10 for collision).
- **`model.py` (The Neural Network):** Implements a linear `PyTorch` Feed-Forward Neural Network taking an 11-dimensional state space vector and outputting 3 driving action mappings.
- **`agent.py` (The Orchestrator):** Manages experience replay memory limits (`100,000` states), handles batch optimizations (`1000` items), and implements Epsilon-Greedy decay strategy for balance between exploration and exploitation.

## 🛠️ Tech Stack & Requirements
- **Core Language:** Python 3.11+
- **Deep Learning Framework:** PyTorch
- **Visual Grid Engine:** Pygame
- **Scientific Computing:** NumPy
- **Graphic Analytics Backend:** Matplotlib (Optimized via `QtAgg`)

## 💻 Local Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RodwanRamzi/snake-ai-reinforcement-learning
   cd snake-ai-reinforcement-learning
   ```

2. **Establish and activate a localized environment pipeline:**
   ```bash
   python -m venv .venv
   # For Windows PowerShell/CMD:
   .venv\Scripts\activate
   # For Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install exact dependency matrices:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute the autonomous loop:**
   ```bash
   python agent.py
   ```

## 📈 System Metrics
The training visualization updates dynamically on program termination. It plots the performance variance across training games vs. historical moving averages.
