# Reinforcement Learning Lab – Experiment 1

## Title
Exploring Reinforcement Learning Environments using Gymnasium

## Objective

The objective of this experiment is to understand the basics of Reinforcement Learning by interacting with the CartPole-v1 environment using the Gymnasium library. A random agent is used to explore the environment and observe its behavior.

---

## Tasks Performed

### Task 1 – Environment Setup
- Installed Gymnasium, NumPy, Matplotlib, ImageIO, and Pygame.
- Verified the Gymnasium installation.

### Task 2 – Create and Initialize Environment
- Created the CartPole-v1 environment.
- Reset the environment.
- Displayed the initial observation and environment information.

### Task 3 – Observation and Action Spaces
- Displayed the observation space.
- Displayed the action space.
- Displayed the observation space type.
- Displayed the total number of possible actions.

### Task 4 – Execute a Random Agent
- Selected random actions at every step.
- Executed one complete episode.
- Displayed:
  - Step number
  - Selected action
  - Observation
  - Reward
  - Episode status
- Recorded the episode as a GIF.

---

## Observation Space

The CartPole environment returns four observation values:

| Observation | Description |
|-------------|-------------|
| Cart Position | Position of the cart on the track |
| Cart Velocity | Speed of the cart |
| Pole Angle | Angle of the pole from the vertical position |
| Pole Angular Velocity | Speed at which the pole rotates |

---

## Action Space

| Action | Meaning |
|---------|---------|
| 0 | Move Left |
| 1 | Move Right |

---

## Output

The program generates:

- Terminal output showing each step
- Episode summary
- `outputs/cartpole_random_agent.gif`

---

## Technologies Used

- Python
- Gymnasium
- NumPy
- Matplotlib
- ImageIO
- Pygame

---

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

---

## Learning Outcome

After completing this experiment, the following concepts were understood:

- Reinforcement Learning environment
- Observation space
- Action space
- Episode execution
- Rewards
- Environment termination
- Random agent behavior in CartPole

---
## CartPole-v1 Environment Visualization

The animation below shows one complete episode of the **CartPole-v1** environment controlled by a **random agent**. At each time step, the agent randomly selects either **Move Left (0)** or **Move Right (1)**. Since the agent does not learn from previous actions, it is unable to consistently balance the pole, causing the episode to terminate after a limited number of steps.

![CartPole Random Agent](outputs/cartpole_random_agent.gif)
