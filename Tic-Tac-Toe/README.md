# Reinforcement Learning Tic-Tac-Toe Assignment

This project implements a model-free Reinforcement Learning agent for Tic-Tac-Toe using Temporal Difference (TD) Value Iteration and an $\epsilon$-greedy exploration policy, inspired by [Hong Jing's RL Demo](https://jinglescode.github.io/reinforcement-learning-tic-tac-toe/).

## Task 1: RL Component Identification

| RL Component | Description in Tic-Tac-Toe |
| :--- | :--- |
| **Agent** | Two self-playing computer agents (Agent X and Agent O). |
| **Environment** | The 3x3 game board grid and move rules. |
| **State Representation** | Tuple of 9 grid values representing board layout at turn $t$. |
| **Action Space** | Selecting an available empty grid position (0 to 8). |
| **Reward Function** | +1.0 for winning, 0.0 for losing, +0.5 for a draw. |
| **Learning Approach** | Model-Free Temporal Difference (TD) learning with $\epsilon$-greedy exploration. |

## Task 2: Training Episode Trends

| Episodes | Strategy & Behavioral Observations |
| :--- | :--- |
| **100** | High loss rate; unverified state values result in random moves. |
| **500** | Basic defense; blocks immediate opponent line-of-three threats. |
| **1,000** | Tactical stability; learns optimal center and corner opening moves. |
| **5,000** | High win/draw rates; avoids tactical blunders and sets up multi-step forks. |
| **10,000** | Converged value function; consistently forces draws or punishes suboptimal plays. |

## Conclusion
As training episodes increase from 100 to 10,000, the value table converges toward the true probability distribution of winning states, transforming the agent from a random explorer into an optimal Tic-Tac-Toe player.