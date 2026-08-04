"""
------------------------------------------------------------
Reinforcement Learning Laboratory
Experiment 1: Exploring Reinforcement Learning Environments
Environment: CartPole-v1
------------------------------------------------------------

Tasks:
1. Verify Gymnasium installation.
2. Create and initialize CartPole-v1.
3. Explore observation and action spaces.
4. Execute a random agent.
5. Record the episode as a GIF.
------------------------------------------------------------
"""

import os
import gymnasium as gym
import numpy as np
import matplotlib
import imageio

# ==========================================================
# TASK 1 : Environment Setup
# ==========================================================

print("=" * 70)
print("TASK 1 : Environment Setup")
print("=" * 70)

print(f"Gymnasium Version : {gym.__version__}")
print(f"NumPy Version     : {np.__version__}")
print(f"Matplotlib Version: {matplotlib.__version__}")

# ==========================================================
# TASK 2 : Create and Initialize Environment
# ==========================================================

print("\n" + "=" * 70)
print("TASK 2 : Create and Initialize CartPole-v1")
print("=" * 70)

# Create the environment
env = gym.make("CartPole-v1", render_mode="rgb_array")

# Reset environment
observation, info = env.reset()

print("\nInitial Observation:")
print(observation)

print("\nEnvironment Information:")
print(info)

# ==========================================================
# TASK 3 : Observation and Action Space
# ==========================================================

print("\n" + "=" * 70)
print("TASK 3 : Observation and Action Space")
print("=" * 70)

print("\nObservation Space:")
print(env.observation_space)

print("\nAction Space:")
print(env.action_space)

print("\nObservation Space Type:")
print(type(env.observation_space))

print("\nNumber of Possible Actions:")
print(env.action_space.n)

print("\nMeaning of Observation Values")
print("-" * 40)
print("Observation[0] : Cart Position")
print("Observation[1] : Cart Velocity")
print("Observation[2] : Pole Angle")
print("Observation[3] : Pole Angular Velocity")

print("\nAvailable Actions")
print("-" * 40)
print("0 : Move Left")
print("1 : Move Right")

# ==========================================================
# TASK 4 : Execute Random Agent
# ==========================================================

print("\n" + "=" * 70)
print("TASK 4 : Execute Random Agent")
print("=" * 70)

frames = []

terminated = False
truncated = False

step = 0
total_reward = 0

while not (terminated or truncated):

    # Save current frame
    frames.append(env.render())

    # Random action
    action = env.action_space.sample()

    # Execute action
    observation, reward, terminated, truncated, info = env.step(action)

    step += 1
    total_reward += reward

    # Extract observation values
    cart_position = observation[0]
    cart_velocity = observation[1]
    pole_angle = observation[2]
    pole_angular_velocity = observation[3]

    action_name = "LEFT" if action == 0 else "RIGHT"

    print("\n" + "=" * 70)
    print(f"Step {step}")
    print("=" * 70)

    print(f"Action Taken : {action_name}")

    print("\nCurrent State")
    print("-" * 70)
    print(f"Cart Position         : {cart_position:.4f}")
    print(f"Cart Velocity         : {cart_velocity:.4f}")
    print(f"Pole Angle            : {pole_angle:.4f}")
    print(f"Pole Angular Velocity : {pole_angular_velocity:.4f}")

    print("\nInterpretation")
    print("-" * 70)

    # Cart Position
    if cart_position > 0:
        print(f"• Cart is {abs(cart_position):.2f} units to the RIGHT of the center.")
    elif cart_position < 0:
        print(f"• Cart is {abs(cart_position):.2f} units to the LEFT of the center.")
    else:
        print("• Cart is exactly at the center.")

    # Cart Velocity
    if cart_velocity > 0:
        print("• Cart is moving toward the RIGHT.")
    elif cart_velocity < 0:
        print("• Cart is moving toward the LEFT.")
    else:
        print("• Cart is stationary.")

    # Pole Angle
    if pole_angle > 0:
        print("• Pole is leaning toward the RIGHT.")
    elif pole_angle < 0:
        print("• Pole is leaning toward the LEFT.")
    else:
        print("• Pole is perfectly vertical.")

    # Pole Angular Velocity
    if pole_angular_velocity > 0:
        print("• Pole is rotating toward the RIGHT.")
    elif pole_angular_velocity < 0:
        print("• Pole is rotating toward the LEFT.")
    else:
        print("• Pole is not rotating.")

    print("\nReward Information")
    print("-" * 70)
    print(f"Reward      : {reward}")
    print(f"Terminated  : {terminated}")
    print(f"Truncated   : {truncated}")

# ==========================================================
# Episode Summary
# ==========================================================

print("\n" + "=" * 70)
print("Episode Finished")
print("=" * 70)

print(f"Total Steps       : {step}")
print(f"Cumulative Reward : {total_reward}")

print("\nEpisode Analysis")
print("-" * 70)
print("• The agent selected actions randomly.")
print("• It did not learn from previous actions.")
print("• Therefore, it could not balance the pole for long.")
print("• The episode ended when the pole fell or the cart moved out of bounds.")

# ==========================================================
# Save GIF
# ==========================================================

os.makedirs("outputs", exist_ok=True)

gif_path = "outputs/cartpole_random_agent.gif"

imageio.mimsave(gif_path, frames, fps=20)

print(f"\nGIF saved successfully at:\n{gif_path}")

# Close environment
env.close()