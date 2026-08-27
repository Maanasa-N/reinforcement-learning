# Lab 3 – GridWorld: Policy Evaluation and Value Iteration

## Objective

This laboratory formulates a GridWorld environment as a Reinforcement
Learning problem, implements **Policy Evaluation** and **Value
Iteration**, and compares different policies.

The implementation uses a deterministic 2×3 GridWorld:

``` text
S1  S2  S3
S4  S5  G
```

- `S1`–`S5` are non-terminal states.
- `G` is the terminal/goal state.
- Discount factor: `γ = 0.9`
- Convergence threshold: `θ = 0.0001`

------------------------------------------------------------------------

# Task 1: Formulating the GridWorld Environment

| RL Component          | Description                                                                                                           |
|-----------------------|-----------------------------------------------------------------------------------------------------------------------|
| **States**            | `S1, S2, S3, S4, S5` are non-terminal states and `G` is the terminal/goal state. Each state represents one grid cell. |
| **Actions**           | `Up`, `Down`, `Left`, `Right`                                                                                         |
| **Reward Structure**  | `-1` for every step from a non-terminal state; `0` when the agent enters `G`.                                         |
| **Terminal State(s)** | `G`, the bottom-right cell. The episode ends on arrival.                                                              |
| **Goal of the Agent** | Reach `G` using as few steps as possible, maximizing cumulative discounted reward.                                    |

Moving into a wall leaves the agent in the same state.

------------------------------------------------------------------------

# Task 2: Policy Evaluation

## Policy Used

The fixed policy evaluated is:

- Move `Right` while the agent is not in the rightmost column.
- Once in the rightmost column, move `Down`.

Policy Evaluation computes the state-value function for this **fixed
policy**. It does not change the policy.

For this deterministic environment, the Bellman expectation backup is:

``` text
V(s) ← R(s, π(s)) + γ V(s')
```

## Iteration Results

| Iteration | Maximum Change (Δ) | Convergence Status |
|----------:|-------------------:|--------------------|
|         1 |             1.0000 | Not converged      |
|         2 |             0.9000 | Not converged      |
|         3 |             0.0000 | Converged          |
|         4 |             0.0000 | Converged          |
|         5 |             0.0000 | Converged          |

The values converge by iteration 3. The later zero-change rows are
retained to match the five-row table requested in the lab.

### Final State Values

| State | Value |
|-------|------:|
| S1    | -1.90 |
| S2    | -1.00 |
| S3    |  0.00 |
| S4    | -1.00 |
| S5    |  0.00 |

For example:

``` text
S1 → S2 → S3 → G
```

Therefore:

``` text
V(S1) = -1 + 0.9(-1) = -1.90
V(S2) = -1 + 0.9(0)  = -1.00
```

------------------------------------------------------------------------

# Task 3: Value Iteration and Optimal Policy Generation

Value Iteration uses the Bellman Optimality backup:

``` text
V*(s) = max_a [ R(s,a) + γ V*(s') ]
```

Because the environment is deterministic, the transition-probability sum
reduces to the value of the single resulting state.

Unlike Policy Evaluation, Value Iteration considers **all available
actions** and chooses the action with the highest value.

## Optimal Policy

| State | Optimal Action | State Value |
|-------|----------------|------------:|
| S1    | Down           |       -1.90 |
| S2    | Down           |       -1.00 |
| S3    | Down           |        0.00 |
| S4    | Right          |       -1.00 |
| S5    | Right          |        0.00 |

Value Iteration converged in **3 sweeps** with `θ = 0.0001`.

### Optimal Path from S1

``` text
S1 → S4 → S5 → G
```

This requires 3 actions.

------------------------------------------------------------------------

# Task 4: Optimal Path Analysis

The policies were executed starting from `S1`.

| Policy Type      | Path Length | Total Reward | Goal Reached |
|------------------|------------:|-------------:|--------------|
| Random Policy    |          17 |        -16.0 | Yes          |
| Evaluated Policy |           3 |         -2.0 | Yes          |
| Optimal Policy   |           3 |         -2.0 | Yes          |

## Paths

### Random Policy

``` text
S1 → S1 → S1 → S1 → S4 → S4 → S4 → S1 → S1 → S2
→ S2 → S2 → S2 → S5 → S5 → S2 → S5 → G
```

The recorded random run eventually reaches the goal but takes 17 steps.

### Evaluated Policy

``` text
S1 → S2 → S3 → G
```

Path length: **3 steps**

Total reward:

``` text
-1 + (-1) + 0 = -2
```

### Optimal Policy

``` text
S1 → S4 → S5 → G
```

Path length: **3 steps**

Total reward:

``` text
-1 + (-1) + 0 = -2
```

The evaluated and optimal policies therefore tie for the shortest path
from `S1`, although they use different shortest routes.

------------------------------------------------------------------------

# Analysis Questions

## 1. What is a state in GridWorld?

A state is one cell of the grid and represents the agent’s current
position. In this lab the states are `S1`–`S5` and the terminal state
`G`.

## 2. What actions can the agent perform?

The agent can perform four deterministic actions:

``` text
Up, Down, Left, Right
```

Attempting to move outside the grid leaves the agent in its current
cell.

## 3. What is the purpose of Policy Evaluation?

Policy Evaluation computes the **state-value function `Vπ(s)` for a
given fixed policy `π`**. It answers how good each state is when the
specified policy is followed. The policy itself is not changed.

## 4. How does Value Iteration differ from Policy Evaluation?

Policy Evaluation backs up the value of the one action prescribed by a
fixed policy.

Value Iteration considers all available actions at every state, takes
the maximum action value, and therefore converges toward the optimal
value function `V*` and optimal policy `π*`.

In short:

``` text
Policy Evaluation → evaluate a fixed policy
Value Iteration   → find the best policy
```

## 5. What is the Bellman Optimality Equation?

The general Bellman Optimality Equation is:

``` text
V*(s) = max_a [ R(s,a) + γ Σ P(s'|s,a)V*(s') ]
```

For this deterministic GridWorld:

``` text
V*(s) = max_a [ R(s,a) + γV*(s') ]
```

It states that the optimal value of a state is obtained by selecting the
action with the maximum immediate reward plus discounted value of the
resulting state.

## 6. Which policy reached the goal using the fewest steps?

The **Evaluated Policy and Optimal Policy both reached `G` in 3 steps**
from `S1`.

The Random Policy took 17 steps in the recorded run.

Therefore:

``` text
Evaluated Policy = 3 steps
Optimal Policy   = 3 steps
Random Policy    = 17 steps
```

## 7. Why is the optimal policy superior to a random policy?

The optimal policy is obtained by maximizing the value of the available
actions. It therefore selects actions that lead efficiently toward the
goal.

The random policy has no knowledge of which action is better. It can
move into walls, move away from the goal, or revisit states.

In the recorded experiment:

``` text
Random Policy  → 17 steps, reward = -16
Optimal Policy → 3 steps,  reward = -2
```

Thus the optimal policy is much more efficient in this environment.

## 8. How would obstacles affect the optimal path?

Obstacles would restrict the available state transitions. The optimal
policy would then have to route around the obstacles.

Consequently:

- The shortest path could become longer.
- Some actions could become unavailable.
- The optimal action at some states could change.
- The value of states may become more negative because additional steps
  may be required.

Value Iteration would still select the best feasible route according to
the modified transition structure.

------------------------------------------------------------------------

# Implementation Details

The main implementation is in `gridworld_core.py`.

### Environment

The code defines:

- Grid layout and state coordinates
- Available actions
- Action movement directions
- Step and goal rewards
- Discount factor
- Convergence threshold
- Deterministic state transitions

### Policy Evaluation

`policy_evaluation()` repeatedly applies:

``` python
new_value = reward + gamma * V[next_state]
```

and stops when the maximum change `Δ` becomes smaller than `θ` (when
convergence stopping is enabled).

### Value Iteration

`value_iteration()` evaluates every action and applies:

``` python
best = max(action_values)
```

It then derives the greedy optimal policy from the converged value
function.

### Policy Execution

`run_policy()` executes a policy from a starting state and records:

- path
- step count
- total reward
- whether the goal was reached

------------------------------------------------------------------------

# Repository Structure

``` text
Lab3_GridWorld/
│
├── gridworld_core.py
├── Lab3_GridWorld.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

- **`gridworld_core.py`** – GridWorld environment, policies, Policy
  Evaluation, Value Iteration, and policy rollout.
- **`Lab3_GridWorld.ipynb`** – Notebook containing the laboratory
  execution/results.
- **`README.md`** – Explanation, results, observations, and answers to
  all Lab 3 analysis questions.
- **`requirements.txt`** – Packages required to run the notebook.
- **`.gitignore`** – Files/folders that should not be tracked by Git.

------------------------------------------------------------------------

# Conclusion

This laboratory demonstrates the difference between evaluating a known
policy and finding an optimal policy.

**Policy Evaluation** answers:

> How good is this fixed policy?

It repeatedly applies the Bellman expectation backup until the values
converge.

**Value Iteration** answers:

> What is the best possible policy?

It considers all available actions and applies the Bellman optimality
backup to obtain the optimal value function and policy.

For this 2×3 GridWorld, Value Iteration converged in 3 sweeps. Starting
from `S1`, the Evaluated Policy and Optimal Policy both reached the goal
in 3 steps, while the recorded Random Policy required 17 steps. This
demonstrates why value-based planning is more efficient than undirected
random action selection when the environment dynamics are known.
