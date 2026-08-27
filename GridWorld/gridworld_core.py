"""
Lab 3 - GridWorld: Policy Evaluation and Value Iteration
Core logic module. Imported by the notebook and by the report-generation
script so that the notebook and the Word report always show the SAME
numbers (nothing is hand-typed into the report).

Grid layout (2 rows x 3 columns):

    S1  S2  S3
    S4  S5  G

  - S1..S5 are the 5 non-terminal states asked for in the lab sheet.
  - G is the single terminal/goal state.
"""

import random

# ---------------------------------------------------------------------------
# 1. Environment definition
# ---------------------------------------------------------------------------

# Row-major layout of the grid. 'G' is the goal / terminal state.
GRID_LAYOUT = [
    ["S1", "S2", "S3"],
    ["S4", "S5", "G"],
]

N_ROWS = len(GRID_LAYOUT)
N_COLS = len(GRID_LAYOUT[0])

# Build lookups between state name <-> (row, col) coordinates.
STATE_TO_POS = {}
for r in range(N_ROWS):
    for c in range(N_COLS):
        STATE_TO_POS[GRID_LAYOUT[r][c]] = (r, c)
POS_TO_STATE = {pos: name for name, pos in STATE_TO_POS.items()}

ALL_STATES = list(STATE_TO_POS.keys())
NON_TERMINAL_STATES = [s for s in ALL_STATES if s != "G"]
TERMINAL_STATES = ["G"]

ACTIONS = ["Up", "Down", "Left", "Right"]

# (row_delta, col_delta) for each action.
ACTION_DELTA = {
    "Up": (-1, 0),
    "Down": (1, 0),
    "Left": (0, -1),
    "Right": (0, 1),
}

STEP_REWARD = -1      # cost of taking any step (encourages the shortest path)
GOAL_REWARD = 0        # reward received the instant the agent lands on G
GAMMA = 0.9             # discount factor
THETA = 1e-4            # convergence threshold for policy evaluation / value iteration


def next_state(state, action):
    """
    Deterministic transition function.
    Moving into a wall leaves the agent in the same state (bumps off the wall).
    Returns (next_state_name, reward).
    """
    if state in TERMINAL_STATES:
        return state, 0.0  # terminal state is absorbing

    r, c = STATE_TO_POS[state]
    dr, dc = ACTION_DELTA[action]
    nr, nc = r + dr, c + dc

    if 0 <= nr < N_ROWS and 0 <= nc < N_COLS:
        ns = POS_TO_STATE[(nr, nc)]
    else:
        ns = state  # blocked by wall, stay put

    reward = GOAL_REWARD if ns == "G" else STEP_REWARD
    return ns, reward


# ---------------------------------------------------------------------------
# 2. Policies
# ---------------------------------------------------------------------------

def random_policy_action(state, rng):
    """Random Policy: pick uniformly among the 4 actions, regardless of state."""
    return rng.choice(ACTIONS)


def fixed_evaluated_policy(state):
    """
    A deliberately simple, fixed policy to run Policy Evaluation on:
    always try to move Right; once at the rightmost column, move Down.
    This is a reasonable but NOT necessarily optimal policy -- a good
    contrast case for Task 2 (Policy Evaluation) vs Task 3 (Value Iteration).
    """
    r, c = STATE_TO_POS[state]
    if c < N_COLS - 1:
        return "Right"
    return "Down"


# ---------------------------------------------------------------------------
# 3. Policy Evaluation (Task 2)
# ---------------------------------------------------------------------------

def policy_evaluation(policy_fn, gamma=GAMMA, theta=THETA, max_iterations=100,
                       stop_on_convergence=True):
    """
    Iterative Policy Evaluation for a deterministic policy `policy_fn`.

    Bellman expectation backup (deterministic environment, so no sum over
    stochastic transitions is needed):
        V(s) <- R(s, pi(s)) + gamma * V(s')

    `stop_on_convergence=False` keeps looping (with delta pinned at 0 once
    the fixed point is reached) purely so the report table can show a fixed
    number of rows even for a tiny gridworld that converges in a couple of
    iterations.

    Returns:
        V           : dict state -> converged value
        history     : list of dicts, one per iteration, with the value table
                      and delta (max change) at that iteration
    """
    V = {s: 0.0 for s in ALL_STATES}
    history = []

    for it in range(1, max_iterations + 1):
        delta = 0.0
        new_V = V.copy()
        for s in NON_TERMINAL_STATES:
            a = policy_fn(s)
            ns, r = next_state(s, a)
            new_value = r + gamma * V[ns]
            delta = max(delta, abs(new_value - V[s]))
            new_V[s] = new_value
        V = new_V
        history.append({
            "iteration": it,
            "V": V.copy(),
            "delta": delta,
            "converged": delta < theta,
        })
        if delta < theta and stop_on_convergence:
            break

    return V, history


# ---------------------------------------------------------------------------
# 4. Value Iteration (Task 3)
# ---------------------------------------------------------------------------

def value_iteration(gamma=GAMMA, theta=THETA, max_iterations=1000):
    """
    Value Iteration using the Bellman OPTIMALITY backup:
        V*(s) <- max_a [ R(s, a) + gamma * V*(s') ]

    Once V* converges, the optimal (greedy) policy is derived by picking,
    for each state, the action that attains that max.

    Returns:
        V_star      : dict state -> optimal value
        policy_star : dict state -> best action
        history     : list of dicts, one per iteration (delta, converged)
    """
    V = {s: 0.0 for s in ALL_STATES}
    history = []

    for it in range(1, max_iterations + 1):
        delta = 0.0
        new_V = V.copy()
        for s in NON_TERMINAL_STATES:
            action_values = []
            for a in ACTIONS:
                ns, r = next_state(s, a)
                action_values.append(r + gamma * V[ns])
            best = max(action_values)
            delta = max(delta, abs(best - V[s]))
            new_V[s] = best
        V = new_V
        history.append({"iteration": it, "delta": delta, "converged": delta < theta})
        if delta < theta:
            break

    # Derive the greedy optimal policy from V*
    policy_star = {}
    for s in NON_TERMINAL_STATES:
        best_action, best_value = None, float("-inf")
        for a in ACTIONS:
            ns, r = next_state(s, a)
            val = r + gamma * V[ns]
            if val > best_value:
                best_value, best_action = val, a
        policy_star[s] = best_action

    return V, policy_star, history


# ---------------------------------------------------------------------------
# 5. Path rollout / policy execution (Task 4)
# ---------------------------------------------------------------------------

def run_policy(policy_fn, start_state="S1", max_steps=50, rng=None):
    """
    Roll out a policy from `start_state` until it reaches the terminal
    state G or `max_steps` is exceeded.

    `policy_fn` may take (state) or (state, rng) -- rng is only passed for
    the random policy.

    Returns a dict with the path, step count, total reward, and whether the
    goal was reached.
    """
    state = start_state
    path = [state]
    total_reward = 0.0
    steps = 0
    goal_reached = False

    for _ in range(max_steps):
        if state == "G":
            goal_reached = True
            break
        if rng is not None:
            action = policy_fn(state, rng)
        else:
            action = policy_fn(state)
        ns, r = next_state(state, action)
        total_reward += r
        steps += 1
        state = ns
        path.append(state)
        if state == "G":
            goal_reached = True
            break

    return {
        "path": path,
        "steps": steps,
        "total_reward": total_reward,
        "goal_reached": goal_reached,
    }


if __name__ == "__main__":
    # Quick smoke test when run directly.
    V_eval, eval_hist = policy_evaluation(fixed_evaluated_policy)
    print("Policy Evaluation converged in", len(eval_hist), "iterations")
    print("V (evaluated policy):", V_eval)

    V_star, pi_star, vi_hist = value_iteration()
    print("Value Iteration converged in", len(vi_hist), "iterations")
    print("V*:", V_star)
    print("pi*:", pi_star)

    rng = random.Random(42)
    print("Random policy run:", run_policy(lambda s, r=rng: random_policy_action(s, r), rng=rng))
    print("Evaluated policy run:", run_policy(fixed_evaluated_policy))
    print("Optimal policy run:", run_policy(lambda s: pi_star[s]))
