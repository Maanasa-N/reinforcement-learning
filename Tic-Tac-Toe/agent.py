import random

class RLAgent:
    def __init__(self, player_id, lr=0.5, epsilon=0.05):
        self.player_id = player_id
        self.lr = lr
        self.epsilon = epsilon
        self.values = {}          # State-value lookup table V(s)
        self.state_history = []

    def get_value(self, state):
        if state not in self.values:
            self.values[state] = 0.5  # Default state probability
        return self.values[state]

    def choose_action(self, env):
        avail_actions = env.get_available_actions()
        if not avail_actions:
            return None

        # Epsilon-Greedy Policy: Explore
        if random.random() < self.epsilon:
            return random.choice(avail_actions)

        # Exploit: Choose action leading to state with maximum value
        best_action = avail_actions[0]
        best_val = -float('inf')

        for action in avail_actions:
            env.board[action] = self.player_id
            next_state = env.get_state()
            val = self.get_value(next_state)
            env.board[action] = 0  # Undo move

            if val > best_val:
                best_val = val
                best_action = action

        return best_action

    def add_state(self, state):
        self.state_history.append(state)

    def feed_reward(self, reward):
        # Value Iteration Update: Backpropagate through game history
        target = reward
        for state in reversed(self.state_history):
            current_val = self.get_value(state)
            self.values[state] = current_val + self.lr * (target - current_val)
            target = self.values[state]
        self.state_history.clear()