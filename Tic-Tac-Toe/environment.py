import numpy as np

class TicTacToeEnv:
    def __init__(self):
        self.board = np.zeros(9, dtype=int)  # 0: Empty, 1: X, -1: O

    def reset(self):
        self.board = np.zeros(9, dtype=int)
        return self.get_state()

    def get_state(self):
        return tuple(self.board)

    def get_available_actions(self):
        return [i for i, cell in enumerate(self.board) if cell == 0]

    def make_move(self, action, player):
        if self.board[action] == 0:
            self.board[action] = player
            return True
        return False

    def check_winner(self):
        win_patterns = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]              # Diagonals
        ]
        for p in win_patterns:
            s = self.board[p[0]] + self.board[p[1]] + self.board[p[2]]
            if s == 3:
                return 1   # Agent X Wins
            if s == -3:
                return -1  # Agent O Wins
        if 0 not in self.board:
            return 0      # Draw
        return None       # Ongoing