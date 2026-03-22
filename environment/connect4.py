import numpy as np


class Connect4Env:
    """
    4x4 Tic-Tac-Toe style environment.

    State:
        4x4 board with values:
            0  -> empty
            1  -> Player 1 (X)
           -1  -> Player 2 (O)

    Win condition:
        4 in a row (row, column, main diagonal, or anti-diagonal).
    """

    def __init__(self):
        self.size = 4
        self.board = np.zeros((self.size, self.size), dtype=int)
        self.current_player = 1

    def reset(self) -> tuple:
        """
        Reset the environment to the initial state.
        Player 1 always starts.

        Returns:
            Flattened board state as a tuple.
        """
        self.board[:] = 0
        self.current_player = 1
        return self.get_state()

    def get_state(self) -> tuple:
        """
        Return the current board state as a flattened tuple.
        """
        return tuple(self.board.flatten())

    def available_actions(self) -> list:
        """
        Return a list of available actions (empty positions).

        Each action is represented as (row, col).
        """
        positions = np.argwhere(self.board == 0)
        return [tuple(p) for p in positions]

    def step(self, action: tuple) -> tuple:
        """
        Execute an action.

        Args:
            action: (row, col)

        Returns:
            next_state: flattened board
            reward: float
            done: bool
            info: dict with {"winner": 1 / -1 / 0}
        """
        r, c = action
        assert self.board[r, c] == 0, "Illegal move"

        player = self.current_player
        self.board[r, c] = player

        done, winner = self.check_terminal()

        if done:
            if winner == player:
                reward = 1.0      # Current player wins
            elif winner == 0:
                reward = 0.0      # Draw
            else:
                reward = -1.0     # Current player loses (should not normally occur)
        else:
            reward = 0.0          # No intermediate rewards (important design choice)

        if not done:
            self.current_player *= -1  # Switch player

        return self.get_state(), reward, done, {"winner": winner}

    def check_terminal(self) -> tuple[bool, int]:
        """
        Check whether the game has ended.

        Returns:
            done: True if game is over
            winner:
                1  -> Player 1 wins
               -1  -> Player 2 wins
                0  -> Draw or ongoing
        """
        b = self.board
        size = self.size

        lines = []

        # Rows and columns
        for i in range(size):
            lines.append(b[i, :])
            lines.append(b[:, i])

        # Diagonals
        lines.append(np.diag(b))
        lines.append(np.diag(np.fliplr(b)))

        for line in lines:
            s = np.sum(line)
            if s == 4:
                return True, 1
            if s == -4:
                return True, -1

        # Check draw (no empty cells left)
        if not (b == 0).any():
            return True, 0

        return False, 0

    def get_all_lines(self) -> list:
        """
        Return all lines (rows, columns, diagonals).
        Useful for debugging or feature extraction.
        """
        b = self.board
        size = self.size
        lines = []

        for i in range(size):
            lines.append(b[i, :])
            lines.append(b[:, i])

        lines.append(np.diag(b))
        lines.append(np.diag(np.fliplr(b)))

        return lines

    def set_state(self, board_flat: list, current_player: int) -> None:
        """
        Set the environment state manually.

        Args:
            board_flat: flattened board (length 16)
            current_player: 1 or -1
        """
        self.board = np.array(board_flat).reshape(self.size, self.size)
        self.current_player = current_player
