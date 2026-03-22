from __future__ import annotations

import pickle
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


Action = Tuple[int, int]          # (row, col)
BoardLike = np.ndarray            # expected shape (4, 4) with values in {0, 1, -1}
StateKey = Tuple[Tuple[int, ...], int]  # (board_flat_tuple, current_player)



# Symmetry utilities:
# A 4×4 board has 8 equivalent transformations
# (4 rotations × 2 reflections).
# Using canonical states reduces the Q-table size by ~8×.

def _board_symmetries(board_flat: Tuple[int, ...], size: int = 4):
    """Yield all 8 symmetric board tuples and their transform metadata."""
    b = np.array(board_flat, dtype=int).reshape(size, size)
    for k in range(4):
        rotated = np.rot90(b, k)
        yield tuple(rotated.flatten().tolist()), k, False
        yield tuple(np.fliplr(rotated).flatten().tolist()), k, True


def canonical_state(board_flat: Tuple[int, ...], current_player: int,
                    size: int = 4) -> Tuple[Tuple[int, ...], int]:
    # Return the lexicographically smallest equivalent board as the canonical key.
    best = board_flat
    for sym, _, _ in _board_symmetries(board_flat, size):
        if sym < best:
            best = sym
    return (best, current_player)


def _apply_transform(r: int, c: int, k: int, flip: bool, size: int = 4):
    # Apply rotation k and optional horizontal flip to a coordinate.
    for _ in range(k):
        r, c = c, size - 1 - r
    if flip:
        c = size - 1 - c
    return r, c


def canonical_action(board_flat: Tuple[int, ...], action: Action,
                     size: int = 4) -> Action:
    # Transform an action into canonical board coordinates.
    best_board = board_flat
    best_k, best_flip = 0, False
    for sym, k, flip in _board_symmetries(board_flat, size):
        if sym < best_board:
            best_board = sym
            best_k, best_flip = k, flip
    return _apply_transform(action[0], action[1], best_k, best_flip, size)


# Q-Learning Agent

@dataclass
class QLearningAgent:
    alpha: float = 0.1
    gamma: float = 0.95
    q: Dict[Tuple[StateKey, Action], float] = field(default_factory=dict)
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

    #State / action helpers 

    @staticmethod
    def state_key(board: BoardLike, current_player: int) -> StateKey:
        """Return symmetry-reduced canonical state key."""
        board_arr = np.asarray(board, dtype=int)
        flat = tuple(board_arr.flatten().tolist())
        return canonical_state(flat, int(current_player))

    @staticmethod
    def legal_actions_from_board(board: BoardLike) -> List[Action]:
        """Return all empty board positions."""
        board_arr = np.asarray(board)
        positions = np.argwhere(board_arr == 0)
        return [tuple(map(int, p)) for p in positions]

    def _canonical_action(self, board: BoardLike, action: Action) -> Action:
        # Map an action to canonical board coordinates.
        flat = tuple(np.asarray(board, dtype=int).flatten().tolist())
        return canonical_action(flat, action)

    def get_q(self, s: StateKey, a: Action) -> float:
        # Return Q-value for (state, action).
        return self.q.get((s, a), 0.0)

    def set_q(self, s: StateKey, a: Action, value: float) -> None:
        # Set Q-value for (state, action).
        self.q[(s, a)] = float(value)

    def best_action(self, board: BoardLike, current_player: int,
                    legal_actions: List[Action]) -> Optional[Action]:
        # Return the greedy action (with random tie-breaking).
        if not legal_actions:
            return None

        s = self.state_key(board, current_player)
        qs = [self.get_q(s, self._canonical_action(board, a))
              for a in legal_actions]
        max_q = max(qs)
        best = [a for a, qv in zip(legal_actions, qs) if qv == max_q]
        return random.choice(best)

    # Policy

    def select_action(
        self,
        board: BoardLike,
        current_player: int,
        epsilon: float,
        legal_actions: Optional[List[Action]] = None,
    ) -> Optional[Action]:
        # Epsilon-greedy action selection.
        if legal_actions is None:
            legal_actions = self.legal_actions_from_board(board)
        if not legal_actions:
            return None
        if random.random() < float(epsilon):
            return random.choice(legal_actions)
        return self.best_action(board, current_player, legal_actions)

    def predict(self, board_state: BoardLike, current_player: int = 1) -> Optional[Action]:
        """Greedy policy for evaluation or deployment."""
        legal = self.legal_actions_from_board(board_state)
        return self.best_action(board_state, current_player, legal)

    # Learning (low-level update)

    def update_q(self, s: StateKey, a: Action, target: float) -> float:
        """
        Perform a single Q-value update.
        Returns the temporal-difference (TD) error.
        """
        q_old = self.get_q(s, a)
        td_error = target - q_old
        self.set_q(s, a, q_old + self.alpha * td_error)
        return td_error

    # Persistence

    def save(self, path: str) -> None:
        """Save the agent to disk."""
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "q": self.q,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        """Load agent from disk."""
        with open(path, "rb") as f:
            payload = pickle.load(f)
        agent = cls(alpha=payload.get("alpha", 0.1),
                    gamma=payload.get("gamma", 0.95))
        agent.q = payload.get("q", {})
        return agent
