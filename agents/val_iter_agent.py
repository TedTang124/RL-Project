# agents/value_iteration_agent.py

import pickle
import sys

import numpy as np

from environment.connect4 import Connect4Env


class ValueIterationAgent:
    def __init__(
        self,
        gamma=0.99,
        theta=1e-4,
        max_states=None,
        max_iterations=10000,
        progress_interval=100,
        agent_player=1,
    ):
        """
        Value iteration for the 4x4 game against a random opponent.

        Values are measured from the perspective of `agent_player`.
        On the agent's turns we take the maximizing action, and on the
        opponent's turns we back up the average return over legal moves.
        """
        self.gamma = gamma
        self.theta = theta
        self.env = Connect4Env()

        self.max_states = max_states
        self.max_iterations = max_iterations
        self.progress_interval = progress_interval
        self.agent_player = int(agent_player)

        self.state_to_id = {}
        self.id_to_state = {}
        self._transition_cache = {}
        self._hit_state_cap = False

        start_board = tuple(self.env.reset())
        start_player = self.env.current_player

        self.state_to_id[(start_board, start_player)] = 0
        self.id_to_state[0] = (start_board, start_player)

        self.V = [0.0]

        self._run_value_iteration()

    def save(self, path):
        """Persist only the data needed for prediction."""
        states = [None] * len(self.state_to_id)
        for key, sid in self.state_to_id.items():
            states[sid] = key

        payload = {
            "version": 2,
            "gamma": self.gamma,
            "theta": self.theta,
            "max_states": self.max_states,
            "max_iterations": self.max_iterations,
            "progress_interval": self.progress_interval,
            "agent_player": self.agent_player,
            "states": states,
            "V": np.asarray(self.V, dtype=float),
        }

        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        """Load a VI agent from the lightweight format or older pickles."""
        # Older pickles may reference NumPy internals by their historical module path.
        sys.modules.setdefault("numpy._core", np.core)

        with open(path, "rb") as f:
            payload = pickle.load(f)

        if isinstance(payload, cls):
            agent = payload
            if not hasattr(agent, "env") or agent.env is None:
                agent.env = Connect4Env()
            if not hasattr(agent, "_transition_cache") or agent._transition_cache is None:
                agent._transition_cache = {}
            if not hasattr(agent, "_hit_state_cap"):
                agent._hit_state_cap = False
            if not hasattr(agent, "agent_player"):
                agent.agent_player = 1
            return agent

        if not isinstance(payload, dict) or payload.get("version") != 2:
            raise ValueError("Unsupported VI weights format")

        agent = cls.__new__(cls)
        agent.gamma = payload["gamma"]
        agent.theta = payload["theta"]
        agent.max_states = payload["max_states"]
        agent.max_iterations = payload["max_iterations"]
        agent.progress_interval = payload["progress_interval"]
        agent.agent_player = int(payload.get("agent_player", 1))
        agent.env = Connect4Env()
        agent._transition_cache = {}
        agent._hit_state_cap = False

        states = payload["states"]
        agent.id_to_state = {sid: key for sid, key in enumerate(states)}
        agent.state_to_id = {key: sid for sid, key in enumerate(states)}
        agent.V = np.asarray(payload["V"], dtype=float)

        return agent

    def _append_value(self, value):
        """Append a new state value whether V is still a list or already an array."""
        if isinstance(self.V, np.ndarray):
            self.V = np.append(self.V, value)
        else:
            self.V.append(value)

    def _state_id(self, board_flat, current_player, create_if_missing=False):
        """Return the integer ID for a state, creating it if allowed."""
        key = (tuple(board_flat), int(current_player))

        if key in self.state_to_id:
            return self.state_to_id[key]

        if create_if_missing and (
            self.max_states is None or len(self.state_to_id) < self.max_states
        ):
            sid = len(self.state_to_id)
            self.state_to_id[key] = sid
            self.id_to_state[sid] = key
            self._append_value(0.0)
            return sid

        if create_if_missing:
            self._hit_state_cap = True

        return None

    @staticmethod
    def _infer_current_player(board):
        """Infer whose turn it is from piece counts."""
        x_count = np.sum(board == 1)
        o_count = np.sum(board == -1)
        return 1 if x_count == o_count else -1

    @staticmethod
    def _terminal_value(winner, perspective_player):
        """Return terminal utility from the given player's perspective."""
        if winner == perspective_player:
            return 1.0
        if winner == 0:
            return 0.0
        return -1.0

    def _get_transition(self, board_flat, curr_player, action):
        """Return and cache the deterministic outcome for a state-action pair."""
        state_key = (tuple(board_flat), int(curr_player))
        action_key = tuple(action)
        cached_state = self._transition_cache.setdefault(state_key, {})

        if action_key in cached_state:
            return cached_state[action_key]

        old_board = self.env.board.copy()
        old_player = self.env.current_player

        try:
            self.env.set_state(board_flat, curr_player)
            _, _, done, info = self.env.step(action)
            winner = info["winner"]

            if done:
                outcome = ("terminal", self._terminal_value(winner, self.agent_player))
            else:
                outcome = (
                    "next_state",
                    tuple(self.env.board.flatten()),
                    int(self.env.current_player),
                )
        finally:
            self.env.board = old_board
            self.env.current_player = old_player

        cached_state[action_key] = outcome
        return outcome

    def _action_return(self, board_flat, action, curr_player, create_states, value_table):
        """Evaluate one action from the current state's perspective."""
        outcome = self._get_transition(board_flat, curr_player, action)

        if outcome[0] == "terminal":
            return outcome[1]

        _, next_flat, next_player = outcome
        next_sid = self._state_id(
            next_flat,
            next_player,
            create_if_missing=create_states,
        )

        if next_sid is None:
            # If exploration is capped, unknown states fall back to a neutral value.
            return 0.0

        if next_sid >= len(value_table):
            # Newly discovered states use their previous-sweep initialization.
            return 0.0

        return self.gamma * value_table[next_sid]

    def _state_value(self, board_flat, curr_player, create_states, value_table):
        """Compute the backed-up value for one state."""
        self.env.set_state(board_flat, curr_player)
        done, winner = self.env.check_terminal()

        if done:
            return self._terminal_value(winner, self.agent_player)

        legal_actions = self.env.available_actions()
        if not legal_actions:
            return 0.0

        action_returns = [
            self._action_return(
                board_flat,
                action,
                curr_player,
                create_states,
                value_table,
            )
            for action in legal_actions
        ]

        if curr_player == self.agent_player:
            return max(action_returns)

        return float(np.mean(action_returns))

    def _run_value_iteration(self):
        """Perform repeated Bellman backups until convergence or a hard limit."""
        sweep = 0
        converged = False

        while sweep < self.max_iterations:
            sweep += 1
            delta = 0.0
            self._hit_state_cap = False
            n_states = len(self.id_to_state)
            discovered_before = len(self.state_to_id)
            previous_values = np.array(self.V[:n_states], dtype=float)

            for sid in range(n_states):
                board_flat, curr_player = self.id_to_state[sid]
                v_old = self.V[sid]
                v_new = self._state_value(
                    board_flat,
                    curr_player,
                    create_states=True,
                    value_table=previous_values,
                )
                self.V[sid] = v_new
                delta = max(delta, abs(v_old - v_new))

            if sweep % self.progress_interval == 0:
                print(
                    f"VI sweep {sweep}, "
                    f"known states={len(self.state_to_id)}, "
                    f"delta={delta:.6f}"
                )

            discovered_after = len(self.state_to_id)
            if (
                delta < self.theta
                and discovered_after == discovered_before
                and not self._hit_state_cap
            ):
                print(
                    f"Converged after {sweep} sweeps; "
                    f"states={len(self.state_to_id)}"
                )
                converged = True
                break

        if not converged:
            print(
                f"Stopped after {self.max_iterations} sweeps; "
                f"states={len(self.state_to_id)}"
            )

        self.V = np.array(self.V, dtype=float)

    def predict(self, board_state, current_player=None):
        """Return the greedy action for the configured agent player."""
        board = np.array(board_state, dtype=int)
        curr_player = (
            int(current_player)
            if current_player is not None
            else self._infer_current_player(board)
        )

        if curr_player != self.agent_player:
            raise ValueError(
                f"ValueIterationAgent is trained for player {self.agent_player}, "
                f"but received predict() for player {curr_player}."
            )

        self.env.set_state(tuple(board.flatten()), curr_player)

        legal_actions = self.env.available_actions()
        if not legal_actions:
            return None

        best_action = None
        best_return = -np.inf

        for action in legal_actions:
            ret = self._action_return(
                tuple(board.flatten()),
                action,
                curr_player,
                create_states=(self.max_states is None),
                value_table=self.V,
            )
            if ret > best_return:
                best_return = ret
                best_action = action

        return best_action
