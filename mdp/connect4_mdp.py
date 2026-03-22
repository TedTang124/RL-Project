# mdp/connect4_mdp.py
import numpy as np
from collections import deque
from environment.connect4 import Connect4Env

def generate_all_states():
    """
    Enumerate all reachable (board, current_player) states via BFS from the empty board.
    Returns:
      state_to_id: dict[(board_flat_tuple, current_player) -> int]
      id_to_state: dict[int -> (board_flat_tuple, current_player)]
    """
    env = Connect4Env()
    start_board = tuple(env.reset())  # flattened
    start_player = env.current_player

    state_to_id = {}
    id_to_state = {}
    queue = deque()
    queue.append((start_board, start_player))

    while queue:
        board_flat, curr_player = queue.popleft()
        key = (board_flat, curr_player)
        if key in state_to_id:
            continue

        sid = len(state_to_id)
        state_to_id[key] = sid
        id_to_state[sid] = key

        # check if terminal; if so, no outgoing edges
        env.set_state(board_flat, curr_player)
        done, _ = env.check_terminal()
        if done:
            continue

        for action in env.available_actions():
            old_board = env.board.copy()
            old_player = env.current_player

            _, _, done2, _ = env.step(action)
            new_flat = tuple(env.board.flatten())
            new_player = env.current_player

            env.board = old_board
            env.current_player = old_player

            new_key = (new_flat, new_player)
            if new_key not in state_to_id:
                queue.append(new_key)

    return state_to_id, id_to_state

def is_terminal(board_flat, current_player):
    env = Connect4Env()
    env.set_state(board_flat, current_player)
    done, winner = env.check_terminal()
    return done, winner
