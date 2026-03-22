from __future__ import annotations

import random
import numpy as np
from environment.connect4 import Connect4Env


def evaluate_agents(agent1, agent2, n_games: int = 100, seed: int | None = None) -> dict:
    """
    Let agent1 (Player 1, X) play against agent2 (Player 2, O)
    for n_games matches.

    Both agents must implement:
        predict(board, current_player)

    Returns:
        Dictionary containing win/draw/loss statistics.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    env = Connect4Env()
    wins = draws = losses = 0

    for _ in range(n_games):
        env.reset()
        done = False
        info = {"winner": 0}

        while not done:
            if env.current_player == 1:
                action = agent1.predict(env.board, current_player=1)
            else:
                action = agent2.predict(env.board, current_player=-1)

            if action is None:
                break

            _, _, done, info = env.step(action)

        winner = info.get("winner", 0)
        if winner == 1:
            wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / n_games,
        "draw_rate": draws / n_games,
        "loss_rate": losses / n_games,
    }


def evaluate_vs_random(agent, n_games: int = 100, seed: int | None = None) -> dict:
    """
    Evaluate an agent (Player 1, X) against a random opponent (Player 2, O).

    Returns:
        Win/draw/loss statistics.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    env = Connect4Env()
    wins = draws = losses = 0

    for _ in range(n_games):
        env.reset()
        done = False
        info = {"winner": 0}

        while not done:
            if env.current_player == 1:
                action = agent.predict(env.board, current_player=1)
            else:
                legal = env.available_actions()
                action = random.choice(legal) if legal else None

            if action is None:
                break

            _, _, done, info = env.step(action)

        winner = info.get("winner", 0)
        if winner == 1:
            wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / n_games,
        "draw_rate": draws / n_games,
        "loss_rate": losses / n_games,
    }


def evaluate_vs_random_as_both(agent, n_games: int = 100, seed: int | None = None) -> dict:
    """
    Evaluate the agent as both Player 1 and Player 2
    against a random opponent.

    Runs n_games for each role.

    Returns:
        {
            "as_p1": {...},
            "as_p2": {...}
        }
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    env = Connect4Env()
    results = {"as_p1": {}, "as_p2": {}}

    for role in [1, -1]:
        wins = draws = losses = 0

        for _ in range(n_games):
            env.reset()
            done = False
            info = {"winner": 0}

            while not done:
                if env.current_player == role:
                    action = agent.predict(env.board, current_player=role)
                else:
                    legal = env.available_actions()
                    action = random.choice(legal) if legal else None

                if action is None:
                    break

                _, _, done, info = env.step(action)

            winner = info.get("winner", 0)
            if winner == role:
                wins += 1
            elif winner == 0:
                draws += 1
            else:
                losses += 1

        key = "as_p1" if role == 1 else "as_p2"

        results[key] = {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": wins / n_games,
            "draw_rate": draws / n_games,
            "loss_rate": losses / n_games,
        }

    return results


def print_results(results: dict, label: str = "") -> None:
    """
    Print evaluation results in a readable format.
    """
    if label:
        print(f"\n===== {label} =====")

    if "as_p1" in results:
        p1 = results["as_p1"]
        p2 = results["as_p2"]

        print(
            f"As Player 1 (X): "
            f"W/D/L = {p1['wins']}/{p1['draws']}/{p1['losses']} "
            f"Win Rate = {p1['win_rate']:.1%}"
        )

        print(
            f"As Player 2 (O): "
            f"W/D/L = {p2['wins']}/{p2['draws']}/{p2['losses']} "
            f"Win Rate = {p2['win_rate']:.1%}"
        )
    else:
        print(
            f"W/D/L = {results['wins']}/{results['draws']}/{results['losses']} "
            f"Win Rate = {results['win_rate']:.1%}"
        )
