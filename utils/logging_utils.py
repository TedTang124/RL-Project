from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from environment.connect4 import Connect4Env
from agents.q_learning_agent import QLearningAgent


@dataclass
class EvalResult:
    wins: int
    draws: int
    losses: int

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def play_vs_random(
    agent: QLearningAgent,
    n_games: int = 200,
    seed: int | None = None
) -> EvalResult:
    """
    Evaluate a greedy (epsilon=0) Q-learning agent as player 1
    against a random player 2.
    """
    if seed is not None:
        random.seed(seed + 9999)
        np.random.seed(seed + 9999)

    env = Connect4Env()
    wins = draws = losses = 0

    for _ in range(n_games):
        env.reset()
        done = False
        info = {"winner": 0}

        while not done:
            if env.current_player == 1:
                action = agent.predict(env.board, current_player=1)
                if action is None:
                    done = True
                    break
            else:
                legal = env.available_actions()
                action = random.choice(legal) if legal else None
                if action is None:
                    done = True
                    break

            _, _, done, info = env.step(action)

        winner = info.get("winner", 0)
        if winner == 1:
            wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1

    return EvalResult(wins=wins, draws=draws, losses=losses)


def train(
    episodes: int,
    alpha: float,
    gamma: float,
    epsilon_start: float,
    epsilon_end: float,
    decay_episodes: int,
    eval_every: int,
    eval_games: int,
    seed: int | None,
) -> Tuple[QLearningAgent, Dict[int, float]]:
    """
    Train player 1 using tabular Q-learning against a random player 2.
    Uses delayed updates to correctly handle the two-player perspective.

    Returns:
        trained agent and a dictionary {episode: win_rate}.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    env = Connect4Env()
    agent = QLearningAgent(alpha=alpha, gamma=gamma, seed=seed)

    win_rates: Dict[int, float] = {}

    for ep in range(1, episodes + 1):
        # Linear epsilon decay
        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * ep / decay_episodes
        )

        env.reset()
        done = False
        info = {"winner": 0}

        prev_board_p1 = None
        prev_action_canonical_p1 = None

        while not done:
            if env.current_player == 1:
                legal = env.available_actions()
                board_now = env.board.copy()

                # Delayed update of previous step
                if prev_board_p1 is not None:
                    s_prev = agent.state_key(prev_board_p1, 1)
                    s_now = agent.state_key(board_now, 1)

                    max_q_next = (
                        max(
                            agent.get_q(
                                s_now,
                                agent._canonical_action(board_now, a)
                            )
                            for a in legal
                        )
                        if legal else 0.0
                    )

                    target = gamma * max_q_next
                    agent.update_q(
                        s_prev,
                        prev_action_canonical_p1,
                        target
                    )

                action = agent.select_action(
                    board_now,
                    1,
                    epsilon,
                    legal
                )

                prev_board_p1 = board_now
                prev_action_canonical_p1 = agent._canonical_action(
                    board_now,
                    action
                )

                _, reward, done, info = env.step(action)

                if done:
                    winner = info.get("winner", 0)
                    final_r = (
                        1.0 if winner == 1
                        else 0.0 if winner == 0
                        else -1.0
                    )

                    s = agent.state_key(board_now, 1)
                    agent.update_q(
                        s,
                        prev_action_canonical_p1,
                        final_r
                    )

            else:
                legal = env.available_actions()
                action = random.choice(legal)
                _, _, done, info = env.step(action)

                if done and prev_board_p1 is not None:
                    winner = info.get("winner", 0)
                    final_r = (
                        -1.0 if winner == -1
                        else 0.0 if winner == 0
                        else 1.0
                    )

                    s = agent.state_key(prev_board_p1, 1)
                    agent.update_q(
                        s,
                        prev_action_canonical_p1,
                        final_r
                    )
                    prev_board_p1 = None

        # Periodic evaluation
        if eval_every > 0 and (ep % eval_every == 0 or ep == 1):
            res = play_vs_random(
                agent,
                n_games=eval_games,
                seed=seed
            )

            win_rates[ep] = res.win_rate

            print(
                f"[ep {ep:>7}/{episodes}] "
                f"epsilon={epsilon:.4f} "
                f"eval: W/D/L={res.wins}/{res.draws}/{res.losses} "
                f"win_rate={res.win_rate:.3f} "
                f"Q_size={len(agent.q)}"
            )

    return agent, win_rates


def save_winrate_csv(
    path: str,
    win_rates: Dict[int, float]
) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "win_rate"])
        for ep in sorted(win_rates.keys()):
            writer.writerow([ep, f"{win_rates[ep]:.4f}"])


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--episodes", type=int, default=500000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)

    parser.add_argument("--epsilon_start", type=float, default=1.0)
    parser.add_argument("--epsilon_end", type=float, default=0.01)
    parser.add_argument("--decay_episodes", type=int, default=400000)

    parser.add_argument("--eval_every", type=int, default=10000)
    parser.add_argument("--eval_games", type=int, default=200)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--weights_out", type=str, default="weights/q_table.pkl")
    parser.add_argument("--log_out", type=str, default="logs/qlearn_winrate.csv")

    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.weights_out))
    ensure_dir(os.path.dirname(args.log_out))

    agent, win_rates = train(
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        decay_episodes=args.decay_episodes,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        seed=args.seed,
    )

    agent.save(args.weights_out)
    save_winrate_csv(args.log_out, win_rates)

    print(f"\nQ-table saved to {args.weights_out}")
    print(f"Training curve saved to {args.log_out}")


if __name__ == "__main__":
    main()
