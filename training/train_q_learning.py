"""
Q-Learning trainer with:
  - Correct delayed update for two-player games (fixes next-state perspective issue)
  - Canonical (symmetry-reduced) Q-table
  - Linear epsilon schedule
  - Curriculum: random → self-play
"""
from __future__ import annotations

import argparse
import csv
import os
import random

import numpy as np

from agents.val_iter_agent import ValueIterationAgent
from environment.connect4 import Connect4Env
from agents.q_learning_agent import QLearningAgent


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_vs_random(agent: QLearningAgent, n_games: int = 200,
                       seed: int | None = None) -> tuple[int, int, int]:
    if seed is not None:
        random.seed(seed + 9999)  # Use a different seed to avoid training conflict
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
                    break
            else:
                legal = env.available_actions()
                action = random.choice(legal) if legal else None
                if action is None:
                    break
            _, _, done, info = env.step(action)

        w = info.get("winner", 0)
        if w == 1:
            wins += 1
        elif w == 0:
            draws += 1
        else:
            losses += 1

    return wins, draws, losses


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon_start", type=float, default=1.0)
    parser.add_argument("--epsilon_end", type=float, default=0.01)
    parser.add_argument("--decay_episodes", type=int, default=400000,
                        help="Number of episodes over which epsilon decays linearly")
    parser.add_argument("--selfplay_start", type=float, default=0.6,
                        help="Fraction of total episodes after which self-play begins (0~1)")
    parser.add_argument("--eval_every", type=int, default=10000)
    parser.add_argument("--eval_games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights_out", type=str, default="weights/q_table.pkl")
    parser.add_argument("--log_out", type=str, default="logs/qlearn_winrate.csv")
    parser.add_argument("--opponent", choices=["random", "vi", "curriculum"],
                        default="curriculum",
                        help="Training opponent: random / vi / curriculum (random first, then self-play)")
    parser.add_argument("--vi_weights", type=str, default="weights/vi_agent.pkl")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load VI agent if needed
    vi_agent = None
    if args.opponent == "vi":
        print(f"Loading VI Agent: {args.vi_weights}")
        vi_agent = ValueIterationAgent.load(args.vi_weights)
        print(f"VI Agent loaded successfully! Number of states: {len(vi_agent.state_to_id)}")

    env = Connect4Env()
    agent = QLearningAgent(alpha=args.alpha, gamma=args.gamma, seed=args.seed)

    ensure_dir(os.path.dirname(args.weights_out))
    ensure_dir(os.path.dirname(args.log_out))

    selfplay_ep = int(args.episodes * args.selfplay_start)

    print(f"Starting Q-Learning training (opponent strategy: {args.opponent})")
    print(f"  episodes={args.episodes}, alpha={args.alpha}, gamma={args.gamma}")
    print(f"  epsilon: {args.epsilon_start} → {args.epsilon_end} (linear over {args.decay_episodes} episodes)")
    if args.opponent == "curriculum":
        print(f"  Curriculum: first {selfplay_ep} episodes vs random, then self-play")
    print()

    with open(args.log_out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "epsilon", "wins", "draws", "losses", "win_rate",
                         "q_size", "opponent_type"])

        for ep in range(1, args.episodes + 1):
            # --- Linear epsilon decay ---
            epsilon = max(
                args.epsilon_end,
                args.epsilon_start - (args.epsilon_start - args.epsilon_end)
                * ep / args.decay_episodes
            )

            # --- Determine opponent type for this episode ---
            if args.opponent == "curriculum":
                use_selfplay = (ep > selfplay_ep)
            elif args.opponent == "random":
                use_selfplay = False
            else:  # vi
                use_selfplay = False

            env.reset()
            done = False
            info = {"winner": 0}

            # Delayed update mechanism:
            # We store player1's previous (board, action),
            # and only update when player1 moves again,
            # ensuring next-state is evaluated from player1's perspective.
            prev_board_p1 = None
            prev_action_canonical_p1 = None

            while not done:
                if env.current_player == 1:
                    # === Player 1 (learning agent) ===
                    legal = env.available_actions()
                    board_now = env.board.copy()

                    # Update previous Q if exists
                    if prev_board_p1 is not None:
                        s_prev = agent.state_key(prev_board_p1, 1)
                        s_now = agent.state_key(board_now, 1)

                        max_q_next = max(
                            agent.get_q(s_now, agent._canonical_action(board_now, a))
                            for a in legal
                        ) if legal else 0.0

                        target = args.gamma * max_q_next
                        agent.update_q(s_prev, prev_action_canonical_p1, target)

                    # Select action
                    action = agent.select_action(board_now, 1, epsilon, legal)
                    prev_board_p1 = board_now
                    prev_action_canonical_p1 = agent._canonical_action(board_now, action)

                    # Execute
                    _, reward, done, info = env.step(action)

                    if done:
                        winner = info.get("winner", 0)
                        if winner == 1:
                            final_r = 1.0
                        elif winner == 0:
                            final_r = 0.0
                        else:
                            final_r = -1.0

                        s = agent.state_key(board_now, 1)
                        a_can = agent._canonical_action(board_now, action)
                        agent.update_q(s, a_can, final_r)

                else:
                    # === Player 2 (opponent) ===
                    legal = env.available_actions()

                    if args.opponent == "vi" and vi_agent is not None:
                        action = vi_agent.predict(env.board, current_player=-1)
                    elif use_selfplay:
                        sp_eps = max(0.1, epsilon * 2)
                        action = agent.select_action(env.board, -1, sp_eps, legal)
                    else:
                        action = random.choice(legal) if legal else None

                    if action is None:
                        break

                    _, _, done, info = env.step(action)

                    if done and prev_board_p1 is not None:
                        winner = info.get("winner", 0)
                        if winner == -1:
                            final_r = -1.0
                        elif winner == 0:
                            final_r = 0.0
                        else:
                            final_r = 1.0

                        s = agent.state_key(prev_board_p1, 1)
                        agent.update_q(s, prev_action_canonical_p1, final_r)
                        prev_board_p1 = None

            # --- Periodic evaluation ---
            if ep == 1 or (args.eval_every > 0 and ep % args.eval_every == 0):
                wins, draws, losses = evaluate_vs_random(
                    agent, n_games=args.eval_games, seed=args.seed)

                wr = wins / max(1, wins + draws + losses)
                opp_type = "selfplay" if use_selfplay else args.opponent

                print(
                    f"[ep {ep:>7}/{args.episodes}] eps={epsilon:.4f} "
                    f"W/D/L={wins}/{draws}/{losses} wr={wr:.3f} "
                    f"Q_size={len(agent.q)} opp={opp_type}"
                )

                writer.writerow([ep, f"{epsilon:.6f}", wins, draws, losses,
                                 f"{wr:.4f}", len(agent.q), opp_type])
                f.flush()

    agent.save(args.weights_out)
    print(f"\nSaved Q-table to: {args.weights_out}")
    print(f"Saved log to: {args.log_out}")


if __name__ == "__main__":
    main()
