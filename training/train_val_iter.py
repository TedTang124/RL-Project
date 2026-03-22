from __future__ import annotations

import argparse
import os

from agents.val_iter_agent import ValueIterationAgent
from training.evaluation import evaluate_vs_random, print_results


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--theta", type=float, default=1e-4)
    parser.add_argument("--max_states", type=int, default=800000)
    parser.add_argument("--max_iterations", type=int, default=12)
    parser.add_argument("--eval_games", type=int, default=200)
    parser.add_argument("--agent_player", type=int, choices=[1, -1], default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights_out", type=str, default="weights/vi_agent.pkl")
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.weights_out))

    print("=" * 50)
    print("Starting Value Iteration training...")
    print(f"Parameters: gamma={args.gamma}, theta={args.theta}, "
          f"max_states={args.max_states}, max_iterations={args.max_iterations}")
    print("=" * 50)

    # Train Value Iteration Agent
    agent = ValueIterationAgent(
        gamma=args.gamma,
        theta=args.theta,
        max_states=args.max_states,
        max_iterations=args.max_iterations,
        progress_interval=10,
        agent_player=args.agent_player,
    )

    # Save agent to file
    agent.save(args.weights_out)
    print(f"\n✅ VI Agent saved to: {args.weights_out}")

    # Evaluation
    print("\nStarting evaluation...")
    results = evaluate_vs_random(agent, n_games=args.eval_games, seed=args.seed)
    print_results(results, label="VI Agent vs Random Opponent")


if __name__ == "__main__":
    main()
