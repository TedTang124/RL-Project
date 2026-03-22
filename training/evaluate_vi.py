from __future__ import annotations

import argparse

from .evaluation import evaluate_vs_random, print_results
from agents.val_iter_agent import ValueIterationAgent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="weights/vi_agent.pkl")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    agent = ValueIterationAgent.load(args.weights)
    results = evaluate_vs_random(agent, n_games=args.games, seed=args.seed)
    print_results(results, label="Saved VI Agent vs Random Opponent")


if __name__ == "__main__":
    main()
