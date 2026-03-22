#!/usr/bin/env python3
"""
what it reads from the csvs:
  - training/train_q_learning.py output:
      episode, epsilon, wins, draws, losses, win_rate, q_size, opponent_type
  - utils/logging_utils.py output:
      episode, win_rate

name the csv qlearn_winrate.csv u wanna run it by default , the path is logs/qlearn_winrate.csv
otherwise run eg python visualisation/plot_learning_curves.py logs/ablation/01_curriculum_baseline.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> int:
    default_csv = Path(__file__).resolve().parent.parent / "logs" / "qlearn_winrate.csv"
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", nargs="?", type=Path, default=default_csv)
    ap.add_argument("-o", "--out", type=Path, default=None, help="Save PNG here")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--title", type=str, default=None, help="Figure title override")
    args = ap.parse_args()

    if not args.csv_path.is_file():
        print(f"File not found: {args.csv_path}", file=sys.stderr)
        return 1

    try:
        with args.csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError as e:
        print(f"Could not read CSV: {e}", file=sys.stderr)
        return 1

    if not rows:
        print("CSV has no data rows.", file=sys.stderr)
        return 1

    try:
        episodes = [int(float(r["episode"].strip())) for r in rows]
        win_rates = [float(r["win_rate"].strip()) for r in rows]
    except KeyError:
        print("CSV needs columns: episode, win_rate", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Bad numeric value in CSV: {e}", file=sys.stderr)
        return 1

    def col_ok(name: str) -> bool:
        return all(name in r and r[name] is not None and str(r[name]).strip() != "" for r in rows)

    epsilons: list[float] | None = None
    if col_ok("epsilon"):
        epsilons = [float(r["epsilon"].strip()) for r in rows]

    q_sizes: list[int] | None = None
    if col_ok("q_size"):
        q_sizes = [int(float(r["q_size"].strip())) for r in rows]

    n_extra = sum(
        1
        for s in (epsilons, q_sizes)
        if s is not None and len(s) == len(episodes)
    )
    nrows = 1 + n_extra

    fig, axes = plt.subplots(
        nrows, 1, figsize=(9, 3 + 2.5 * (nrows - 1)), squeeze=False
    )
    ax_flat = axes.flatten()

    title = args.title or f"Learning curve — {args.csv_path.name}"

    ax0 = ax_flat[0]
    ax0.plot(episodes, win_rates, "o-", color="#1f77b4", linewidth=1.8, markersize=3)
    ax0.set_xlabel("Episode")
    ax0.set_ylabel("Win rate (eval vs random)")
    ax0.set_ylim(-0.02, 1.02)
    ax0.grid(True, alpha=0.3)
    ax0.set_title(title)

    idx = 1
    if epsilons is not None and len(epsilons) == len(episodes):
        ax = ax_flat[idx]
        idx += 1
        ax.plot(episodes, epsilons, color="#ff7f0e", linewidth=1.5)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.grid(True, alpha=0.3)

    if q_sizes is not None and len(q_sizes) == len(episodes):
        if idx < len(ax_flat):
            ax = ax_flat[idx]
            ax.plot(episodes, q_sizes, color="#2ca02c", linewidth=1.5)
            ax.set_xlabel("Episode")
            ax.set_ylabel("Q-table size (# entries)")
            ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
        print(f"Saved {args.out.resolve()}")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
