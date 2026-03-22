#!/usr/bin/env python3
"""
runs very easy ablations (CLI-only): 
curriculum vs random opponent
fast vs slow epsilon decay

output per run:
  logs/ablation/<name>.csv
  weights/ablation/<name>.pkl

Then plot, e.g.:
  python visualisation/plot_learning_curves.py logs/ablation/01_curriculum_baseline.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--episodes",
        type=int,
        default=8000,
        help="Episodes per run (lower = faster; use 30k+ for report-quality curves)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands only, do not train",
    )
    args = p.parse_args()

    ep = args.episodes
    eval_every = max(100, ep // 8)

    dec_fast = max(200, ep // 3)
    dec_slow = ep * 8

    runs: list[tuple[str, list[str]]] = [
        ("01_curriculum_baseline", []),
        ("02_opponent_random", ["--opponent", "random"]),
        ("03_epsilon_decay_fast", ["--decay_episodes", str(dec_fast)]),
        ("04_epsilon_decay_slow", ["--decay_episodes", str(dec_slow)]),
    ]

    for name, extra in runs:
        log = ROOT / "logs" / "ablation" / f"{name}.csv"
        wts = ROOT / "weights" / "ablation" / f"{name}.pkl"
        log.parent.mkdir(parents=True, exist_ok=True)
        wts.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "training.train_q_learning",
            "--episodes",
            str(ep),
            "--eval_every",
            str(eval_every),
            "--eval_games",
            "50",
            "--seed",
            str(args.seed),
            "--log_out",
            str(log),
            "--weights_out",
            str(wts),
        ] + extra

        print("\n" + "=" * 60)
        print(name)
        print(" ".join(cmd))
        if args.dry_run:
            continue

        r = subprocess.run(cmd, cwd=str(ROOT))
        if r.returncode != 0:
            sys.exit(r.returncode)

    if args.dry_run:
        print("\n(dry-run: no training executed)")
    else:
        print("\nDone. CSVs under logs/ablation/ — plot with plot_learning_curves.py")


if __name__ == "__main__":
    main()
