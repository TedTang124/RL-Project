#!/usr/bin/env python3
"""
minimal hyperparameter sweep (CLI-only): 
vary --alpha 
--gamma on train_q_learning

Outputs:
  logs/hyperparam/<name>.csv
  weights/hyperparam/<name>.pkl

Compare learning curves:
  python visualisation/plot_learning_curves.py logs/hyperparam/a0p10_g0p95.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=8000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    ep = args.episodes
    eval_every = max(100, ep // 8)

    # Small 2×2 grid: learning rate × discount (easy to extend)
    alphas = [0.1, 0.5]
    gammas = [0.95, 0.99]

    runs: list[tuple[str, list[str]]] = []
    for a in alphas:
        for g in gammas:
            tag_a = str(a).replace(".", "p")
            tag_g = str(g).replace(".", "p")
            name = f"a{tag_a}_g{tag_g}"
            runs.append(
                (
                    name,
                    ["--alpha", str(a), "--gamma", str(g)],
                )
            )

    for name, extra in runs:
        log = ROOT / "logs" / "hyperparam" / f"{name}.csv"
        wts = ROOT / "weights" / "hyperparam" / f"{name}.pkl"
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
        print(name, "→ alpha & gamma in extra args above")
        print(" ".join(cmd))
        if args.dry_run:
            continue

        r = subprocess.run(cmd, cwd=str(ROOT))
        if r.returncode != 0:
            sys.exit(r.returncode)

    if args.dry_run:
        print("\n(dry-run: no training executed)")
    else:
        print("\nDone. CSVs under logs/hyperparam/ — plot each with plot_learning_curves.py")


if __name__ == "__main__":
    main()
