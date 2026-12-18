"""
Unified CLI training entry point for SSCBDTA.

Supports:
- Cold-drug and cold-target evaluation (recommended, leak-free entity-disjoint splits)
- Controlled ablation variants: full, conv, gate, project, char, short, half_bpe

Example:
  python train.py --dataset DAVIS --cold drug --variant full --seed 2 --epochs 30
  python train.py --dataset KIBA  --cold target --variant full --seed 2 --epochs 30
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Train SSCBDTA on cold-drug / cold-target splits.")
    p.add_argument("--dataset", choices=["DAVIS", "KIBA"], default="DAVIS")
    p.add_argument("--cold", choices=["drug", "target"], default="drug")
    p.add_argument("--variant", choices=["full", "conv", "gate", "project", "char", "short", "half_bpe"], default="full")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, choices=[1, 2, 4], default=4, help="GPU microbatch (accumulated to 256).")
    p.add_argument("--check", action="store_true", help="Run a tiny sanity check without overwriting full jobs.")
    args = p.parse_args()

    root = Path(__file__).resolve().parent
    cmd = [
        sys.executable, "-u", str(root / "supplement" / "fast_fit.py"),
        args.dataset, args.cold, args.variant,
        "--seed", str(args.seed),
        "--until", str(args.epochs),
        "--batch", str(args.batch),
    ]
    if args.check:
        cmd.append("--check")
    print("Running:", " ".join(cmd), flush=True)
    raise SystemExit(subprocess.call(cmd, cwd=str(root)))


if __name__ == "__main__":
    main()
