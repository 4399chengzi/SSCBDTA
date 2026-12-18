"""
Evaluation entry point for SSCBDTA saved checkpoints on a verified cold split.

Example:
  python test.py --dataset DAVIS --cold drug --variant full --checkpoint supplement/results/jobs/DAVIS_drug_full_s2/best.pt --out test_pred.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "supplement"))

from data.data_todo1 import get_rm2
from partitions import split
from variants import VARIANTS, inputs, network


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Evaluate a trained SSCBDTA checkpoint on the held-out test split.")
    p.add_argument("--dataset", choices=["DAVIS", "KIBA"], required=True)
    p.add_argument("--cold", choices=["drug", "target"], required=True)
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt state_dict.")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path, default=None, help="Optional path to save per-pair test predictions CSV.")
    args = p.parse_args()

    d, t, i, j, y, (train_ids, _, test_ids), digest = split(args.dataset, args.cold)
    mean, sd = float(y[train_ids].mean()), float(y[train_ids].std())
    features, _ = inputs(d, t, args.variant)
    D, T, DM, TM, C, P, CM, PM = features
    di, tj = torch.as_tensor(i, device="cuda"), torch.as_tensor(j, device="cuda")

    model = network(args.variant)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()

    preds = []
    for k in range(0, len(test_ids), args.batch):
        ids = test_ids[k : k + args.batch]
        u, v = di[ids], tj[ids]
        preds.append(model(D[u], T[v], DM[u], TM[v], C[u], P[v], CM[u], PM[v]).flatten())
    f = torch.cat(preds).cpu().double().numpy() * sd + mean
    z = y[test_ids]

    metrics = {
        "dataset": args.dataset,
        "cold": args.cold,
        "variant": args.variant,
        "split_sha256": digest,
        "n": int(len(z)),
        "mse": float(np.mean((z - f) ** 2)),
        "ci": float(concordance_index(z, f)),
        "rm2": float(get_rm2(z, f)) if float(np.std(f)) > 1e-12 else None,
        "mean_baseline_mse": float(np.mean((z - mean) ** 2)),
    }
    print(json.dumps(metrics, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.out,
            np.c_[test_ids, i[test_ids], j[test_ids], z, f],
            delimiter=",",
            header="pair,drug,target,label,prediction",
            comments="",
            fmt=["%d", "%d", "%d", "%.14g", "%.14g"],
        )
        print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()
