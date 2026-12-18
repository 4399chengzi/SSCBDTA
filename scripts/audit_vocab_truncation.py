"""
Reproducible CPU audit of Davis & KIBA sequence lengths, truncation rates,
BPE vocabulary utilization, and BPE index-0 ('5' / 'L') occurrences.

Usage:
  python scripts/audit_vocab_truncation.py
"""
from __future__ import annotations

import codecs
import json
import pathlib
import numpy as np
import pandas as pd
from subword_nmt.apply_bpe import BPE


def main():
    root = pathlib.Path(__file__).resolve().parents[1]
    vdir = root / "vocabulary"
    with codecs.open(vdir / "drug_bpe_chembl_freq_100.txt", encoding="utf-8") as f:
        drug_bpe = BPE(f, merges=-1, separator="")
    with codecs.open(vdir / "target_bpe_uniprot_freq_500.txt", encoding="utf-8") as f:
        target_bpe = BPE(f, merges=-1, separator="")

    d_vocab = pd.read_csv(vdir / "subword_list_chembl_freq_100.csv")["index"].values
    t_vocab = pd.read_csv(vdir / "subword_list_uniprot_freq_500.csv")["index"].values
    d_idx = {tok: i for i, tok in enumerate(d_vocab)}
    t_idx = {tok: i for i, tok in enumerate(t_vocab)}

    out = {
        "drug_vocab_size": int(len(d_vocab)),
        "drug_index0_token": str(d_vocab[0]),
        "target_vocab_size": int(len(t_vocab)),
        "target_index0_token": str(t_vocab[0]),
    }
    for ds in ("DAVIS", "KIBA"):
        bdir = root / "dataset" / "regression" / "benchmark" / ds
        drugs = list(json.loads((bdir / "ligands_can.txt").read_text(encoding="utf-8")).values())
        targets = list(json.loads((bdir / "proteins.txt").read_text(encoding="utf-8")).values())
        ds_res = {}
        for side, seqs, bpe, idx_map, clim, blim in (
            ("drug", drugs, drug_bpe, d_idx, 100, 50),
            ("target", targets, target_bpe, t_idx, 1000, 545),
        ):
            clens = np.array([len(s) for s in seqs])
            blens, used, idx0_occ, ret_tot, pad_tot = [], set(), 0, 0, 0
            for s in seqs:
                toks = bpe.process_line(s).split()
                blens.append(len(toks))
                ids = [idx_map[t] for t in toks] if all(t in idx_map for t in toks) else [0]
                ret = ids[:blim]
                used.update(ret)
                idx0_occ += sum(1 for x in ret if x == 0)
                ret_tot += len(ret)
                pad_tot += max(0, blim - len(ret))
            blens = np.array(blens)
            ds_res[side] = {
                "entities": int(len(seqs)),
                "char_trunc_pct": round(100.0 * float((clens > clim).mean()), 2),
                "bpe_trunc_pct": round(100.0 * float((blens > blim).mean()), 2),
                "active_vocab": int(len(used)),
                "index0_real_share_pct": round(100.0 * idx0_occ / max(ret_tot, 1), 4),
                "mean_pad_pct": round(100.0 * pad_tot / (len(seqs) * blim), 2),
            }
        out[ds] = ds_res
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
