"""
Reproducible Byte Pair Encoding (BPE) vocabulary construction pipeline for SSCBDTA.

Follows MolTrans / SSCBDTA protocol:
- Drug BPE vocabulary: learned from unlabeled SMILES (e.g., ChEMBL) with min_frequency=100.
- Protein BPE vocabulary: learned from unlabeled amino-acid sequences (e.g., UniProt) with min_frequency=500.
- Outputs:
  1. Merge rules file (`*_bpe_*.txt`) compatible with `subword_nmt.apply_bpe.BPE(..., separator='')`.
  2. Indexed vocabulary CSV (`subword_list_*.csv`) with columns matching `data/data_todo1.py`.

Usage:
  # Learn from custom unlabeled SMILES or FASTA-extracted sequence text file (1 sequence per line):
  python scripts/build_bpe_vocab.py --input chembl_smiles.txt --modality drug --min-frequency 100 --out-dir vocabulary_custom
  python scripts/build_bpe_vocab.py --input uniprot_seqs.txt  --modality target --min-frequency 500 --out-dir vocabulary_custom

  # Quick self-contained verification on bundled Davis benchmark sequences:
  python scripts/build_bpe_vocab.py --demo
"""
from __future__ import annotations

import argparse
import codecs
import json
import pathlib
import tempfile
from collections import Counter

import pandas as pd
from subword_nmt.apply_bpe import BPE
from subword_nmt.learn_bpe import learn_bpe


def build_vocab(
    sequences: list[str],
    out_dir: pathlib.Path,
    prefix: str,
    num_symbols: int,
    min_frequency: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    # subword-nmt learn_bpe splits each whitespace-delimited token into characters internally.
    corpus_lines = [s.strip() + "\n" for s in sequences if s and s.strip()]
    base_symbols = sorted({ch for s in sequences for ch in s.strip()})

    codes_path = out_dir / f"{prefix}_bpe_freq_{min_frequency}.txt"
    csv_path = out_dir / f"subword_list_{prefix}_freq_{min_frequency}.csv"

    with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as tmp_in:
        tmp_in.writelines(corpus_lines)
        tmp_in_path = pathlib.Path(tmp_in.name)

    try:
        with codecs.open(tmp_in_path, encoding="utf-8") as fin, codecs.open(codes_path, "w", encoding="utf-8") as fout:
            learn_bpe(
                fin,
                fout,
                num_symbols=num_symbols,
                min_frequency=min_frequency,
                verbose=False,
                is_dict=False,
                total_symbols=False,
            )
    finally:
        tmp_in_path.unlink(missing_ok=True)

    # Apply learned BPE rules to count subword frequencies and retain all base symbols
    with codecs.open(codes_path, encoding="utf-8") as fcodes:
        bpe = BPE(fcodes, merges=-1, separator="")

    freq = Counter()
    for s in sequences:
        s = s.strip()
        if not s:
            continue
        toks = bpe.process_line(s).split()
        freq.update(toks)

    # Ensure every base symbol exists in the vocabulary table (frequency 0 if merged away)
    vocab_rows = []
    for sym in base_symbols:
        if sym not in freq:
            vocab_rows.append((sym, 0))
    for tok, cnt in freq.most_common():
        vocab_rows.append((tok, int(cnt)))

    df = pd.DataFrame(vocab_rows, columns=["index", "frequency"])
    df.insert(0, "level_0", range(len(df)))
    df.to_csv(csv_path, index=True)
    print(f"[OK] Saved BPE codes -> {codes_path}")
    print(f"[OK] Saved vocab CSV -> {csv_path} ({len(df)} entries, min_freq={min_frequency})")
    return codes_path, csv_path


def main():
    p = argparse.ArgumentParser(description="Build BPE subword vocabularies for SSCBDTA.")
    p.add_argument("--input", type=pathlib.Path, help="Text file with one SMILES or protein sequence per line.")
    p.add_argument("--modality", choices=["drug", "target"], default="drug")
    p.add_argument("--num-symbols", type=int, default=25000, help="Maximum BPE merge operations.")
    p.add_argument("--min-frequency", type=int, default=None, help="Minimum pair frequency (default: 100 drug, 500 target).")
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("vocabulary_generated"))
    p.add_argument("--demo", action="store_true", help="Run a quick self-check on bundled Davis sequences.")
    args = p.parse_args()

    if args.demo:
        root = pathlib.Path(__file__).resolve().parents[1]
        d_path = root / "dataset" / "regression" / "benchmark" / "DAVIS" / "ligands_can.txt"
        t_path = root / "dataset" / "regression" / "benchmark" / "DAVIS" / "proteins.txt"
        drugs = list(json.loads(d_path.read_text(encoding="utf-8")).values())
        targets = list(json.loads(t_path.read_text(encoding="utf-8")).values())
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            build_vocab(drugs, out, "demo_drug", num_symbols=500, min_frequency=5)
            build_vocab(targets, out, "demo_target", num_symbols=1000, min_frequency=20)
        print("[DEMO PASSED] BPE vocabulary construction pipeline verified.")
        return

    if not args.input or not args.input.exists():
        raise SystemExit("Please provide --input <sequences.txt> or use --demo.")
    min_freq = args.min_frequency if args.min_frequency is not None else (100 if args.modality == "drug" else 500)
    seqs = [line.strip() for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    build_vocab(seqs, args.out_dir, args.modality, num_symbols=args.num_symbols, min_frequency=min_freq)


if __name__ == "__main__":
    main()
