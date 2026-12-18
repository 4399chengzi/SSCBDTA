# SSCBDTA

**SSCBDTA: Prediction of Drug-Target Binding Affinity with Subword-Level Sequences and Multiple Cross-Attention Blocks**

*Hai-Wei Zuo, Peng-Cheng Zhou, Xia Li, Jia-Qi Li, Jia-Li Tang, Li Zhang\*, and Shu-Hao Wang\**  
(*Submitted to IEEE Transactions on Computational Biology and Bioinformatics*)

---

## Overview

**SSCBDTA** is a sequence-based deep learning framework for drug--target binding affinity (DTA) prediction. It combines character-level molecular sequences with Byte Pair Encoding (BPE) **subword-level sequences** via a weight-shared Transformer encoder, followed by staged target-query cross-attention (D2T) and criss-cross interaction-grid aggregation.

This repository provides the complete preprocessing, BPE vocabulary construction, benchmark and cold-split evaluation, controlled architectural ablation, paired statistical testing, and baseline comparison scripts required to reproduce our study.

---

## Repository Structure

```text
SSCBDTA/
├── dataset/regression/benchmark/   # Preprocessed Davis and KIBA benchmark datasets
├── vocabulary/                     # Prebuilt ChEMBL (freq=100) & UniProt (freq=500) BPE vocabularies
├── data/                           # Sequence & BPE encoders (DataHelper.py, data_todo1.py, label_util.py)
├── model/                          # SSCBDTA architectures (local_d2t.py & legacy scripts)
├── cc_attention/                   # Criss-cross attention operator (adapted from CCNet)
├── scripts/
│   ├── build_bpe_vocab.py          # Reproducible BPE vocabulary generation pipeline (subword-nmt)
│   └── audit_vocab_truncation.py   # Sequence truncation, vocab coverage & index-0 audit
├── supplement/
│   ├── partitions.py               # Leak-free cold-drug & cold-target splitter (seed=20261218, SHA-256 verified)
│   ├── variants.py                 # Controlled ablation variants (full, conv, gate, project, char, short, half_bpe)
│   ├── fast_fit.py / fit.py        # Resumable, low-VRAM training & validation-only selection
│   ├── fast_queue.py               # Multi-stage serial GPU scheduler
│   ├── paired.py                   # Entity-grouped paired significance testing (Bootstrap CI, sign-flip, Wilcoxon)
│   ├── run_baselines_colab.py      # Same-protocol GraphDTA (GINConvNet) & MRBDTA cold-split reproduction
│   ├── bias.py                     # Cross-target frequent-hitter rank-correlation audit
│   └── results/splits/             # Exact SHA-256 verified cold-split indices (DAVIS/KIBA x drug/target)
├── train.py                        # Unified CLI training entry point
├── test.py                         # Checkpoint evaluation entry point
├── split_check.py                  # Benchmark integrity & split verification
├── config.json                     # Base model hyperparameters
├── requirements.txt                # Pip dependencies
└── environment.yml                 # Conda environment specification
```

---

## Environment Setup

Tested on Python 3.12 with PyTorch 2.8+ (CUDA 12.8). Install PyTorch for your CUDA driver first, then install dependencies:

```bash
# Option A: venv + pip
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Option B: Conda
conda env create -f environment.yml
conda activate sscbdta
```

---

## Reproducing Preprocessing & BPE Vocabulary Generation

Prebuilt ChEMBL (`freq=100`, 23,532 entries) and UniProt (`freq=500`, 16,693 entries) vocabularies are bundled in `vocabulary/`. To replicate vocabulary generation from unlabeled SMILES or protein sequence corpora (one sequence per line):

```bash
# Verify BPE vocabulary construction pipeline on bundled Davis sequences (CPU, ~2 seconds)
python scripts/build_bpe_vocab.py --demo

# Learn custom drug / protein BPE vocabularies matching our frequency settings
python scripts/build_bpe_vocab.py --input path/to/chembl_smiles.txt --modality drug --min-frequency 100 --out-dir vocabulary_custom
python scripts/build_bpe_vocab.py --input path/to/uniprot_seqs.txt  --modality target --min-frequency 500 --out-dir vocabulary_custom

# Audit sequence truncation rates, active vocabulary usage, and BPE index-0 occurrences
python scripts/audit_vocab_truncation.py
```

---

## Reproducing Benchmarks, Cold-Start Splits & Controlled Ablations

### 1. Verify benchmark & cold-split integrity (SHA-256 zero entity overlap)

```bash
python split_check.py
python supplement/partitions.py
```

All four cold splits (`DAVIS_drug`, `DAVIS_target`, `KIBA_drug`, `KIBA_target`, split seed `20261218`) enforce zero overlap on truncated entity prefixes (first 100 SMILES chars / first 1,000 protein residues). The held-out test set is never used for hyperparameter selection or early stopping.

### 2. Train SSCBDTA & Controlled Ablation Variants

```bash
# Cold-drug and cold-target SSCBDTA (full model, default training seed=2)
python train.py --dataset DAVIS --cold drug   --variant full --seed 2 --epochs 30
python train.py --dataset DAVIS --cold target --variant full --seed 2 --epochs 30
python train.py --dataset KIBA  --cold drug   --variant full --seed 2 --epochs 30
python train.py --dataset KIBA  --cold target --variant full --seed 2 --epochs 30

# Controlled architectural & representation ablations (same cold-drug split & seed)
# Variants: conv (3x3 Conv2d), gate (gated fusion), project (linear projection),
#           char (character-tokenized second branch), half_bpe (50% BPE merges), short (half max length)
python train.py --dataset DAVIS --cold drug --variant conv --seed 2 --epochs 30
```

### 3. Evaluate Saved Checkpoints & Run Paired Statistical Tests

```bash
# Evaluate a saved checkpoint on the held-out cold test partition
python test.py --dataset DAVIS --cold drug --variant full \
  --checkpoint supplement/results/jobs/DAVIS_drug_full_s2/best.pt \
  --out test_sscbdta.csv

# Same-protocol cold-split baselines (GraphDTA GINConvNet & MRBDTA)
python supplement/run_baselines_colab.py \
  --root . --out supplement/results/baselines \
  --models graphdta mrbdta --datasets DAVIS KIBA --axes drug target --seed 2

# Entity-grouped paired significance test (Bootstrap 95% CI, exact/MC sign-flip p, Wilcoxon p)
python supplement/paired.py \
  test_sscbdta.csv \
  supplement/results/baselines/mrbdta_DAVIS_drug_s2/test_<best_ep>.csv \
  supplement/results/splits/DAVIS_drug/indices.npz
```

---

## Implementation Notes

- **Weight-Shared Encoder (`model/local_d2t.py`)**: Two successive passes share the same Transformer block parameters across both passes and across drug/protein pathways (12 heads, width 384, GELU FFN 1536).
- **Padding & Index 0**: BPE vocabularies use 0-based indexing (`"5"` for drugs, `"L"` for proteins) with binary length masks excluding padded key positions in self-attention and D2T cross-attention.
- **Low-VRAM Training (`supplement/fast_fit.py`)**: Microbatch size 4 accumulated to effective batch size 256, with CPU Adam state offloading for the large `872,000 × 512` decoder projection layer (~4.37 GiB peak GPU allocation).

---

## Contact

- Hai-Wei Zuo: `zuohw@xzhmu.edu.cn`
- Peng-Cheng Zhou: `981691590@qq.com`
- Li Zhang (corresponding author): `l-z@mail.tsinghua.edu.cn`
- Shu-Hao Wang (corresponding author): `100002026026@xzhmu.edu.cn`

## License

This project is licensed under the MIT License.
