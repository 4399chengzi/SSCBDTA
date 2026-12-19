<div align="center">

# SSCBDTA

### Prediction of Drug–Target Binding Affinity with Subword-Level Sequences and Multiple Cross-Attention Blocks

[![Journal](https://img.shields.io/badge/IEEE%20TCBB-Manuscript%20Codebase-00629B?style=for-the-badge)](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=8857)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![Reproducibility](https://img.shields.io/badge/Cold--Split%20SHA--256-Verified-2EA44F?style=for-the-badge)](supplement/)

*Official implementation, frozen BPE vocabularies, leakage-checked cold-split manifests, and controlled evaluation pipeline for **SSCBDTA**.*

[Overview](#-overview) • [Architecture](#-architecture) • [Quickstart](#-quickstart--reproducibility) • [Cold-Split Protocol](#-cold-split-protocol) • [Repository Layout](#-repository-layout) • [Citation](#-citation)

</div>

---

## 🔬 Overview

**SSCBDTA** is a multi-granularity sequence-based deep learning framework for continuous **Drug–Target Binding Affinity (DTA)** regression. It combines:

1. **Multi-Granularity Molecular Representation**: Injects a global pooled character-level composition summary (`Whole-seq`, $L=100 / 1{,}000$) into ordered **Byte Pair Encoding (BPE)** subword sequences (`Sub-seq`, $L_d=50, L_t=545$) via parameter-free broadcast addition.
2. **Weight-Shared Contextual Encoding**: Processes both drug and target modalities through two weight-shared Transformer passes (12 heads, $d_{\text{model}}=384$, GELU FFN $1{,}536$) with explicit key padding masks ($-10^4$).
3. **Target-Query Cross-Attention (D2T) + Criss-Cross Grid Aggregation**: Conditions every target position on drug keys/values via multi-head cross-attention, forms a joint multiplicative tensor reshaped into a computational grid, and aggregates nonlocal joint features via **Criss-Cross Attention** before regression decoding.

> **Reproducibility Commitment**: This repository provides the complete preprocessing pipeline (`scripts/build_bpe_vocab.py`, `scripts/audit_vocab_truncation.py`), frozen BPE vocabularies, deterministic SHA-256 cold-drug and cold-target split generators (`supplement/partitions.py`), controlled ablation variants (`supplement/variants.py`), matched baseline runners, and group-level paired significance scripts (`supplement/paired.py`).

---

## 🧩 Architecture

```text
Drug SMILES ──┬── Char Stream (L=100)  ──► Mean Pool ──┐
              └── BPE Subwords (L=50)  ────────────────┼──► (+) ──► Shared Transformer (×2) ──► X^AD (50×384)
                                                       │                                              │
Protein Seq ──┬── Char Stream (L=1000) ──► Mean Pool ──┤                                              ▼
              └── BPE Subwords (L=545) ────────────────┴──► (+) ──► Shared Transformer (×2) ──► D2T Cross-Attn (Q=Target, K/V=Drug)
                                                                                                      │
                                                                                                      ▼
               Regression Output Y ◄── MLP Decoder (872k→512→64→32→1) ◄── Criss-Cross Attn ◄── 3×3 Conv (384→32) ◄── Element-wise Product & View
```

| Stage | Output Tensor Shape | Core Operation | Padding / Masking |
| :--- | :--- | :--- | :--- |
| Character Encoding & Pooling | $(B, 1, 384)$ | $\sqrt{f}$-scaled embedding + sinusoidal PE + mean pool | Padding index `0` trainable & included in mean |
| Subword Encoding | $(B, 50, 384)$ / $(B, 545, 384)$ | BPE embedding + learned PE + LayerNorm + Dropout(0.1) | Row `0` maps to `"5"`/`"L"` & pad; explicit mask $m_j$ |
| Shared Transformer ($\times 2$) | $(B, 50, 384)$ / $(B, 545, 384)$ | 2 weight-shared passes (12 heads, $d_k=32$, GELU FFN 1536) | Additive key mask $-10^4(1-m_j)$ |
| D2T Cross-Attention | $(B, 545, 384)$ | Target $Q$, Drug $K,V$ + projection + residual + LN | Drug key mask applied; all target queries kept |
| Grid & Criss-Cross Attention | $(B, 32, 50, 545)$ | Contiguous `view` + $3\times3$ Conv + row/col softmax ($\gamma$-residual) | Duplicate column self-site masked ($-\infty$) |
| Regression Decoder | $(B, 1)$ | Flatten ($872{,}000$) $\to$ FC(512, 64, 32, 1) | 446.5M params (96.1% of 464.7M total) |

---

## ⚡ Quickstart & Reproducibility

### 1. Environment Setup

```bash
# Option A: Conda
conda env create -f environment.yml
conda activate sscbdta

# Option B: pip
pip install -r requirements.txt
```

### 2. BPE Vocabulary Construction & Input Audit

Frozen ChEMBL/UniProt BPE vocabularies are provided under `vocabulary/`. To rebuild BPE vocabularies from any custom unlabeled SMILES/protein corpus or verify token truncation statistics:

```bash
# Verify BPE builder pipeline (self-contained demo)
python scripts/build_bpe_vocab.py --demo

# Audit BPE vs. character truncation & index-0 statistics on Davis and KIBA
python scripts/audit_vocab_truncation.py
```

### 3. Cold-Split Training, Controlled Ablations & Paired Inference

```bash
# 1) Generate & verify zero-overlap SHA-256 cold splits
python supplement/partitions.py

# 2) Run SSCBDTA cold-split or controlled ablation locally (8 GB GPU with decoder Adam offload)
python supplement/fast_fit.py KIBA drug full --seed 2 --until 30
# Available variants: full | conv | project | gate | char | short | half_bpe

# 3) Or run high-VRAM full-GPU fused Adam (A100 / L4)
python scripts/run_ablation_colab.py --repo-root . --results-root ./results --jobs KIBA:target:full --seed 2

# 4) Reproduce matched GraphDTA (GIN) & MRBDTA baselines
python scripts/run_baselines_colab.py --models graphdta mrbdta --datasets DAVIS KIBA --axes drug target --seed 2

# 5) Run group-level paired significance testing (10,000 bootstrap + sign-flip + Wilcoxon)
python supplement/paired.py <model_test.csv> <baseline_test.csv> <split_indices.npz>
```

---

## 🔒 Cold-Split Protocol

All cold-drug and cold-target partitions enforce zero entity overlap on the held-out axis (`seed=20261218`) with deterministic SHA-256 verification:

| Split | Held-Out Groups (Train / Val / Test) | Pairs (Train / Val / Test) | SHA-256 Prefix |
| :--- | :---: | :---: | :--- |
| Davis cold-drug | `46 / 11 / 11` | `20,332 / 4,862 / 4,862` | `c42e951fd6c8ff49...` |
| Davis cold-target | `253 / 63 / 63` | `20,264 / 4,624 / 5,168` | `c0d76002d6cfdce2...` |
| KIBA cold-drug | `1,371 / 343 / 343` | `78,662 / 19,373 / 20,219` | `0b3a594b8e054211...` |
| KIBA cold-target | `153 / 38 / 38` | `78,764 / 18,344 / 21,146` | `e408c1...` |

---

## 📁 Repository Layout

```text
SSCBDTA/
├── model/                  # SSCBDTA architecture (local_d2t.py, Transformer, D2T cross-attention)
├── cc_attention/           # Criss-Cross Attention module (functions.py)
├── data/                   # Character & BPE tokenization utilities, rm2 metric
├── dataset/                # Davis & KIBA benchmark datasets
├── vocabulary/             # Frozen ChEMBL drug & UniProt protein BPE merge tables & vocabularies
├── supplement/             # Leakage-checked cold-split partitions, fast_fit, variants, paired.py
├── scripts/                # BPE builder, truncation audit, Colab A100/T4 runners, paired summary script
├── config.json             # Reference model hyperparameters
├── environment.yml         # Conda environment specification
└── requirements.txt        # pip dependencies
```

---

## 📝 Citation

If you find this codebase or evaluation protocol helpful in your research, please cite:

```bibtex
@article{zuo2026sscbdta,
  title   = {{SSCBDTA}: Prediction of Drug-Target Binding Affinity with Subword-Level Sequences and Multiple Cross-Attention Blocks},
  author  = {Zuo, Hai-Wei and Zhou, Peng-Cheng and Li, Xia and Li, Jia-Qi and Tang, Jia-Li and Zhang, Li and Wang, Shu-Hao},
  journal = {IEEE/ACM Transactions on Computational Biology and Bioinformatics},
  year    = {2026},
  note    = {Under review (Manuscript ID: TCBB-2026-09-0847)}
}
```
