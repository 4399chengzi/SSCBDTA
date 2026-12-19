<div align="center">

# SSCBDTA

### Prediction of Drug–Target Binding Affinity with Subword-Level Sequences and Multiple Cross-Attention Blocks

[![Journal](https://img.shields.io/badge/IEEE%20TCBB-Major%20Revision%20(2026)-00629B?style=for-the-badge)](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=8857)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![Reproducibility](https://img.shields.io/badge/Cold--Split%20SHA--256-Verified-2EA44F?style=for-the-badge)](supplement/)

*Official implementation, frozen BPE vocabularies, leakage-checked cold-split manifests, controlled ablation suite, and statistical evaluation artifacts for **SSCBDTA**.*

[Overview](#-overview) • [Architecture](#-architecture) • [Benchmark Results](#-experimental-results) • [Quickstart](#-quickstart--reproducibility) • [Repository Layout](#-repository-layout) • [Citation](#-citation)

</div>

---

## 🔬 Overview

**SSCBDTA** is a multi-granularity sequence-based deep learning framework for continuous **Drug–Target Binding Affinity (DTA)** regression. It combines:

1. **Multi-Granularity Molecular Representation**: Injects a global pooled character-level composition summary (`Whole-seq`, $L=100 / 1{,}000$) into ordered **Byte Pair Encoding (BPE)** subword sequences (`Sub-seq`, $L_d=50, L_t=545$) via parameter-free broadcast addition.
2. **Weight-Shared Contextual Encoding**: Processes both drug and target modalities through two weight-shared Transformer passes (12 heads, $d_{\text{model}}=384$, GELU FFN $1{,}536$) with explicit key padding masks ($-10^4$).
3. **Target-Query Cross-Attention (D2T) + Criss-Cross Grid Aggregation**: Conditions every target position on drug keys/values via multi-head cross-attention, forms a joint multiplicative tensor reshaped into a computational grid, and aggregates nonlocal joint features via **Criss-Cross Attention** before regression decoding.

> **Reproducibility & Transparency Commitment**: All cold-drug and cold-target experiments use deterministic SHA-256 split manifests (`seed=20261218`), zero entity overlap on the held-out axis, validation-only checkpoint selection, and group-level paired significance tests (`supplement/paired.py`). All lightweight JSON logs and statistical summaries are archived under [`results/`](results/).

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

## 📊 Experimental Results

All cold-split results below are evaluated under **identical SHA-256 group partitions** (`seed=2`, effective batch size `256`, training-set label standardization, gradient norm clipping `5.0`, and validation-MSE checkpoint selection). Raw JSON artifacts are stored in [`results/`](results/).

### 1. Matched Cold-Drug & Cold-Target Benchmarks (12/12 Runs Complete)

| Partition ($N_{\text{test}}$, Mean Ref. MSE) | Method | Test MSE ↓ | Test CI ↑ | Test $r_m^2$ ↑ | Best / Stop Ep |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Davis cold-drug** (4,862, `1.2127`) | GraphDTA (GIN) | **1.0473** | **0.7237** | **0.1341** | 1 / 27 |
| | MRBDTA | 1.2504 | 0.5908 | 0.0205 | 1 / 17 |
| | **SSCBDTA (full)** | 1.2765 | 0.5920 | 0.0408 | 3 / 7 |
| **Davis cold-target** (5,168, `1.0492`) | GraphDTA (GIN) | 0.7931 | 0.7490 | 0.2418 | 5 / 31 |
| | MRBDTA | **0.7452** | **0.7561** | **0.2965** | 21 / 37 |
| | **SSCBDTA (full)** | 0.7596 | 0.7479 | 0.2742 | 9 / 13 |
| **KIBA cold-drug** (20,219, `0.6835`) | GraphDTA (GIN) | **0.3985** | **0.7548** | **0.3913** | 52 / 78 |
| | MRBDTA | 0.5726 | 0.6832 | 0.1723 | 8 / 24 |
| | **SSCBDTA (full)** | 0.5097 | 0.7046 | 0.2476 | 5 / 9 |
| **KIBA cold-target** (21,146, `0.8304`) | GraphDTA (GIN) | 0.5981 | 0.6808 | 0.2596 | 46 / 72 |
| | MRBDTA | 0.5612 | 0.6837 | 0.2956 | 28 / 44 |
| | **SSCBDTA (full)** | **0.5331** | **0.6916** | **0.3370** | **22 / 26** |

### 2. Paired Group-Level Statistical Significance (8/8 Contrasts, Holm-Adjusted)

Negative $\Delta\text{MSE}$ favors **SSCBDTA (full)** (`10,000` group bootstrap draws; two-sided sign-flip test with Holm correction across all 8 baseline contrasts; paired Wilcoxon signed-rank sensitivity check):

| Partition | Comparator | Groups | Macro $\Delta$MSE | 95% Group Bootstrap CI | Sign-Flip $p$ ($p_{\text{Holm}}$) | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Davis cold-drug | GraphDTA (GIN) | 11 | `+0.2292` | `[+0.0486, +0.4214]` | 0.04590 (0.27539) | 0.02441 |
| Davis cold-drug | MRBDTA | 11 | `+0.0260` | `[-0.0391, +0.0920]` | 0.47949 (1.00000) | 0.57715 |
| Davis cold-target | GraphDTA (GIN) | 63 | `+0.0216` | `[-0.0163, +0.0606]` | 0.27514 (1.00000) | 0.53780 |
| Davis cold-target | MRBDTA | 63 | `+0.0119` | `[-0.0359, +0.0575]` | 0.62587 (1.00000) | 0.30446 |
| **KIBA cold-drug** | **GraphDTA (GIN)** | 343 | `+0.2120` | `[+0.1444, +0.2849]` | 0.00005 (**0.00040**) | `<1e-5` |
| **KIBA cold-drug** | **MRBDTA** | 343 | **`-0.1259`** | **`[-0.2426, -0.0353]`** | 0.00580 (**0.04060**) | 0.07600 |
| KIBA cold-target | GraphDTA (GIN) | 38 | `-0.0092` | `[-0.0817, +0.0606]` | 0.81066 (1.00000) | 0.81859 |
| KIBA cold-target | MRBDTA | 38 | `+0.0025` | `[-0.0591, +0.0605]` | 0.93975 (1.00000) | 0.82975 |

### 3. Controlled Cold-Drug Representation, Fusion & Grid-Replacement Ablations

| Dataset | Variant | Control Axis | Test MSE ↓ | Test CI ↑ | Test $r_m^2$ ↑ | Best / Stop Ep |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Davis cold-drug** | `full` | Reference SSCBDTA | 1.2765 | 0.5920 | 0.0408 | 3 / 7 |
| | `conv` | Grid: $3\times3$ Conv | **1.0851** | **0.6320** | **0.1182** | 2 / 6 |
| | `project` | Fusion: $Wc+b$ | 1.1763 | 0.5960 | 0.0589 | 2 / 6 |
| | `gate` | Fusion: $c\odot\sigma(Wc+b)$ | 1.2411 | 0.5734 | 0.0342 | 2 / 6 |
| | `char` | Stream 2: char (50/545) | 1.0927 | 0.5870 | 0.0829 | 4 / 8 |
| | `short` | Stream 2: BPE (25/272) | 1.1542 | 0.5482 | 0.0473 | 4 / 8 |
| | `half_bpe` | Stream 2: half merges | 1.3242 | 0.5646 | 0.0100 | 4 / 8 |
| **KIBA cold-drug** | `full` | Reference SSCBDTA | 0.5097 | 0.7046 | 0.2476 | 5 / 9 |
| | `conv` | Grid: $3\times3$ Conv | *in final epochs* | — | — | — |
| | `project` | Fusion: $Wc+b$ | **0.4783** | **0.7184** | **0.2904** | 6 / 10 |
| | `gate` | Fusion: $c\odot\sigma(Wc+b)$ | 0.4982 | 0.7044 | 0.2598 | 9 / 13 |
| | `char` | Stream 2: char (50/545) | 0.5685 | 0.6753 | 0.1684 | 5 / 9 |
| | `short` | Stream 2: BPE (25/272) | 0.5127 | 0.7034 | 0.2425 | 9 / 13 |
| | `half_bpe` | Stream 2: half merges | 0.5127 | 0.7095 | 0.2510 | 7 / 9 |

> **Key Controlled Findings on KIBA Cold-Drug (343 groups)**:
> - **BPE vs. Character (`full` vs. `char`)**: `full` SSCBDTA significantly outperforms parameter-matched character tokenization (macro $\Delta\text{MSE} = -0.1160$, 95% CI $[-0.1792, -0.0577]$, sign-flip $p = 0.00005$, Wilcoxon $p = 0.00114$).
> - **Learned Fusion (`project` / `gate`)**: Learned affine projection ($p = 0.02435$) and sigmoid gating ($p = 0.00085$) further reduce cold-drug MSE relative to parameter-free broadcast addition.

### 4. Same-GPU Efficiency & Memory Comparison (NVIDIA RTX 5060 Ti, 8 GB)

| Run | Epochs | Median Train s/Epoch (Post-Ep 1) | Total Train Time (s) | Peak Allocated VRAM | Peak Reserved VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Davis `full` (Criss-Cross) | 7 | `540.1 s` | `3,869.9 s` | `4.37 GiB` | `5.93 GiB` |
| Davis `conv` ($3\times3$ Conv) | 6 | **`376.7 s`** (`-30.3%`) | `2,263.2 s` | `4.37 GiB` | `5.97 GiB` |
| KIBA `full` (Criss-Cross) | 9 | `2,086.3 s` | `19,127.6 s` | `4.37 GiB` | `5.94 GiB` |
| KIBA `conv` ($3\times3$ Conv) | *running* | **`1,440.2 s`** (`-31.0%`) | *pending* | `4.37 GiB` | `5.96 GiB` |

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

### 3. Cold-Split Generation & SHA-256 Verification

```bash
python supplement/partitions.py
```

| Split | Held-Out Groups (Train / Val / Test) | Pairs (Train / Val / Test) | SHA-256 Prefix |
| :--- | :---: | :---: | :--- |
| Davis cold-drug | `46 / 11 / 11` | `20,332 / 4,862 / 4,862` | `c42e951fd6c8ff49...` |
| Davis cold-target | `253 / 63 / 63` | `20,264 / 4,624 / 5,168` | `c0d76002d6cfdce2...` |
| KIBA cold-drug | `1,371 / 343 / 343` | `78,662 / 19,373 / 20,219` | `0b3a594b8e054211...` |
| KIBA cold-target | `153 / 38 / 38` | `78,764 / 18,344 / 21,146` | `e408c1...` |

### 4. Running Cold-Split Training, Baselines & Paired Inference

```bash
# Run SSCBDTA cold-split / controlled ablation locally (8 GB GPU with decoder Adam offload)
python supplement/fast_fit.py KIBA drug full --seed 2 --until 30

# Or run high-VRAM full-GPU fused Adam on A100/L4 (Colab)
python scripts/run_ablation_colab.py --repo-root . --results-root ./results --jobs KIBA:target:full --seed 2

# Reproduce matched GraphDTA (GIN) & MRBDTA baselines
python scripts/run_baselines_colab.py --models graphdta mrbdta --datasets DAVIS KIBA --axes drug target --seed 2

# Run group-level paired significance & R2.5 efficiency audit
python scripts/compute_paired_and_efficiency.py
```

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
├── results/                # Archived lightweight JSON results (baselines, SSCBDTA, ablations, audits)
├── config.json             # Reference model hyperparameters
├── environment.yml         # Conda environment specification
└── requirements.txt        # pip dependencies
```

---

## 📝 Citation

If you find this codebase, cold-split protocol, or audit utilities helpful in your research, please cite:

```bibtex
@article{zuo2026sscbdta,
  title   = {{SSCBDTA}: Prediction of Drug-Target Binding Affinity with Subword-Level Sequences and Multiple Cross-Attention Blocks},
  author  = {Zuo, Hai-Wei and Zhou, Peng-Cheng and Li, Xia and Li, Jia-Qi and Tang, Jia-Li and Zhang, Li and Wang, Shu-Hao},
  journal = {IEEE/ACM Transactions on Computational Biology and Bioinformatics},
  year    = {2026},
  note    = {Under major revision (Manuscript ID: TCBB-2026-09-0847)}
}
```
