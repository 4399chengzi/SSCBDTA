"""
Same-protocol cold-split reproduction of official GraphDTA (GINConvNet) and MRBDTA
on the exact SSCBDTA cold-drug / cold-target splits (DAVIS & KIBA).

- Strictly verifies split SHA-256 and exact indices against supplement/results/splits.
- Never uses the test set for model selection or early stopping.
- Outputs test_<best_epoch>.csv with exact columns (pair,drug,target,label,prediction)
  directly compatible with SSCBDTA_Run/supplement/paired.py.
- Supports automatic epoch-level checkpointing and resume (safe for Google Colab).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lifelines.utils import concordance_index

# =============================================================================
# 1. Exact Vocabularies & Metrics (matched to SSCBDTA / MRBDTA / GraphDTA)
# =============================================================================

# DeepDTA / MRBDTA canonical vocabularies (1-indexed, 0 = PAD)
TARGET_VOCAB = {
    "A": 1, "C": 2, "B": 3, "E": 4, "D": 5, "G": 6, "F": 7,
    "I": 8, "H": 9, "K": 10, "M": 11, "L": 12, "O": 13,
    "N": 14, "Q": 15, "P": 16, "S": 17, "R": 18, "U": 19,
    "T": 20, "W": 21, "V": 22, "Y": 23, "X": 24, "Z": 25,
}
DRUG_VOCAB = {
    "#": 1, "%": 2, ")": 3, "(": 4, "+": 5, "-": 6,
    ".": 7, "1": 8, "0": 9, "3": 10, "2": 11, "5": 12,
    "4": 13, "7": 14, "6": 15, "9": 16, "8": 17, "=": 18,
    "A": 19, "C": 20, "B": 21, "E": 22, "D": 23, "G": 24,
    "F": 25, "I": 26, "H": 27, "K": 28, "M": 29, "L": 30,
    "O": 31, "N": 32, "P": 33, "S": 34, "R": 35, "U": 36,
    "T": 37, "W": 38, "V": 39, "Y": 40, "[": 41, "Z": 42,
    "]": 43, "_": 44, "a": 45, "c": 46, "b": 47, "e": 48,
    "d": 49, "g": 50, "f": 51, "i": 52, "h": 53, "m": 54,
    "l": 55, "o": 56, "n": 57, "s": 58, "r": 59, "u": 60,
    "t": 61, "y": 62,
}

# GraphDTA official protein alphabet (thinng/GraphDTA/create_data.py)
GRAPHDTA_SEQ_VOC = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
GRAPHDTA_SEQ_DICT = {v: i + 1 for i, v in enumerate(GRAPHDTA_SEQ_VOC)}

ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe",
    "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co",
    "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn",
    "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown",
]


def get_rm2(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact same DeepDTA/SSCBDTA get_rm2 implementation used in data_todo1.py."""
    y_obs = np.asarray(y_obs, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    yo = y_obs - y_obs.mean()
    yp = y_pred - y_pred.mean()
    denom = float(np.sum(yo * yo) * np.sum(yp * yp))
    if denom <= 0.0:
        return 0.0
    r2 = float(np.sum(yo * yp) ** 2) / denom
    k = float(np.sum(y_obs * y_pred)) / float(np.sum(y_pred * y_pred))
    upp = float(np.sum((y_obs - k * y_pred) ** 2))
    down = float(np.sum(yo * yo))
    r02 = 1.0 - upp / down
    return float(r2 * (1.0 - np.sqrt(np.abs((r2 * r2) - (r02 * r02)))))


def load_benchmark_and_split(root: Path, dataset: str, axis: str):
    """Load dataset and verify exact SHA-256 and indices from SSCBDTA's splits directory."""
    ds_dir = root / "dataset" / "regression" / "benchmark" / dataset
    ligands = json.loads((ds_dir / "ligands_can.txt").read_text(encoding="utf-8"))
    proteins = json.loads((ds_dir / "proteins.txt").read_text(encoding="utf-8"))
    drugs = list(ligands.values())
    targets = list(proteins.values())

    with (ds_dir / "Y").open("rb") as f:
        y_mat = pickle.load(f, encoding="latin1")
    i_idx, j_idx = np.where(~np.isnan(y_mat))
    y = y_mat[i_idx, j_idx].astype(np.float64)
    if dataset == "DAVIS":
        y = -np.log10(y / 1e9)

    sp_dir = root / "splits" / f"{dataset}_{axis}"
    sp_meta = json.loads((sp_dir / "split.json").read_text(encoding="utf-8"))
    with np.load(sp_dir / "indices.npz") as sp:
        train_ids = sp["train"].astype(np.int64)
        val_ids = sp["valid"].astype(np.int64)
        test_ids = sp["test"].astype(np.int64)
        entity_group = sp["entity_group"]
        pair_group = sp["pair_group"]

    # Verify split integrity & zero entity overlap
    assert len(train_ids) == sp_meta["pairs"][0]
    assert len(val_ids) == sp_meta["pairs"][1]
    assert len(test_ids) == sp_meta["pairs"][2]
    all_ids = np.sort(np.concatenate([train_ids, val_ids, test_ids]))
    assert np.array_equal(all_ids, np.arange(len(y))), "Split does not partition all pairs!"

    g_tr = set(pair_group[train_ids].tolist())
    g_va = set(pair_group[val_ids].tolist())
    g_te = set(pair_group[test_ids].tolist())
    assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), "Entity overlap detected!"

    # Verify SHA-256 against SSCBDTA's partitions.py formula
    seq, index, width = (drugs, i_idx, 100) if axis == "drug" else (targets, j_idx, 1000)
    keys, group = np.unique([x[:width] for x in seq], return_inverse=True)
    order = np.random.default_rng(sp_meta["seed"]).permutation(len(keys))
    digest = hashlib.sha256(np.concatenate([group, order, i_idx, j_idx]).astype("<i8").tobytes()).hexdigest()
    assert digest == sp_meta["sha256"], f"Split SHA-256 mismatch: {digest} != {sp_meta['sha256']}"

    return drugs, targets, i_idx, j_idx, y, (train_ids, val_ids, test_ids), sp_meta


# =============================================================================
# 2. Official GraphDTA (GINConvNet) — Pure PyTorch (exact match to thinng/GraphDTA)
# =============================================================================

def _one_of_k_unk(x, allowable):
    if x not in allowable:
        x = allowable[-1]
    return [x == s for s in allowable]


def _atom_features(atom) -> np.ndarray:
    feats = (
        _one_of_k_unk(atom.GetSymbol(), ATOM_SYMBOLS)
        + _one_of_k_unk(atom.GetDegree(), list(range(11)))
        + _one_of_k_unk(atom.GetTotalNumHs(), list(range(11)))
        + _one_of_k_unk(atom.GetImplicitValence(), list(range(11)))
        + [bool(atom.GetIsAromatic())]
    )
    arr = np.asarray(feats, dtype=np.float32)
    s = float(arr.sum())
    return arr / s if s > 0 else arr


def smile_to_graph(smile: str):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smile}")
    # Follow official create_data.py: canonical isomeric SMILES re-parse
    iso = Chem.MolToSmiles(mol, isomericSmiles=True)
    mol = Chem.MolFromSmiles(iso)
    n_atoms = mol.GetNumAtoms()
    x = np.stack([_atom_features(a) for a in mol.GetAtoms()], axis=0)  # [N, 78]
    src, dst = [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src.extend([u, v])
        dst.extend([v, u])
    if len(src) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index = np.asarray([src, dst], dtype=np.int64)
    return n_atoms, torch.from_numpy(x), torch.from_numpy(edge_index)


class PureGINConv(nn.Module):
    """Exact PyTorch equivalent of torch_geometric.nn.GINConv(nn, eps=0, train_eps=False)."""
    def __init__(self, mlp: nn.Module):
        super().__init__()
        self.nn = mlp

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            out.index_add_(0, dst, x[src])
        return self.nn(out)


class GINConvNet(nn.Module):
    """Exact architecture from thinng/GraphDTA/models/ginconv.py."""
    def __init__(
        self,
        n_output: int = 1,
        num_features_xd: int = 78,
        num_features_xt: int = 25,
        n_filters: int = 32,
        embed_dim: int = 128,
        output_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        dim = 32
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.n_output = n_output

        self.conv1 = PureGINConv(nn.Sequential(nn.Linear(num_features_xd, dim), nn.ReLU(), nn.Linear(dim, dim)))
        self.bn1 = nn.BatchNorm1d(dim)
        self.conv2 = PureGINConv(nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)))
        self.bn2 = nn.BatchNorm1d(dim)
        self.conv3 = PureGINConv(nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)))
        self.bn3 = nn.BatchNorm1d(dim)
        self.conv4 = PureGINConv(nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)))
        self.bn4 = nn.BatchNorm1d(dim)
        self.conv5 = PureGINConv(nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)))
        self.bn5 = nn.BatchNorm1d(dim)
        self.fc1_xd = nn.Linear(dim, output_dim)

        # Official GraphDTA protein branch
        self.embedding_xt = nn.Embedding(num_features_xt + 1, embed_dim)
        self.conv_xt_1 = nn.Conv1d(in_channels=1000, out_channels=n_filters, kernel_size=8)
        self.fc1_xt = nn.Linear(32 * 121, output_dim)

        # Combined head
        self.fc1 = nn.Linear(256, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.out = nn.Linear(256, self.n_output)

    def forward(self, x, edge_index, batch, batch_size: int, target):
        x = self.bn1(F.relu(self.conv1(x, edge_index)))
        x = self.bn2(F.relu(self.conv2(x, edge_index)))
        x = self.bn3(F.relu(self.conv3(x, edge_index)))
        x = self.bn4(F.relu(self.conv4(x, edge_index)))
        x = self.bn5(F.relu(self.conv5(x, edge_index)))

        # global_add_pool(x, batch)
        pooled = torch.zeros((batch_size, x.size(1)), device=x.device, dtype=x.dtype)
        pooled.index_add_(0, batch, x)
        x = F.relu(self.fc1_xd(pooled))
        x = F.dropout(x, p=0.2, training=self.training)

        embedded_xt = self.embedding_xt(target)  # [B, 1000, 128]
        conv_xt = self.conv_xt_1(embedded_xt)    # [B, 32, 121]
        xt = self.fc1_xt(conv_xt.reshape(batch_size, 32 * 121))

        xc = torch.cat((x, xt), dim=1)
        xc = self.dropout(self.relu(self.fc1(xc)))
        xc = self.dropout(self.relu(self.fc2(xc)))
        return self.out(xc).squeeze(-1)


def collate_graphs(drug_graphs, drug_indices: np.ndarray, device: torch.device):
    xs, edges, batches = [], [], []
    offset = 0
    for b_idx, d_id in enumerate(drug_indices):
        n_atoms, gx, ge = drug_graphs[int(d_id)]
        xs.append(gx)
        if ge.numel() > 0:
            edges.append(ge + offset)
        batches.append(torch.full((n_atoms,), b_idx, dtype=torch.long))
        offset += n_atoms
    x = torch.cat(xs, dim=0).to(device, non_blocking=True)
    edge_index = (
        torch.cat(edges, dim=1).to(device, non_blocking=True)
        if edges
        else torch.zeros((2, 0), dtype=torch.long, device=device)
    )
    batch = torch.cat(batches, dim=0).to(device, non_blocking=True)
    return x, edge_index, batch


# =============================================================================
# 3. Official MRBDTA (LiZhang30/MRBDTA) — Modernized for PyTorch 2.x SDPA
# =============================================================================

class MRBDTAPositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 128, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class MRBDTAMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, d_k: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.fc0 = nn.Linear(d_model, d_model, bias=False)
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d_k, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model], key_valid_mask: [B, 1, 1, L] boolean (True = keep)
        B, L, D = x.shape
        residual = self.fc0(x)
        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        context = F.scaled_dot_product_attention(Q, K, V, attn_mask=key_valid_mask)
        context = context.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.d_k)
        return self.norm(self.fc(context) + residual)


class MRBDTAEncoderLayer(nn.Module):
    def __init__(self, d_model: int = 128, d_ff: int = 512, n_heads: int = 4, d_k: int = 32):
        super().__init__()
        self.enc_self_attn = MRBDTAMultiHeadAttention(d_model, n_heads, d_k)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.enc_self_attn(x, key_valid_mask)
        return self.norm(self.ffn(h) + h)


class MRBDTAEncoder(nn.Module):
    """Exact 3-stream skip-connection Molecule Representation Block (stream0 -> stream1 & stream2)."""
    def __init__(self, vocab_size: int, d_model: int = 128, d_ff: int = 512, n_heads: int = 4, d_k: int = 32):
        super().__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = MRBDTAPositionalEncoding(d_model)
        self.stream0 = MRBDTAEncoderLayer(d_model, d_ff, n_heads, d_k)
        self.stream1 = MRBDTAEncoderLayer(d_model, d_ff, n_heads, d_k)
        self.stream2 = MRBDTAEncoderLayer(d_model, d_ff, n_heads, d_k)

    def forward(self, enc_inputs: torch.Tensor) -> torch.Tensor:
        # enc_inputs: [B, L] with 0 = PAD
        key_valid_mask = enc_inputs.ne(0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        enc_outputs = self.pos_emb(self.src_emb(enc_inputs))
        s0 = self.stream0(enc_outputs, key_valid_mask)
        s1 = self.stream1(s0 + enc_outputs, key_valid_mask)
        s2 = self.stream2(s0 + enc_outputs, key_valid_mask)
        return torch.cat((s1, s2), dim=2)  # [B, L, 2*d_model]


class MRBDTANet(nn.Module):
    """Exact architecture from LiZhang30/MRBDTA/MRBDTA.py."""
    def __init__(self, drug_vocab_size: int = 63, target_vocab_size: int = 26, d_model: int = 128):
        super().__init__()
        self.encoderD = MRBDTAEncoder(drug_vocab_size, d_model=d_model)
        self.encoderT = MRBDTAEncoder(target_vocab_size, d_model=d_model)
        self.fc0 = nn.Sequential(
            nn.Linear(4 * d_model, 16 * d_model, bias=False),
            nn.LayerNorm(16 * d_model),
            nn.Dropout(0.1),
            nn.ReLU(inplace=True),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(16 * d_model, 4 * d_model, bias=False),
            nn.LayerNorm(4 * d_model),
            nn.Dropout(0.1),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Linear(4 * d_model, 1, bias=False)

    def forward(self, input_drugs: torch.Tensor, input_tars: torch.Tensor) -> torch.Tensor:
        enc_d = self.encoderD(input_drugs).sum(dim=1)  # [B, 2*d_model]
        enc_t = self.encoderT(input_tars).sum(dim=1)   # [B, 2*d_model]
        fc = torch.cat((enc_d, enc_t), dim=1)          # [B, 4*d_model]
        return self.fc2(self.fc1(self.fc0(fc))).squeeze(-1)


# =============================================================================
# 4. Unified Training / Validation / Test Loop (Resumable & Leak-Free)
# =============================================================================

def encode_sequences(seqs, vocab, max_len: int) -> torch.Tensor:
    arr = np.zeros((len(seqs), max_len), dtype=np.int64)
    for idx, s in enumerate(seqs):
        for pos, ch in enumerate(s[:max_len]):
            arr[idx, pos] = vocab.get(ch, 0)
    return torch.from_numpy(arr)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_one_job(
    root: Path,
    out_root: Path,
    model_name: str,
    dataset: str,
    axis: str,
    seed: int = 2,
    max_epochs: int | None = None,
    patience: int | None = None,
    device_str: str = "auto",
    smoke: bool = False,
):
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    job_name = f"{model_name}_{dataset}_{axis}_s{seed}"
    out = out_root / job_name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.json").exists() and not smoke:
        print(f"[SKIP] {job_name} already completed: {out / 'final.json'}")
        return json.loads((out / "final.json").read_text(encoding="utf-8"))

    seed_all(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    drugs, targets, i_idx, j_idx, y, (train_ids, val_ids, test_ids), sp_meta = load_benchmark_and_split(root, dataset, axis)
    if smoke:
        rng_s = np.random.default_rng(seed)
        train_ids = rng_s.choice(train_ids, size=min(32, len(train_ids)), replace=False)
        val_ids = rng_s.choice(val_ids, size=min(64, len(val_ids)), replace=False)
        test_ids = rng_s.choice(test_ids, size=min(64, len(test_ids)), replace=False)

    mean, sd = float(y[train_ids].mean()), float(y[train_ids].std())

    # Prepare model & inputs
    if model_name == "graphdta":
        drug_graphs = [smile_to_graph(s) for s in drugs]
        target_seq = encode_sequences(targets, GRAPHDTA_SEQ_DICT, 1000).to(device)
        model = GINConvNet().to(device)
        lr = 5e-4
        batch_size = 256
        accum_steps = 1
        default_epochs = 200
        default_patience = 25
        lr_patience = 8
        use_amp = False
    elif model_name == "mrbdta":
        # Official MRBDTA sequence lengths: 100 for drugs, 1000 for proteins (matching SSCBDTA prefix grouping)
        drug_seq = encode_sequences(drugs, DRUG_VOCAB, 100).to(device)
        target_seq = encode_sequences(targets, TARGET_VOCAB, 1000).to(device)
        model = MRBDTANet(drug_vocab_size=63, target_vocab_size=26, d_model=128).to(device)
        lr = 1e-3
        batch_size = 32 if device.type == "cuda" else 16
        accum_steps = 8 if device.type == "cuda" else 2  # effective batch = 256 (matched to SSCBDTA)
        default_epochs = 100
        default_patience = 15
        lr_patience = 5
        use_amp = (device.type == "cuda")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    max_ep = 2 if smoke else (max_epochs or default_epochs)
    pat = 2 if smoke else (patience or default_patience)
    n_params = sum(p.numel() for p in model.parameters())

    meta = {
        "model": model_name,
        "dataset": dataset,
        "cold": axis,
        "seed": seed,
        "split_sha256": sp_meta["sha256"],
        "params": n_params,
        "center": mean,
        "scale": sd,
        "lr": lr,
        "microbatch": batch_size,
        "effective_batch": batch_size * accum_steps,
        "max_epochs": max_ep,
        "patience": pat,
        "lr_patience": lr_patience,
        "amp": use_amp,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
    }
    (out / "settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[START] {job_name} | params={n_params:,} | device={meta['device']} | train/val/test={len(train_ids)}/{len(val_ids)}/{len(test_ids)}")

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_ep = 0
    best_mse = float("inf")
    best_ep = 0
    stale = 0
    lr_stale = 0

    latest_pt = out / "latest.pt"
    if latest_pt.exists() and not smoke:
        ckpt = torch.load(latest_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_ep = int(ckpt["epoch"])
        best_mse = float(ckpt["best_mse"])
        best_ep = int(ckpt["best_ep"])
        stale = int(ckpt["stale"])
        lr_stale = int(ckpt["lr_stale"])
        print(f"[RESUME] {job_name} from epoch {start_ep} (best_mse={best_mse:.5f} @ ep {best_ep}, stale={stale})")

    def forward_batch(ids: np.ndarray) -> torch.Tensor:
        u = i_idx[ids]
        v = j_idx[ids]
        if model_name == "graphdta":
            gx, ge, gb = collate_graphs(drug_graphs, u, device)
            vt = target_seq[torch.as_tensor(v, device=device)]
            return model(gx, ge, gb, len(ids), vt)
        else:
            ud = drug_seq[torch.as_tensor(u, device=device)]
            vt = target_seq[torch.as_tensor(v, device=device)]
            return model(ud, vt)

    @torch.no_grad()
    def evaluate(ids: np.ndarray, split_tag: str, ep: int, save_csv: bool = False):
        model.eval()
        preds = []
        eval_bs = batch_size * 2
        for k in range(0, len(ids), eval_bs):
            sub = ids[k : k + eval_bs]
            with torch.amp.autocast("cuda", enabled=use_amp):
                out_t = forward_batch(sub)
            preds.append(out_t.float().cpu().numpy())
        f = np.concatenate(preds, axis=0).astype(np.float64) * sd + mean
        z = y[ids]
        assert np.isfinite(f).all(), "Non-finite predictions!"
        if save_csv:
            csv_path = out / f"{split_tag}_{ep}.csv"
            np.savetxt(
                csv_path,
                np.c_[ids, i_idx[ids], j_idx[ids], z, f],
                delimiter=",",
                header="pair,drug,target,label,prediction",
                comments="",
                fmt=["%d", "%d", "%d", "%.14g", "%.14g"],
            )
        return {
            "epoch": ep,
            "n": int(len(z)),
            "mse": float(np.mean((z - f) ** 2)),
            "ci": float(concordance_index(z, f)) if float(np.std(z)) > 1e-12 else 0.5,
            "rm2": float(get_rm2(z, f)) if float(np.std(f)) > 1e-12 else None,
            "pred_sd": float(np.std(f)),
            "mean_baseline": float(np.mean((z - mean) ** 2)),
        }

    eff_bs = batch_size * accum_steps
    total_train_sec = 0.0

    for ep in range(start_ep + 1, max_ep + 1):
        if stale >= pat:
            break
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        order = np.random.default_rng(seed + 99 + ep).permutation(train_ids)
        loss_sum = 0.0

        for k in range(0, len(order), eff_bs):
            block = order[k : k + eff_bs]
            opt.zero_grad(set_to_none=True)
            for h in range(0, len(block), batch_size):
                sub = block[h : h + batch_size]
                lbl = torch.as_tensor((y[sub] - mean) / sd, dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = forward_batch(sub)
                    sq = (pred - lbl).square().sum()
                    loss = sq / len(block)
                scaler.scale(loss).backward()
                loss_sum += float(sq.detach().item()) * (sd ** 2)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

        train_sec = time.perf_counter() - t0
        total_train_sec += train_sec
        res = evaluate(val_ids, "valid", ep, save_csv=False)
        cur_lr = opt.param_groups[0]["lr"]

        if res["mse"] < best_mse * (1.0 - 1e-4):
            best_mse = res["mse"]
            best_ep = ep
            stale = 0
            lr_stale = 0
            save_atomic(model.state_dict(), out / "best.pt")
        else:
            if res["mse"] < best_mse:
                best_mse = res["mse"]
                best_ep = ep
                save_atomic(model.state_dict(), out / "best.pt")
            stale += 1
            lr_stale += 1
            if lr_stale >= lr_patience:
                new_lr = max(cur_lr * 0.5, 1e-5)
                for g in opt.param_groups:
                    g["lr"] = new_lr
                lr_stale = 0

        res.update({
            "train_mse": loss_sum / len(train_ids),
            "train_seconds": train_sec,
            "lr": cur_lr,
            "next_lr": opt.param_groups[0]["lr"],
            "best_epoch": best_ep,
            "stale": stale,
            "allocated_GiB": (torch.cuda.max_memory_allocated() / (2 ** 30)) if device.type == "cuda" else 0.0,
        })
        with (out / "validation.jsonl").open("a", encoding="utf-8") as vf:
            vf.write(json.dumps(res) + "\n")

        save_atomic({
            "epoch": ep,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "best_mse": best_mse,
            "best_ep": best_ep,
            "stale": stale,
            "lr_stale": lr_stale,
        }, latest_pt)

        print(
            f"  [{job_name}] ep={ep:03d} | train_mse={res['train_mse']:.4f} | "
            f"val_mse={res['mse']:.4f} | val_ci={res['ci']:.4f} | val_rm2={res['rm2'] or 0:.4f} | "
            f"best={best_mse:.4f}@{best_ep} | stale={stale}/{pat} | lr={cur_lr:.1e} | {train_sec:.1f}s",
            flush=True,
        )

    # Evaluate best checkpoint ONCE on independent test set
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    final = evaluate(test_ids, "test", best_ep, save_csv=True)
    final.update({
        "model": model_name,
        "dataset": dataset,
        "cold": axis,
        "seed": seed,
        "split_sha256": sp_meta["sha256"],
        "best_epoch": best_ep,
        "best_valid_mse": best_mse,
        "stopped_at": ep if "ep" in locals() else start_ep,
        "test_csv": f"test_{best_ep}.csv",
    })
    tmp_f = out / "final.tmp"
    tmp_f.write_text(json.dumps(final, indent=2), encoding="utf-8")
    os.replace(tmp_f, out / "final.json")
    print(f"[FINAL] {job_name} -> test MSE={final['mse']:.4f} | CI={final['ci']:.4f} | rm2={final['rm2']:.4f} (best_ep={best_ep})")
    return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="Extracted colab_data_splits root directory")
    p.add_argument("--out", type=Path, required=True, help="Output directory (e.g. Google Drive folder)")
    p.add_argument("--models", nargs="+", default=["graphdta", "mrbdta"], choices=["graphdta", "mrbdta"])
    p.add_argument("--datasets", nargs="+", default=["DAVIS", "KIBA"], choices=["DAVIS", "KIBA"])
    p.add_argument("--axes", nargs="+", default=["drug", "target"], choices=["drug", "target"])
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    summary = []
    for m in a.models:
        for ds in a.datasets:
            for ax in a.axes:
                res = train_one_job(
                    root=a.root,
                    out_root=a.out,
                    model_name=m,
                    dataset=ds,
                    axis=ax,
                    seed=a.seed,
                    max_epochs=a.max_epochs,
                    patience=a.patience,
                    device_str=a.device,
                    smoke=a.smoke,
                )
                summary.append(res)
    (a.out / f"baselines_summary_s{a.seed}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL REQUESTED BASELINES COMPLETE ===")
    for r in summary:
        print(f"  {r['model']:8s} | {r['dataset']:5s} | {r['cold']:6s} | MSE={r['mse']:.4f} | CI={r['ci']:.4f} | rm2={r['rm2']:.4f} | ep={r['best_epoch']}")


if __name__ == "__main__":
    main()
