"""
EEG Seizure Classifier with BEMA-Guided Low-Rank Decomposition
===============================================================
Dataset : CHB-MIT Scalp EEG  (https://physionet.org/content/chbmit/1.0.0/)
Backbone: 1D CNN  →  MLPHead (fc1 / fc2a+fc2b / fc3)
Compression: BEMA (Bulk Eigenvalue Matching Analysis) SVD decomposition
Comparison : L1 unstructured pruning

Overfitting fixes applied:
  1. WeightedRandomSampler handles class imbalance (no double-weighting)
  2. Early stopping based on val F1 (not val_acc)
  3. Moderate dropout throughout CNN and MLP head
  4. Label smoothing (0.1)
  5. LR 5e-4 + linear warmup before cosine annealing
  6. EEG data augmentation (Gaussian noise + random channel dropout)

Directory layout expected:
    chb-mit/
        chb01/
            chb01_01.edf
            chb01_03.edf
            chb01_03.edf.seizures
            ...
"""

import os
import re
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
import torch.nn.utils.prune as prune

import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score

import mne


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

device = get_device()
print("Using device:", device)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class CFG:
    data_root:           str   = "./chb-mit"
    batch_size:          int   = 64
    num_workers:         int   = 0
    epochs:              int   = 30
    lr:                  float = 5e-4
    weight_decay:        float = 1e-3
    warmup_epochs:       int   = 3
    patience:            int   = 7
    label_smoothing:     float = 0.1
    finetune_epochs:     int   = 5
    finetune_lr:         float = 1e-4

    # EEG window
    window_sec:          float = 4.0
    stride_sec:          float = 1.0
    fs:                  int   = 256

    # Bandpass filter
    filt_low:            float = 0.5
    filt_high:           float = 40.0

    # Model
    n_channels:          int   = 23
    cnn_out_features:    int   = 512
    head_width:          int   = 256
    fc2_rank:            int   = 64
    bema_min_rank_frac:  float = 0.10

cfg = CFG()

os.makedirs("figures",     exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)
ckpt_path    = "checkpoints/eeg_cnn_best.pt"
ft_ckpt_path = "checkpoints/eeg_bema_finetuned.pt"

num_classes = 2


# ---------------------------------------------------------------------------
# EEG Augmentation (training only)
# ---------------------------------------------------------------------------
class EEGAugment(nn.Module):
    def __init__(self, noise_std: float = 0.02, ch_drop_prob: float = 0.3):
        super().__init__()
        self.noise_std    = noise_std
        self.ch_drop_prob = ch_drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.noise_std * torch.randn_like(x)
        if torch.rand(1).item() < self.ch_drop_prob:
            ch = torch.randint(0, x.shape[0], (1,)).item()
            x  = x.clone()
            x[ch] = 0.0
        return x


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------
class NormalizePerChannel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu  = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp(min=1e-6)
        return (x - mu) / std

normalize = NormalizePerChannel()
augment   = EEGAugment(noise_std=0.02, ch_drop_prob=0.3)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CHBMITDataset(Dataset):
    def __init__(self, edf_files, window_sec=4.0, stride_sec=1.0,
                 fs=256, filt_low=0.5, filt_high=40.0, training: bool = False):
        self.window    = int(window_sec * fs)
        self.stride    = int(stride_sec * fs)
        self.fs        = fs
        self.filt_low  = filt_low
        self.filt_high = filt_high
        self.training  = training
        self.samples   = []
        self._cache    = {}

        for edf_path in edf_files:
            self._index_file(Path(edf_path))

        labels = [s[2] for s in self.samples]
        n_seiz = sum(labels)
        n_norm = len(labels) - n_seiz
        print(f"  → {len(self.samples):,} windows  "
              f"[seizure={n_seiz:,}  normal={n_norm:,}  "
              f"ratio≈1:{n_norm // max(n_seiz, 1)}]")

    def _parse_seizures_file(self, path: Path):
        try:
            text = path.read_text()
            starts, ends = [], []
            for line in text.splitlines():
                low = line.strip().lower()
                if 'start' in low:
                    nums = re.findall(r'\d+', low)
                    if nums:
                        starts.append(int(nums[-1]))
                elif 'end' in low:
                    nums = re.findall(r'\d+', low)
                    if nums:
                        ends.append(int(nums[-1]))
            if starts and ends:
                return list(zip(starts, ends))
        except UnicodeDecodeError:
            pass

        try:
            import wfdb
            record = str(path).replace('.edf.seizures', '')
            ann    = wfdb.rdann(record, extension='edf.seizures')
            starts = ann.sample[0::2] / self.fs
            ends   = ann.sample[1::2] / self.fs
            return list(zip(starts.tolist(), ends.tolist()))
        except Exception as e:
            print(f"    WARNING: could not parse {path.name}: {e}")
            return []

    def _index_file(self, edf_path: Path):
        if not edf_path.exists():
            return
        try:
            raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
            raw.filter(l_freq=self.filt_low, h_freq=self.filt_high, verbose="ERROR")
        except Exception as e:
            print(f"    WARNING: could not open {edf_path.name}: {e}")
            return

        n_samples    = int(raw.n_times)
        seizure_mask = np.zeros(n_samples, dtype=bool)

        sz_file = Path(str(edf_path) + '.seizures')
        if sz_file.exists():
            for s_sec, e_sec in self._parse_seizures_file(sz_file):
                s_idx = int(s_sec * self.fs)
                e_idx = min(int(e_sec * self.fs), n_samples)
                seizure_mask[s_idx:e_idx] = True

        for start in range(0, n_samples - self.window + 1, self.stride):
            label = int(seizure_mask[start : start + self.window].any())
            self.samples.append((edf_path, start, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        edf_path, start, label = self.samples[idx]

        if edf_path not in self._cache:
            raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
            self._cache[edf_path] = raw.get_data()[:cfg.n_channels]

        data = self._cache[edf_path][:, start : start + self.window]

        if data.shape[1] < self.window:
            data = np.pad(data, ((0, 0), (0, self.window - data.shape[1])))

        x = torch.tensor(data, dtype=torch.float32)
        x = normalize(x)

        if self.training:
            x = augment(x)

        return x, label

    @property
    def classes(self):
        return ["non_seizure", "seizure"]


# ---------------------------------------------------------------------------
# Weighted sampler
# ---------------------------------------------------------------------------
def make_weighted_sampler(dataset: CHBMITDataset) -> WeightedRandomSampler:
    labels       = np.array([s[2] for s in dataset.samples])
    class_counts = np.bincount(labels)
    weights      = 1.0 / class_counts[labels]
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.float),
        num_samples=len(weights),
        replacement=True,
    )


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def build_criterion() -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class EEGNet1D(nn.Module):
    def __init__(self, n_channels: int = 23, out_features: int = 512):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(n_channels, 64,  kernel_size=25, stride=2, padding=12),
            nn.BatchNorm1d(64),  nn.ELU(), nn.Dropout(0.25),

            nn.Conv1d(64,  128, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(128), nn.ELU(), nn.Dropout(0.25),

            nn.Conv1d(128, 256, kernel_size=7,  stride=2, padding=3),
            nn.BatchNorm1d(256), nn.ELU(), nn.Dropout(0.30),

            nn.Conv1d(256, out_features, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(out_features), nn.ELU(), nn.Dropout(0.30),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.temporal(x)).squeeze(-1)


class MLPHead(nn.Module):
    def __init__(self, in_features: int, m: int,
                 num_classes: int, fc2_rank: int):
        super().__init__()
        self.fc1   = nn.Linear(in_features, m)
        self.act1  = nn.ReLU()
        self.drop1 = nn.Dropout(0.30)
        self.fc2a  = nn.Linear(m, fc2_rank, bias=False)
        self.fc2b  = nn.Linear(fc2_rank, m)
        self.act2  = nn.ReLU()
        self.drop2 = nn.Dropout(0.30)
        self.fc3   = nn.Linear(m, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act1(self.fc1(x)))
        x = self.drop2(self.act2(self.fc2b(self.fc2a(x))))
        return self.fc3(x)


class EEGClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.fc       = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone(x))


def build_model() -> EEGClassifier:
    backbone = EEGNet1D(cfg.n_channels, cfg.cnn_out_features)
    head     = MLPHead(cfg.cnn_out_features, cfg.head_width,
                       num_classes, cfg.fc2_rank)
    return EEGClassifier(backbone, head).to(device)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def count_params(module: nn.Module, nonzero_only: bool = False) -> int:
    total = 0
    for p in module.parameters():
        if p is None:
            continue
        total += (int(torch.count_nonzero(p).item())
                  if nonzero_only else p.numel())
    return total


def evaluate_model(m: nn.Module, loader: DataLoader) -> float:
    m.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds    = m(x).argmax(1)
            correct += (preds == y).sum().item()
            total   += y.numel()
    return correct / total if total > 0 else 0.0


def evaluate_seizure(m: nn.Module, loader: DataLoader) -> dict:
    m.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y   = x.to(device), y.to(device)
            logits  = m(x)
            probs   = torch.softmax(logits, dim=1)[:, 1]
            preds   = logits.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    acc = float(np.mean(all_preds == all_labels))
    f1  = float(f1_score(all_labels, all_preds, zero_division=0))
    try:
        auroc = float(roc_auc_score(all_labels, all_probs))
    except ValueError:
        auroc = float("nan")

    return {"acc": acc, "f1": f1, "auroc": auroc}


def fresh_model() -> EEGClassifier:
    m = build_model()
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    return m.to(device)


def summarize_param_counts(m: nn.Module, label: str = ""):
    total = count_params(m)
    back  = count_params(m.backbone)

    def shape(layer):
        if isinstance(layer, nn.Linear):
            return f"{layer.in_features}→{layer.out_features}"
        elif isinstance(layer, nn.Sequential):
            first = layer[0]
            last  = layer[-1]
            if hasattr(first, 'in_features') and hasattr(last, 'out_features'):
                return f"{first.in_features}→[{first.out_features}]→{last.out_features}"
        return "?"

    title = f"=== PARAMETER COUNT{' — ' + label if label else ''} ==="
    print(f"\n{title}")
    print(f"  Total model             : {total:>12,}")
    print(f"    Backbone (1D CNN)     : {back:>12,}")
    for ln in ["fc1", "fc2a", "fc2b", "fc3"]:
        lay = getattr(m.fc, ln)
        print(f"    {ln} ({shape(lay):<22}): {count_params(lay):>10,}")


# ===========================================================================
# BEMA
# ===========================================================================

def marchenko_pastur_pdf(sigma2, gamma, s_min, s_max, n_points=500):
    lam_minus = sigma2 * (1.0 - np.sqrt(gamma)) ** 2
    lam_plus  = sigma2 * (1.0 + np.sqrt(gamma)) ** 2
    lam = np.linspace(max(s_min, lam_minus * 0.5),
                      min(s_max, lam_plus  * 1.5), n_points)
    inside  = np.clip((lam_plus - lam) * (lam - lam_minus), 0.0, None)
    denom   = 2.0 * np.pi * sigma2 * gamma * np.clip(lam, 1e-12, None)
    density = np.sqrt(inside) / denom
    density[lam < lam_minus] = 0.0
    density[lam > lam_plus]  = 0.0
    return lam, density


def estimate_mp_sigma2(eigenvalues, gamma, n_grid=200):
    trim_frac = 0.20
    n_trim    = max(1, int(len(eigenvalues) * (1.0 - trim_frac)))
    bulk      = np.sort(eigenvalues)[:n_trim]

    sigma2_candidates = np.linspace(1e-6, float(np.mean(bulk)) * 3, n_grid)
    best_sigma2, best_loss = sigma2_candidates[0], float("inf")

    hist_bins  = max(20, n_trim // 5)
    hist_range = (float(bulk.min()) * 0.9, float(bulk.max()) * 1.1)
    emp_hist, bin_edges = np.histogram(bulk, bins=hist_bins,
                                        range=hist_range, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    for s2 in sigma2_candidates:
        lp = s2 * (1.0 + np.sqrt(gamma)) ** 2
        lm = s2 * (1.0 - np.sqrt(gamma)) ** 2
        inside  = np.clip((lp - bin_centers) * (bin_centers - lm), 0.0, None)
        denom   = 2.0 * np.pi * s2 * gamma * np.clip(bin_centers, 1e-12, None)
        mp_dens = np.sqrt(inside) / denom
        mp_dens[bin_centers < lm] = 0.0
        mp_dens[bin_centers > lp] = 0.0
        mp_area = float(np.trapezoid(mp_dens, bin_centers))
        if mp_area > 0:
            mp_dens = (mp_dens / mp_area
                       * float(np.sum(emp_hist)
                                * (bin_edges[1] - bin_edges[0])))
        loss = float(np.sum((emp_hist - mp_dens) ** 2))
        if loss < best_loss:
            best_loss, best_sigma2 = loss, s2

    return float(best_sigma2)


@torch.no_grad()
def bema_threshold(layer: nn.Linear, plot: bool = False,
                   layer_name: str = ""):
    W = layer.weight.detach().cpu().float()
    m, n = W.shape
    if m > n:
        W = W.T
        m, n = W.shape

    sv          = torch.linalg.svdvals(W).numpy()
    eigenvalues = sv ** 2 / n
    gamma       = m / n
    sigma2      = estimate_mp_sigma2(eigenvalues, gamma)
    lam_plus    = sigma2 * (1.0 + np.sqrt(gamma)) ** 2
    sv_threshold = float(np.sqrt(lam_plus * n))

    n_signal = int((sv > sv_threshold).sum())
    n_noise  = int((sv <= sv_threshold).sum())
    print(f"  BEMA [{layer_name}] σ²={sigma2:.6f}  λ+={lam_plus:.6f}  "
          f"sv_thresh={sv_threshold:.6f}  signal={n_signal}  "
          f"noise={n_noise}/{len(sv)}")

    if plot:
        _plot_bema(eigenvalues, sigma2, gamma, lam_plus, layer_name)

    return sv_threshold, sigma2, sv


def _plot_bema(eigenvalues, sigma2, gamma, lam_plus, layer_name):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(eigenvalues, bins=40, density=True, alpha=0.6,
            color="steelblue", label="Empirical eigenvalues")
    lam, mp_pdf = marchenko_pastur_pdf(sigma2, gamma,
                                        eigenvalues.min(), eigenvalues.max())
    ax.plot(lam, mp_pdf, "r-", lw=2, label=f"MP fit  σ²={sigma2:.5f}")
    ax.axvline(lam_plus, color="orange", lw=2, ls="--",
               label=f"λ+ = {lam_plus:.5f}")
    ax.set_title(f"BEMA: {layer_name}")
    ax.set_xlabel("Eigenvalue  λ = sv² / n")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    fname = f"figures/bema_{layer_name}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  BEMA plot saved → {fname}")


@torch.no_grad()
def bema_decompose(layer: nn.Linear, plot: bool = False,
                   layer_name: str = "",
                   min_rank_frac: float = 0.10):
    sv_threshold, _, _ = bema_threshold(layer, plot=plot,
                                         layer_name=layer_name)

    W    = layer.weight.data.cpu().float()
    m, n = W.shape
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)

    signal_mask = S > sv_threshold
    n_signal    = int(signal_mask.sum().item())

    min_rank = max(1, int(len(S) * min_rank_frac))
    if n_signal < min_rank:
        print(f"  [{layer_name}] rank {n_signal} < floor {min_rank}"
              f" — raising to floor")
        n_signal    = min_rank
        signal_mask = torch.zeros(len(S), dtype=torch.bool)
        signal_mask[:n_signal] = True

    n_noise  = len(S) - n_signal
    S_sqrt   = torch.sqrt(S[signal_mask])
    W_inner  = S_sqrt.unsqueeze(1) * Vh[signal_mask, :]
    W_outer  = U[:, signal_mask]   * S_sqrt.unsqueeze(0)
    r        = n_signal

    dtype, dev = layer.weight.dtype, layer.weight.device
    has_bias   = (layer.bias is not None)

    layer_inner        = nn.Linear(n, r, bias=False)
    layer_inner.weight = nn.Parameter(W_inner.to(dtype=dtype))

    layer_outer        = nn.Linear(r, m, bias=has_bias)
    layer_outer.weight = nn.Parameter(W_outer.to(dtype=dtype))
    if has_bias:
        layer_outer.bias = nn.Parameter(layer.bias.data.clone())

    layer_inner = layer_inner.to(dev)
    layer_outer = layer_outer.to(dev)

    p_before = m * n + (m if has_bias else 0)
    p_after  = r * n + r * m + (m if has_bias else 0)
    print(f"  [{layer_name}] r={r}  params: {p_before:,} → {p_after:,}"
          f"  (saved {p_before-p_after:,} / {(1-p_after/p_before)*100:.1f}%)")

    return layer_inner, layer_outer, n_signal, n_noise


def apply_bema_decomposition(head: MLPHead, layer_names: list,
                              plot: bool = False,
                              min_rank_frac: float = 0.10) -> dict:
    info = {}
    for lname in layer_names:
        layer = getattr(head, lname)
        assert isinstance(layer, nn.Linear), f"{lname} already decomposed?"
        inner, outer, n_sig, n_noi = bema_decompose(
            layer, plot=plot, layer_name=lname,
            min_rank_frac=min_rank_frac)
        setattr(head, lname, nn.Sequential(inner, outer))
        info[lname] = (n_sig, n_noi)
    return info


# ===========================================================================
# Everything below only runs when this file is executed directly.
# Importing from analyze.py will NOT trigger training.
# ===========================================================================
if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # File-level train / val / test split
    # -----------------------------------------------------------------------
    all_edf_files = sorted((Path(cfg.data_root) / "chb01").glob("*.edf"))

    if not all_edf_files:
        raise FileNotFoundError(
            f"No EDF files found under {cfg.data_root}/chb01. "
            "Check your data_root path."
        )

    n       = len(all_edf_files)
    n_train = int(0.7  * n)
    n_val   = int(0.15 * n)

    train_files = all_edf_files[:n_train]
    val_files   = all_edf_files[n_train : n_train + n_val]
    test_files  = all_edf_files[n_train + n_val:]

    print(f"\nEDF files — train: {len(train_files)}  "
          f"val: {len(val_files)}  test: {len(test_files)}")

    print("\nBuilding train dataset …")
    train_ds = CHBMITDataset(train_files, cfg.window_sec, cfg.stride_sec,
                              cfg.fs, cfg.filt_low, cfg.filt_high,
                              training=True)

    print("\nBuilding val dataset …")
    val_ds = CHBMITDataset(val_files, cfg.window_sec, cfg.stride_sec,
                            cfg.fs, cfg.filt_low, cfg.filt_high,
                            training=False)

    print("\nBuilding test dataset …")
    test_ds = CHBMITDataset(test_files, cfg.window_sec, cfg.stride_sec,
                             cfg.fs, cfg.filt_low, cfg.filt_high,
                             training=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                               sampler=make_weighted_sampler(train_ds),
                               num_workers=cfg.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size,
                               shuffle=False, num_workers=cfg.num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size,
                               shuffle=False, num_workers=cfg.num_workers)

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------
    model     = build_model()
    criterion = build_criterion()

    optimizer = optim.AdamW(model.parameters(),
                             lr=cfg.lr, weight_decay=cfg.weight_decay)

    warmup_sched = LinearLR(optimizer,
                             start_factor=0.1, end_factor=1.0,
                             total_iters=cfg.warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer,
                                      T_max=max(1, cfg.epochs - cfg.warmup_epochs))
    scheduler    = SequentialLR(optimizer,
                                 schedulers=[warmup_sched, cosine_sched],
                                 milestones=[cfg.warmup_epochs])

    best_val_f1       = 0.0
    epochs_no_improve = 0
    history           = {"train_loss": [], "train_acc": [],
                         "val_acc":    [], "val_f1": [], "val_auroc": []}

    print("\n" + "="*60)
    print("  TRAINING")
    print("="*60)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss = run_n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * y.size(0)
            run_n    += y.size(0)
        train_loss = run_loss / run_n

        train_acc   = evaluate_model(model, train_loader)
        val_metrics = evaluate_seizure(model, val_loader)
        val_acc     = val_metrics["acc"]
        val_f1      = val_metrics["f1"]
        val_auroc   = val_metrics["auroc"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["val_auroc"].append(val_auroc)

        if val_f1 > best_val_f1:
            best_val_f1       = val_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            improved_marker = "  ← best F1"
        else:
            epochs_no_improve += 1
            improved_marker   = (f"  (no improve {epochs_no_improve}"
                                 f"/{cfg.patience})")

        print(f"Epoch {epoch:02d}/{cfg.epochs}  loss={train_loss:.4f}  "
              f"train_acc={train_acc*100:.2f}%  val_acc={val_acc*100:.2f}%  "
              f"F1={val_f1:.4f}  AUROC={val_auroc:.4f}{improved_marker}")

        if epochs_no_improve >= cfg.patience:
            print(f"\nEarly stopping triggered after {epoch} epochs "
                  f"(best val F1={best_val_f1:.4f})")
            break

    # -----------------------------------------------------------------------
    # Training curves
    # -----------------------------------------------------------------------
    epochs_range = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, history["train_loss"], marker="o", color="steelblue")
    ax.set_title("Training Loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.grid(True); plt.tight_layout()
    plt.savefig("figures/loss_curve.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, [a*100 for a in history["train_acc"]],
            marker="o", color="steelblue", label="Train Acc")
    ax.plot(epochs_range, [a*100 for a in history["val_acc"]],
            marker="s", color="darkorange", label="Val Acc")
    ax.set_title("Accuracy"); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
    ax.legend(); ax.grid(True); plt.tight_layout()
    plt.savefig("figures/accuracy_curve.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, history["val_f1"],    marker="o", color="seagreen",
            label="Val F1")
    ax.plot(epochs_range, history["val_auroc"], marker="s", color="mediumpurple",
            label="Val AUROC")
    ax.set_title("Validation F1 & AUROC"); ax.set_xlabel("Epoch")
    ax.set_ylabel("Score"); ax.legend(); ax.grid(True); plt.tight_layout()
    plt.savefig("figures/f1_auroc_curve.png", dpi=150); plt.close()
    print("Saved → figures/loss_curve.png  figures/accuracy_curve.png  "
          "figures/f1_auroc_curve.png")

    # -----------------------------------------------------------------------
    # Baseline evaluation
    # -----------------------------------------------------------------------
    model = fresh_model()

    baseline_val    = evaluate_seizure(model, val_loader)
    baseline_test   = evaluate_seizure(model, test_loader)
    baseline_params = count_params(model)

    print("\n=== BASELINE RESULTS ===")
    print(f"  Val   acc={baseline_val['acc']*100:.2f}%  "
          f"F1={baseline_val['f1']:.4f}  AUROC={baseline_val['auroc']:.4f}")
    print(f"  Test  acc={baseline_test['acc']*100:.2f}%  "
          f"F1={baseline_test['f1']:.4f}  AUROC={baseline_test['auroc']:.4f}")
    summarize_param_counts(model, label="baseline")

    # -----------------------------------------------------------------------
    # BEMA decomposition
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  BEMA-GUIDED LOW-RANK DECOMPOSITION")
    print("="*60)

    model = fresh_model()
    layers_to_decompose = ["fc2a", "fc2b", "fc1", "fc3"]
    bema_info = apply_bema_decomposition(
        model.fc, layers_to_decompose,
        plot=True, min_rank_frac=cfg.bema_min_rank_frac
    )
    summarize_param_counts(model, label="after BEMA")

    bema_val    = evaluate_seizure(model, val_loader)
    bema_test   = evaluate_seizure(model, test_loader)
    bema_params = count_params(model)

    print("\n=== BEMA RESULTS (before fine-tuning) ===")
    for lname, (n_sig, n_noi) in bema_info.items():
        print(f"  {lname}: rank={n_sig}  noise SVs removed={n_noi}")
    print(f"  Val   acc={bema_val['acc']*100:.2f}%  "
          f"F1={bema_val['f1']:.4f}  AUROC={bema_val['auroc']:.4f}")
    print(f"  Test  acc={bema_test['acc']*100:.2f}%  "
          f"F1={bema_test['f1']:.4f}  AUROC={bema_test['auroc']:.4f}")
    print(f"  Params: {bema_params:,}  (saved {baseline_params-bema_params:,})")

    # -----------------------------------------------------------------------
    # Fine-tuning after BEMA
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  FINE-TUNING AFTER BEMA")
    print("="*60)

    ft_optimizer = optim.AdamW(model.parameters(),
                                lr=cfg.finetune_lr,
                                weight_decay=cfg.weight_decay)
    ft_scheduler = CosineAnnealingLR(ft_optimizer, T_max=cfg.finetune_epochs)

    best_ft_f1 = 0.0

    for epoch in range(1, cfg.finetune_epochs + 1):
        model.train()
        run_loss = run_n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            ft_optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            ft_optimizer.step()
            run_loss += loss.item() * y.size(0)
            run_n    += y.size(0)
        ft_loss    = run_loss / run_n
        ft_metrics = evaluate_seizure(model, val_loader)
        ft_scheduler.step()

        if ft_metrics["f1"] > best_ft_f1:
            best_ft_f1 = ft_metrics["f1"]
            torch.save(model.state_dict(), ft_ckpt_path)

        print(f"  FT Epoch {epoch}/{cfg.finetune_epochs}  "
              f"loss={ft_loss:.4f}  val_acc={ft_metrics['acc']*100:.2f}%  "
              f"F1={ft_metrics['f1']:.4f}  AUROC={ft_metrics['auroc']:.4f}")

    model.load_state_dict(torch.load(ft_ckpt_path, map_location=device))
    model = model.to(device)

    ft_val  = evaluate_seizure(model, val_loader)
    ft_test = evaluate_seizure(model, test_loader)

    print("\n=== BEMA + FINE-TUNING RESULTS ===")
    print(f"  Val   acc={ft_val['acc']*100:.2f}%  "
          f"F1={ft_val['f1']:.4f}  AUROC={ft_val['auroc']:.4f}")
    print(f"  Test  acc={ft_test['acc']*100:.2f}%  "
          f"F1={ft_test['f1']:.4f}  AUROC={ft_test['auroc']:.4f}")
    print(f"  Params: {bema_params:,}  (Δ vs baseline: {bema_params-baseline_params:+,})")

    # -----------------------------------------------------------------------
    # L1 pruning comparison
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  L1 PRUNING COMPARISON")
    print("="*60)

    l1_amounts = [0.1, 0.3, 0.5, 0.7]
    l1_results = []

    for amount in l1_amounts:
        l1_model = fresh_model()
        prune.l1_unstructured(l1_model.fc.fc2b, name="weight", amount=amount)
        prune.remove(l1_model.fc.fc2b, "weight")

        l1_val     = evaluate_seizure(l1_model, val_loader)
        l1_test    = evaluate_seizure(l1_model, test_loader)
        l1_total   = count_params(l1_model)
        l1_nonzero = count_params(l1_model, nonzero_only=True)

        l1_results.append({
            "amount":         amount,
            "val":            l1_val,
            "test":           l1_test,
            "params_total":   l1_total,
            "params_nonzero": l1_nonzero,
        })

        print(f"\n  L1 {amount*100:.0f}%  "
              f"val_acc={l1_val['acc']*100:.2f}%  F1={l1_val['f1']:.4f}  "
              f"AUROC={l1_val['auroc']:.4f}")
        print(f"    Test acc={l1_test['acc']*100:.2f}%  "
              f"F1={l1_test['f1']:.4f}  AUROC={l1_test['auroc']:.4f}")
        print(f"    Total params: {l1_total:,}  Nonzero: {l1_nonzero:,}")

    # -----------------------------------------------------------------------
    # Summary tables
    # -----------------------------------------------------------------------
    print("\n" + "="*70)
    print("  RESULTS SUMMARY")
    print("="*70)
    print(f"{'Model':<35} {'Val Acc':>8} {'Val F1':>7} "
          f"{'Test Acc':>9} {'Test F1':>8} {'AUROC':>7}")
    print("-"*70)

    def print_row(label, vm, tm):
        print(f"{label:<35} {vm['acc']*100:>7.2f}% {vm['f1']:>7.4f} "
              f"{tm['acc']*100:>8.2f}% {tm['f1']:>8.4f} {tm['auroc']:>7.4f}")

    print_row("Baseline",               baseline_val,  baseline_test)
    print_row("After BEMA",             bema_val,       bema_test)
    print_row("After BEMA + fine-tune", ft_val,         ft_test)
    for r in l1_results:
        print_row(f"L1 pruning ({r['amount']*100:.0f}%)", r["val"], r["test"])

    print("\n" + "="*70)
    print(f"{'Method':<30} {'Params':>12} {'Test F1':>8} {'AUROC':>8}")
    print("-"*70)
    print(f"{'Baseline':<30} {baseline_params:>12,} "
          f"{baseline_test['f1']:>8.4f} {baseline_test['auroc']:>8.4f}")
    for r in l1_results:
        label = f"L1 {int(r['amount']*100)}%"
        print(f"{label:<30} {r['params_total']:>12,} "
              f"{r['test']['f1']:>8.4f} {r['test']['auroc']:>8.4f}")
    print(f"{'BEMA + fine-tune':<30} {bema_params:>12,} "
          f"{ft_test['f1']:>8.4f} {ft_test['auroc']:>8.4f}")
    pct = (bema_params - baseline_params) / baseline_params * 100
    print(f"\n  Param reduction: {baseline_params:,} → {bema_params:,} ({pct:+.1f}%)")