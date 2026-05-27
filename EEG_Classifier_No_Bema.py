"""
EEG Seizure Classifier without BEMA
===================================
Dataset : CHB-MIT Scalp EEG  (https://physionet.org/content/chbmit/1.0.0/)
Backbone: 1D CNN -> MLP classifier head
Comparison : optional L1 unstructured pruning baseline

Main focus: classification performance, not compression.

Key choices:
  1. WeightedRandomSampler handles class imbalance; loss is not class-weighted.
  2. Early stopping uses validation F1, not validation accuracy.
  3. Moderate dropout throughout CNN and MLP head.
  4. Label smoothing.
  5. LR warmup followed by cosine annealing.
  6. EEG augmentation during training: Gaussian noise + random channel dropout.
  7. Consistent bandpass filtering during both indexing and data loading.

Expected directory layout:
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
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, recall_score, precision_score

import mne


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    data_root: str = "./chb-mit"
    patient_id: str = "chb03"

    batch_size: int = 64
    num_workers: int = 0
    epochs: int = 30
    lr: float = 5e-4
    weight_decay: float = 1e-3
    warmup_epochs: int = 3
    patience: int = 5
    label_smoothing: float = 0.1

    # EEG window
    window_sec: float = 4.0
    stride_sec: float = 1.0
    fs: int = 256

    # Bandpass filter
    filt_low: float = 0.5
    filt_high: float = 40.0

    # Model
    n_channels: int = 23
    cnn_out_features: int = 256
    head_width: int = 128


cfg = CFG()

os.makedirs("figures", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)
ckpt_path = "checkpoints/eeg_cnn_best_chb03.pt"

num_classes = 2


# ---------------------------------------------------------------------------
# EEG augmentation, training only
# ---------------------------------------------------------------------------
class EEGAugment(nn.Module):
    def __init__(self, noise_std: float = 0.02, ch_drop_prob: float = 0.3):
        super().__init__()
        self.noise_std = noise_std
        self.ch_drop_prob = ch_drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.noise_std * torch.randn_like(x)
        if torch.rand(1).item() < self.ch_drop_prob:
            ch = torch.randint(0, x.shape[0], (1,)).item()
            x = x.clone()
            x[ch] = 0.0
        return x


class NormalizePerChannel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp(min=1e-6)
        return (x - mu) / std


normalize = NormalizePerChannel()
augment = EEGAugment(noise_std=0.02, ch_drop_prob=0.3)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CHBMITDataset(Dataset):
    def __init__(
        self,
        edf_files,
        window_sec=4.0,
        stride_sec=1.0,
        fs=256,
        filt_low=0.5,
        filt_high=40.0,
        training: bool = False,
    ):
        self.window = int(window_sec * fs)
        self.stride = int(stride_sec * fs)
        self.fs = fs
        self.filt_low = filt_low
        self.filt_high = filt_high
        self.training = training
        self.samples = []
        self._cache = {}

        for edf_path in edf_files:
            self._index_file(Path(edf_path))

        labels = [s[2] for s in self.samples]
        n_seiz = int(sum(labels))
        n_norm = len(labels) - n_seiz
        ratio = n_norm // max(n_seiz, 1)
        print(
            f"  -> {len(self.samples):,} windows "
            f"[seizure={n_seiz:,} normal={n_norm:,} ratio≈1:{ratio}]"
        )

    def _parse_seizures_file(self, path: Path):
        """Parse CHB-MIT .edf.seizures files.

        Some versions appear as readable text summaries; others may need wfdb.
        """
        try:
            text = path.read_text(errors="ignore")
            starts, ends = [], []
            for line in text.splitlines():
                low = line.strip().lower()
                if "start" in low:
                    nums = re.findall(r"\d+", low)
                    if nums:
                        starts.append(int(nums[-1]))
                elif "end" in low:
                    nums = re.findall(r"\d+", low)
                    if nums:
                        ends.append(int(nums[-1]))
            if starts and ends:
                return list(zip(starts, ends))
        except Exception:
            pass

        try:
            import wfdb

            record = str(path).replace(".edf.seizures", "")
            ann = wfdb.rdann(record, extension="edf.seizures")
            starts = ann.sample[0::2] / self.fs
            ends = ann.sample[1::2] / self.fs
            return list(zip(starts.tolist(), ends.tolist()))
        except Exception as e:
            print(f"    WARNING: could not parse {path.name}: {e}")
            return []

    def _load_raw_array(self, edf_path: Path) -> np.ndarray:
        """Load EDF, apply the same preprocessing used during indexing, and return data."""
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
        raw.filter(l_freq=self.filt_low, h_freq=self.filt_high, verbose="ERROR")
        data = raw.get_data()[: cfg.n_channels]
        return data.astype(np.float32, copy=False)

    def _index_file(self, edf_path: Path):
        if not edf_path.exists():
            return
        try:
            # Load/filter here mainly to get n_samples after consistent preprocessing.
            data = self._load_raw_array(edf_path)
        except Exception as e:
            print(f"    WARNING: could not open {edf_path.name}: {e}")
            return

        n_samples = int(data.shape[1])
        seizure_mask = np.zeros(n_samples, dtype=bool)

        sz_file = Path(str(edf_path) + ".seizures")
        if sz_file.exists():
            for s_sec, e_sec in self._parse_seizures_file(sz_file):
                s_idx = max(0, int(s_sec * self.fs))
                e_idx = min(int(e_sec * self.fs), n_samples)
                if e_idx > s_idx:
                    seizure_mask[s_idx:e_idx] = True

        for start in range(0, n_samples - self.window + 1, self.stride):
            label = int(seizure_mask[start : start + self.window].any())
            self.samples.append((edf_path, start, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        edf_path, start, label = self.samples[idx]

        if edf_path not in self._cache:
            self._cache[edf_path] = self._load_raw_array(edf_path)

        data = self._cache[edf_path][:, start : start + self.window]

        if data.shape[1] < self.window:
            data = np.pad(data, ((0, 0), (0, self.window - data.shape[1])))

        x = torch.tensor(data, dtype=torch.float32)
        x = normalize(x)

        if self.training:
            x = augment(x)

        return x, int(label)

    @property
    def classes(self):
        return ["non_seizure", "seizure"]


# ---------------------------------------------------------------------------
# Sampling and loss
# ---------------------------------------------------------------------------
def make_weighted_sampler(dataset: CHBMITDataset) -> WeightedRandomSampler:
    labels = np.array([s[2] for s in dataset.samples], dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    class_counts = np.maximum(class_counts, 1)
    weights = 1.0 / class_counts[labels]
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.float),
        num_samples=len(weights),
        replacement=True,
    )


def build_criterion() -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class EEGNet1D(nn.Module):
    def __init__(self, n_channels: int = 23, out_features: int = 512):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=25, stride=2, padding=12),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Conv1d(64, 128, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Conv1d(128, 256, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.30),
            nn.Conv1d(256, out_features, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(out_features),
            nn.ELU(),
            nn.Dropout(0.30),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.temporal(x)).squeeze(-1)


class MLPHead(nn.Module):
    def __init__(self, in_features: int, hidden: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.30)

        self.fc2 = nn.Linear(hidden, hidden)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.30)

        self.fc3 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act1(self.fc1(x)))
        x = self.drop2(self.act2(self.fc2(x)))
        return self.fc3(x)


class EEGClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.fc = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone(x))


def build_model() -> EEGClassifier:
    backbone = EEGNet1D(cfg.n_channels, cfg.cnn_out_features)
    head = MLPHead(cfg.cnn_out_features, cfg.head_width, num_classes)
    return EEGClassifier(backbone, head).to(device)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def count_params(module: nn.Module, nonzero_only: bool = False) -> int:
    total = 0
    for p in module.parameters():
        if p is None:
            continue
        total += int(torch.count_nonzero(p).item()) if nonzero_only else p.numel()
    return total


@torch.no_grad()
def evaluate_model(m: nn.Module, loader: DataLoader) -> float:
    m.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = m(x).argmax(1)
        correct += (preds == y).sum().item()
        total += y.numel()
    return correct / total if total > 0 else 0.0


@torch.no_grad()
def evaluate_seizure(m: nn.Module, loader: DataLoader) -> dict:
    m.eval()
    all_preds, all_labels, all_probs = [], [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = m(x)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = float(np.mean(all_preds == all_labels)) if len(all_labels) else 0.0
    f1 = float(f1_score(all_labels, all_preds, zero_division=0))
    precision = float(precision_score(all_labels, all_preds, zero_division=0))
    sensitivity = float(recall_score(all_labels, all_preds, zero_division=0))

    try:
        auroc = float(roc_auc_score(all_labels, all_probs))
    except ValueError:
        auroc = float("nan")

    try:
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()
        specificity = float(tn / max(tn + fp, 1))
    except ValueError:
        specificity = float("nan")

    return {
        "acc": acc,
        "f1": f1,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auroc": auroc,
    }


def fresh_model() -> EEGClassifier:
    m = build_model()
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    return m.to(device)


def summarize_param_counts(m: nn.Module, label: str = ""):
    total = count_params(m)
    back = count_params(m.backbone)

    title = f"=== PARAMETER COUNT{' — ' + label if label else ''} ==="
    print(f"\n{title}")
    print(f"  Total model         : {total:>12,}")
    print(f"    Backbone / CNN    : {back:>12,}")
    for ln in ["fc1", "fc2", "fc3"]:
        lay = getattr(m.fc, ln)
        shape = f"{lay.in_features}->{lay.out_features}"
        print(f"    {ln} ({shape:<12}): {count_params(lay):>10,}")


def print_metrics(prefix: str, metrics: dict):
    print(
        f"{prefix} acc={metrics['acc']*100:.2f}% "
        f"F1={metrics['f1']:.4f} "
        f"AUROC={metrics['auroc']:.4f} "
        f"sens={metrics['sensitivity']:.4f} "
        f"spec={metrics['specificity']:.4f}"
    )


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # File-level train / val / test split
    # -----------------------------------------------------------------------
    all_edf_files = sorted((Path(cfg.data_root) / cfg.patient_id).glob("*.edf"))

    if not all_edf_files:
        raise FileNotFoundError(
            f"No EDF files found under {cfg.data_root}/{cfg.patient_id}. "
            "Check your data_root path."
        )

    # separate files that have seizure annotations
    seizure_files    = [f for f in all_edf_files
                        if Path(str(f) + ".seizures").exists()]
    nonseizure_files = [f for f in all_edf_files
                        if not Path(str(f) + ".seizures").exists()]

    # guarantee at least one seizure file in val and test
    train_files = nonseizure_files + seizure_files[:-2]
    val_files   = seizure_files[-2:-1]
    test_files  = seizure_files[-1:]

    print(f"  seizure files: {len(seizure_files)}  "
          f"non-seizure: {len(nonseizure_files)}")

    print(
        f"\nEDF files — train: {len(train_files)} "
        f"val: {len(val_files)} test: {len(test_files)}"
    )

    print("\nBuilding train dataset ...")
    train_ds = CHBMITDataset(
        train_files,
        cfg.window_sec,
        cfg.stride_sec,
        cfg.fs,
        cfg.filt_low,
        cfg.filt_high,
        training=True,
    )

    print("\nBuilding val dataset ...")
    val_ds = CHBMITDataset(
        val_files,
        cfg.window_sec,
        cfg.stride_sec,
        cfg.fs,
        cfg.filt_low,
        cfg.filt_high,
        training=False,
    )

    print("\nBuilding test dataset ...")
    test_ds = CHBMITDataset(
        test_files,
        cfg.window_sec,
        cfg.stride_sec,
        cfg.fs,
        cfg.filt_low,
        cfg.filt_high,
        training=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=make_weighted_sampler(train_ds),
        num_workers=cfg.num_workers,
    )
    # Honest train evaluation (no oversampling)
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------
    model = build_model()
    criterion = build_criterion()

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    warmup_sched = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=cfg.warmup_epochs,
    )
    cosine_sched = CosineAnnealingLR(
        optimizer,
        T_max=max(1, cfg.epochs - cfg.warmup_epochs),
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[cfg.warmup_epochs],
    )

    best_val_f1 = 0.0
    epochs_no_improve = 0
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
        "val_auroc": [],
        "val_sensitivity": [],
        "val_specificity": [],
    }

    print("\n" + "=" * 60)
    print("  TRAINING")
    print("=" * 60)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss = run_n = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * y.size(0)
            run_n += y.size(0)

        train_loss = run_loss / max(run_n, 1)
        train_metrics = evaluate_seizure(model, train_eval_loader)
        train_acc = train_metrics["acc"]
        val_metrics = evaluate_seizure(model, val_loader)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_metrics["acc"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auroc"].append(val_metrics["auroc"])
        history["val_sensitivity"].append(val_metrics["sensitivity"])
        history["val_specificity"].append(val_metrics["specificity"])

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            improved_marker = " <- best F1"
        else:
            epochs_no_improve += 1
            improved_marker = f" (no improve {epochs_no_improve}/{cfg.patience})"

        train_f1 = train_metrics["f1"]
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} "
            f"loss={train_loss:.4f} "
            f"train_acc={train_acc*100:.2f}% "
            f"train_f1={train_f1:.4f} "
            f"train_sens={train_metrics['sensitivity']:.4f} "
            f"val_acc={val_metrics['acc']*100:.2f}% "
            f"val_f1={val_metrics['f1']:.4f} "
            f"val_sens={val_metrics['sensitivity']:.4f} "
            f"AUROC={val_metrics['auroc']:.4f}"
            f"{improved_marker}"
        )

        if epochs_no_improve >= cfg.patience:
            print(
                f"\nEarly stopping triggered after {epoch} epochs "
                f"(best val F1={best_val_f1:.4f})"
            )
            break

    # -----------------------------------------------------------------------
    # Training curves
    # -----------------------------------------------------------------------
    epochs_range = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, history["train_loss"], marker="o")
    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("figures/loss_curve.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, [a * 100 for a in history["train_acc"]], marker="o", label="Train Acc")
    ax.plot(epochs_range, [a * 100 for a in history["val_acc"]], marker="s", label="Val Acc")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("figures/accuracy_curve.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, history["val_f1"], marker="o", label="Val F1")
    ax.plot(epochs_range, history["val_auroc"], marker="s", label="Val AUROC")
    ax.set_title("Validation F1 & AUROC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("figures/f1_auroc_curve.png", dpi=150)
    plt.close()

    print(
        "Saved -> figures/loss_curve.png figures/accuracy_curve.png "
        "figures/f1_auroc_curve.png"
    )

    # -----------------------------------------------------------------------
    # Baseline evaluation
    # -----------------------------------------------------------------------
    model = fresh_model()

    baseline_val = evaluate_seizure(model, val_loader)
    baseline_test = evaluate_seizure(model, test_loader)
    baseline_params = count_params(model)

    print("\n=== BASELINE RESULTS ===")
    print_metrics("  Val  ", baseline_val)
    print_metrics("  Test ", baseline_test)
    summarize_param_counts(model, label="baseline")

    # -----------------------------------------------------------------------
    # Optional L1 pruning comparison
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  OPTIONAL L1 PRUNING COMPARISON")
    print("=" * 60)

    l1_amounts = [0.1, 0.3, 0.5, 0.7]
    l1_results = []

    for amount in l1_amounts:
        l1_model = fresh_model()

        # Prune only the larger dense layer in the classifier head.
        prune.l1_unstructured(l1_model.fc.fc2, name="weight", amount=amount)
        prune.remove(l1_model.fc.fc2, "weight")

        l1_val = evaluate_seizure(l1_model, val_loader)
        l1_test = evaluate_seizure(l1_model, test_loader)
        l1_total = count_params(l1_model)
        l1_nonzero = count_params(l1_model, nonzero_only=True)

        l1_results.append(
            {
                "amount": amount,
                "val": l1_val,
                "test": l1_test,
                "params_total": l1_total,
                "params_nonzero": l1_nonzero,
            }
        )

        print(f"\n  L1 {amount*100:.0f}%")
        print_metrics("    Val  ", l1_val)
        print_metrics("    Test ", l1_test)
        print(f"    Total params: {l1_total:,} Nonzero params: {l1_nonzero:,}")

    # -----------------------------------------------------------------------
    # Summary tables
    # -----------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("  RESULTS SUMMARY")
    print("=" * 92)
    print(
        f"{'Model':<28} {'Val Acc':>8} {'Val F1':>8} {'Test Acc':>9} "
        f"{'Test F1':>8} {'AUROC':>8} {'Sens':>8} {'Spec':>8}"
    )
    print("-" * 92)

    def print_row(label, vm, tm):
        print(
            f"{label:<28} "
            f"{vm['acc']*100:>7.2f}% {vm['f1']:>8.4f} "
            f"{tm['acc']*100:>8.2f}% {tm['f1']:>8.4f} "
            f"{tm['auroc']:>8.4f} {tm['sensitivity']:>8.4f} {tm['specificity']:>8.4f}"
        )

    print_row("Baseline", baseline_val, baseline_test)
    for r in l1_results:
        print_row(f"L1 pruning ({r['amount']*100:.0f}%)", r["val"], r["test"])

    print("\n" + "=" * 70)
    print(f"{'Method':<30} {'Total Params':>14} {'Nonzero Params':>16} {'Test F1':>8} {'AUROC':>8}")
    print("-" * 70)
    print(
        f"{'Baseline':<30} {baseline_params:>14,} {baseline_params:>16,} "
        f"{baseline_test['f1']:>8.4f} {baseline_test['auroc']:>8.4f}"
    )
    for r in l1_results:
        label = f"L1 {int(r['amount']*100)}%"
        print(
            f"{label:<30} {r['params_total']:>14,} {r['params_nonzero']:>16,} "
            f"{r['test']['f1']:>8.4f} {r['test']['auroc']:>8.4f}"
        )
