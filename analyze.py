# analyze.py
import re
import mne
import torch
import matplotlib.pyplot as plt
from pathlib import Path

import sys
sys.path.insert(0, ".")
from EEG_Classifier_No_Bema import (
    cfg, device, normalize, fresh_model, CFG
)


# ---------------------------------------------------------------------------
# Temporal filter
# ---------------------------------------------------------------------------
def apply_temporal_filter(
    predictions: list,
    min_duration_sec: float = 4.0,
    merge_gap_sec: float = 20.0,
    threshold: float = 0.8,
) -> list:
    if not predictions:
        return predictions

    preds = sorted(predictions, key=lambda p: p["time"])

    # Step 1: re-label using threshold (clean slate)
    for p in preds:
        p["phase"] = "ICTAL" if p["prob"] >= threshold else "normal"

    # Step 2: merge gaps between ictal blocks
    clusters = []
    current  = None
    for p in preds:
        if p["phase"] == "ICTAL":
            if current is None:
                current = {"start": p["time"], "end": p["time"], "windows": [p]}
            elif p["time"] - current["end"] <= merge_gap_sec:
                current["end"] = p["time"]
                current["windows"].append(p)
            else:
                clusters.append(current)
                current = {"start": p["time"], "end": p["time"], "windows": [p]}
    if current:
        clusters.append(current)

    # Step 3: fill merged gaps as ICTAL
    for c in clusters:
        start_t = c["start"]
        end_t   = c["end"]
        for p in preds:
            if start_t <= p["time"] <= end_t:
                p["phase"] = "ICTAL"

    # Step 4: suppress clusters shorter than min_duration_sec
    # re-cluster after gap filling
    clusters = []
    current  = None
    for p in preds:
        if p["phase"] == "ICTAL":
            if current is None:
                current = {"start": p["time"], "end": p["time"], "windows": [p]}
            elif p["time"] - current["end"] <= 1.0:
                current["end"] = p["time"]
                current["windows"].append(p)
            else:
                clusters.append(current)
                current = {"start": p["time"], "end": p["time"], "windows": [p]}
    if current:
        clusters.append(current)

    valid_ids = {
        id(w)
        for c in clusters
        if (c["end"] - c["start"]) >= min_duration_sec
        for w in c["windows"]
    }

    for p in preds:
        if p["phase"] == "ICTAL" and id(p) not in valid_ids:
            p["phase"] = "SUPPRESSED_FP"

    return preds


# ---------------------------------------------------------------------------
# Extract confirmed ictal blocks from predictions
# ---------------------------------------------------------------------------
def get_ictal_blocks(predictions: list) -> list:
    blocks      = []
    in_block    = False
    block_start = None

    for p in predictions:
        if p["phase"] == "ICTAL" and not in_block:
            in_block    = True
            block_start = p["time"]
        elif p["phase"] != "ICTAL" and in_block:
            blocks.append((block_start, p["time"]))
            in_block = False

    if in_block:
        blocks.append((block_start, predictions[-1]["time"]))

    return blocks


# ---------------------------------------------------------------------------
# Auto-load ground truth from .seizures file
# ---------------------------------------------------------------------------
def load_ground_truth(edf_path: str) -> list:
    from EEG_Classifier_No_Bema import CHBMITDataset
    dummy = CHBMITDataset.__new__(CHBMITDataset)
    dummy.fs = cfg.fs

    sz_file = Path(edf_path + ".seizures")
    if not sz_file.exists():
        print(f"  No .seizures file found for {Path(edf_path).name}")
        return []

    pairs = dummy._parse_seizures_file(sz_file)
    print(f"  Ground truth loaded: {pairs}")
    return pairs


# ---------------------------------------------------------------------------
# Comparison plot: ground truth vs predicted
# ---------------------------------------------------------------------------
def plot_comparison(
    times: list,
    probs: list,
    predicted_blocks: list,
    ground_truth: list,
    threshold: float,
    title: str,
    save_path: str,
):
    fig, (ax_prob, ax_comp) = plt.subplots(
        2, 1, figsize=(16, 7),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    ax_prob.plot(times, probs, color="steelblue", lw=0.8,
                 label="Seizure probability")
    ax_prob.axhline(threshold, color="grey", ls="--", lw=1,
                    label=f"Threshold ({threshold})")

    for start, end in predicted_blocks:
        ax_prob.axvspan(start, end, color="tomato", alpha=0.35,
                        label="Predicted seizure")

    for start, end in ground_truth:
        ax_prob.axvspan(start, end, color="none",
                        edgecolor="darkgreen", lw=2, ls="--",
                        label="Ground truth seizure")

    ax_prob.set_ylabel("Seizure probability")
    ax_prob.set_ylim(-0.05, 1.05)
    ax_prob.grid(True, alpha=0.4)

    handles, labels = ax_prob.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h
    ax_prob.legend(seen.values(), seen.keys(), loc="upper left", fontsize=9)

    ax_comp.broken_barh(
        [(s, e - s) for s, e in ground_truth],
        (0.55, 0.35),
        facecolors="mediumseagreen", edgecolors="darkgreen", lw=1,
    )
    ax_comp.broken_barh(
        [(s, e - s) for s, e in predicted_blocks],
        (0.10, 0.35),
        facecolors="tomato", edgecolors="darkred", lw=1,
    )

    ax_comp.set_yticks([0.275, 0.725])
    ax_comp.set_yticklabels(["Predicted", "Ground truth"], fontsize=9)
    ax_comp.set_ylim(0, 1)
    ax_comp.set_xlabel("Time (seconds)")
    ax_comp.grid(True, axis="x", alpha=0.4)

    gt_set   = set()
    pred_set = set()
    for s, e in ground_truth:
        gt_set.update(range(int(s), int(e)))
    for s, e in predicted_blocks:
        pred_set.update(range(int(s), int(e)))

    overlap   = len(gt_set & pred_set)
    missed    = len(gt_set - pred_set)
    false_pos = len(pred_set - gt_set)

    summary = (f"Overlap: {overlap}s  |  Missed: {missed}s  |  "
               f"False positive: {false_pos}s")
    ax_comp.set_title(summary, fontsize=9, color="dimgray")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved -> {save_path}")
    print(f"\n{'='*50}")
    print(f"  DETECTION SUMMARY")
    print(f"{'='*50}")
    print(f"  Ground truth seizure duration : {len(gt_set):>6}s")
    print(f"  Predicted seizure duration    : {len(pred_set):>6}s")
    print(f"  Overlap (true positive)       : {overlap:>6}s")
    print(f"  Missed (false negative)       : {missed:>6}s")
    print(f"  False positive                : {false_pos:>6}s")
    if len(gt_set) > 0:
        sensitivity = overlap / len(gt_set) * 100
        print(f"  Sensitivity (recall)          : {sensitivity:>5.1f}%")
    if len(pred_set) > 0:
        precision = overlap / len(pred_set) * 100
        print(f"  Precision                     : {precision:>5.1f}%")
    if len(gt_set) > 0 and len(pred_set) > 0:
        f1 = 2 * overlap / (len(gt_set) + len(pred_set)) * 100
        print(f"  F1 (second-level)             : {f1:>5.1f}%")
    print(f"{'='*50}")


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------
def analyze_eeg_file(
    edf_path: str,
    ground_truth: list = None,
    threshold: float = 0.5,
    min_duration_sec: float = 6.0,
    merge_gap_sec: float = 4.0,
    pre_ictal_sec: int = 30,
):
    if ground_truth is None:
        ground_truth = []

    print(f"\nAnalyzing: {edf_path}")
    print("=" * 60)

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    raw.filter(l_freq=cfg.filt_low, h_freq=cfg.filt_high, verbose="ERROR")
    data      = raw.get_data()[:cfg.n_channels]
    n_samples = data.shape[1]
    window    = int(cfg.window_sec * cfg.fs)
    stride    = int(cfg.stride_sec * cfg.fs)

    model = fresh_model()
    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, n_samples - window + 1, stride):
            segment = data[:, start : start + window]
            x = torch.tensor(segment, dtype=torch.float32).unsqueeze(0)
            x = normalize(x).to(device)
            logits       = model(x)
            prob_seizure = torch.softmax(logits, dim=1)[0, 1].item()
            phase        = "ICTAL" if prob_seizure >= threshold else "subthreshold"
            predictions.append({
                "time":  start / cfg.fs,
                "prob":  prob_seizure,
                "phase": phase,
            })

    predictions = apply_temporal_filter(
        predictions,
        min_duration_sec=4.0,
        merge_gap_sec=20.0,
        threshold=threshold,
    )

    seizure_starts = [p["time"] for p in predictions if p["phase"] == "ICTAL"]

    in_seizure = False
    for p in predictions:
        if p["phase"] == "ICTAL":
            in_seizure = True
            continue
        if p["phase"] == "SUPPRESSED_FP":
            p["phase"] = "normal"
            continue
        if in_seizure and p["phase"] == "normal":
            p["phase"] = "POST-ICTAL"
            in_seizure = False
            continue
        if any(0 < (sz - p["time"]) <= pre_ictal_sec for sz in seizure_starts):
            p["phase"] = "PRE-ICTAL"

    print(f"\n{'Time':>10}  {'Prob':>6}  Phase")
    print("-" * 40)
    for p in predictions:
        if p["phase"] != "normal":
            print(f"  {p['time']:>8.1f}s   {p['prob']:.3f}   {p['phase']}")

    times            = [p["time"] for p in predictions]
    probs            = [p["prob"]  for p in predictions]
    predicted_blocks = get_ictal_blocks(predictions)

    plot_comparison(
        times=times,
        probs=probs,
        predicted_blocks=predicted_blocks,
        ground_truth=ground_truth,
        threshold=threshold,
        title=f"Seizure detection: {Path(edf_path).name}",
        save_path=f"figures/analysis_{Path(edf_path).stem}.png",
    )


# ---------------------------------------------------------------------------
# Run  —  change edf to whichever file you want to analyze
# ---------------------------------------------------------------------------
edf = "chb-test/chb03_36.edf"

analyze_eeg_file(
    edf,
    ground_truth=load_ground_truth(edf),
    threshold=0.8,
    min_duration_sec=2.0,
    merge_gap_sec=15.0,
    pre_ictal_sec=30,
)