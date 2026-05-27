"""
visualize_eeg.py
================
Plots the raw EEG signal from any CHB-MIT EDF file.
Seizure times are automatically extracted from the .edf.seizures sidecar file
and shown as coloured bands (pre-ictal / ictal / post-ictal).

Run with:  python3 visualize_eeg.py
"""

import re
import mne
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


# ---------------------------------------------------------------------------
# Settings — change these
# ---------------------------------------------------------------------------
EDF_PATH      = "chb-test/chb01_26.edf"  # path to the EDF file
PLOT_START    = 0       # seconds from start of file to begin plotting
                        # set to e.g. seizure_start - 60 to zoom in
PLOT_DURATION = 3600    # how many seconds to show (3600 = full hour)
N_CHANNELS    = 23      # number of channels to plot
FILT_LOW      = 0.5     # bandpass filter low  (Hz)
FILT_HIGH     = 40.0    # bandpass filter high (Hz)
PRE_ICTAL_SEC = 30      # seconds before seizure to mark as pre-ictal
POST_ICTAL_SEC = 30     # seconds after seizure to mark as post-ictal


# ---------------------------------------------------------------------------
# Parse seizure times from .edf.seizures sidecar file
# ---------------------------------------------------------------------------
def parse_seizures(edf_path: str):
    """
    Returns list of (start_sec, end_sec) tuples.
    Tries plain text first, then WFDB binary format.
    """
    sz_path = Path(str(edf_path) + ".seizures")
    if not sz_path.exists():
        print(f"  No seizures file found: {sz_path.name}")
        return []

    # ---- plain text ----
    try:
        text = sz_path.read_text()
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
            print(f"  Found {len(starts)} seizure(s) in {sz_path.name}")
            return list(zip(starts, ends))
    except UnicodeDecodeError:
        pass

    # ---- WFDB binary ----
    try:
        import wfdb
        record = str(sz_path).replace(".edf.seizures", "")
        ann    = wfdb.rdann(record, extension="edf.seizures")
        starts = (ann.sample[0::2] / 256).tolist()
        ends   = (ann.sample[1::2] / 256).tolist()
        print(f"  Found {len(starts)} seizure(s) in {sz_path.name} (WFDB)")
        return list(zip(starts, ends))
    except Exception as e:
        print(f"  WARNING: could not parse {sz_path.name}: {e}")
        return []


# ---------------------------------------------------------------------------
# Load EEG file
# ---------------------------------------------------------------------------
print(f"\nLoading {EDF_PATH} ...")
raw = mne.io.read_raw_edf(EDF_PATH, preload=True, verbose="ERROR")
raw.filter(l_freq=FILT_LOW, h_freq=FILT_HIGH, verbose="ERROR")

fs           = int(raw.info["sfreq"])
data         = raw.get_data()[:N_CHANNELS]
ch_names     = raw.ch_names[:N_CHANNELS]
total_dur    = data.shape[1] / fs

# Clamp plot window to file duration
plot_end     = min(PLOT_START + PLOT_DURATION, total_dur)
start_sample = int(PLOT_START * fs)
end_sample   = int(plot_end   * fs)
data_slice   = data[:, start_sample:end_sample]
times        = np.linspace(PLOT_START, plot_end, data_slice.shape[1])

print(f"  Sampling rate : {fs} Hz")
print(f"  Total duration: {total_dur:.1f} seconds")
print(f"  Plotting      : {PLOT_START}s → {plot_end:.1f}s")

seizures = parse_seizures(EDF_PATH)
if seizures:
    for i, (s, e) in enumerate(seizures):
        print(f"  Seizure {i+1}     : {s}s – {e}s  (duration {e-s}s)")
else:
    print("  No seizures annotated for this file.")

Path("figures").mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helper: draw seizure phase bands on an axis
# ---------------------------------------------------------------------------
def draw_phases(ax, seizures, plot_start, plot_end,
                pre_sec=PRE_ICTAL_SEC, post_sec=POST_ICTAL_SEC,
                ymin=0, ymax=1, transform=None):
    """Shade pre-ictal / ictal / post-ictal regions."""
    kw = dict(transform=transform or ax.transData,
              alpha=0.18, zorder=0, clip_on=True)
    for s, e in seizures:
        pre_s  = max(s - pre_sec,  plot_start)
        pre_e  = min(s,            plot_end)
        ict_s  = max(s,            plot_start)
        ict_e  = min(e,            plot_end)
        post_s = max(e,            plot_start)
        post_e = min(e + post_sec, plot_end)

        if pre_e  > pre_s:
            ax.axvspan(pre_s,  pre_e,  color="gold",       **kw)
        if ict_e  > ict_s:
            ax.axvspan(ict_s,  ict_e,  color="red",        **kw)
        if post_e > post_s:
            ax.axvspan(post_s, post_e, color="mediumpurple", **kw)


# ---------------------------------------------------------------------------
# PLOT 1 — standard EEG montage (one channel per row)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(
    N_CHANNELS, 1,
    figsize=(18, N_CHANNELS * 0.85),
    sharex=True
)

title = (f"{Path(EDF_PATH).name}  |  "
         f"t = {PLOT_START:.0f}s – {plot_end:.0f}s  |  "
         f"Bandpass {FILT_LOW}–{FILT_HIGH} Hz")
if seizures:
    seiz_str = "  |  Seizures: " + ", ".join(
        f"{s}–{e}s" for s, e in seizures)
    title += seiz_str
fig.suptitle(title, fontsize=11, y=1.001)

for i, (ax, ch) in enumerate(zip(axes, ch_names)):
    signal = data_slice[i]
    draw_phases(ax, seizures, PLOT_START, plot_end)
    ax.plot(times, signal, lw=0.4, color="steelblue")
    ax.set_ylabel(ch, fontsize=7, rotation=0,
                  labelpad=55, va="center")
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

axes[-1].set_xlabel("Time (seconds)", fontsize=10)

# Legend
patches = [
    mpatches.Patch(color="gold",         alpha=0.5, label=f"Pre-ictal (−{PRE_ICTAL_SEC}s)"),
    mpatches.Patch(color="red",          alpha=0.5, label="Ictal"),
    mpatches.Patch(color="mediumpurple", alpha=0.5, label=f"Post-ictal (+{POST_ICTAL_SEC}s)"),
]
axes[0].legend(handles=patches, loc="upper right", fontsize=8, framealpha=0.7)

plt.tight_layout()
out1 = f"figures/eeg_{Path(EDF_PATH).stem}_montage.png"
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved → {out1}")


# ---------------------------------------------------------------------------
# PLOT 2 — all channels overlaid with vertical offset
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(18, 8))

offset_scale = 4.0
draw_phases(ax, seizures, PLOT_START, plot_end)

for i, ch in enumerate(ch_names):
    signal = data_slice[i]
    norm   = signal / (np.std(signal) + 1e-6)
    ax.plot(times, norm + i * offset_scale,
            lw=0.4, color="steelblue", alpha=0.85)
    ax.text(times[0] - (plot_end - PLOT_START) * 0.005,
            i * offset_scale, ch,
            fontsize=6, va="center", ha="right")

ax.set_xlabel("Time (seconds)", fontsize=10)
ax.set_title(
    f"{Path(EDF_PATH).name} — all channels overlaid  "
    f"(t={PLOT_START:.0f}–{plot_end:.0f}s)",
    fontsize=11
)
ax.set_yticks([])
for spine in ["left", "top", "right"]:
    ax.spines[spine].set_visible(False)
ax.grid(axis="x", alpha=0.3)

patches = [
    mpatches.Patch(color="gold",         alpha=0.5, label=f"Pre-ictal (−{PRE_ICTAL_SEC}s)"),
    mpatches.Patch(color="red",          alpha=0.5, label="Ictal"),
    mpatches.Patch(color="mediumpurple", alpha=0.5, label=f"Post-ictal (+{POST_ICTAL_SEC}s)"),
]
ax.legend(handles=patches, loc="upper right", fontsize=9, framealpha=0.7)

plt.tight_layout()
out2 = f"figures/eeg_{Path(EDF_PATH).stem}_overlay.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved → {out2}")


# ---------------------------------------------------------------------------
# PLOT 3 — zoomed in around seizure (if any)
# ---------------------------------------------------------------------------
if seizures:
    for idx, (s_sec, e_sec) in enumerate(seizures):
        zoom_start = max(0, s_sec - 60)
        zoom_end   = min(total_dur, e_sec + 60)

        zs = int(zoom_start * fs)
        ze = int(zoom_end   * fs)
        z_data  = data[:, zs:ze]
        z_times = np.linspace(zoom_start, zoom_end, z_data.shape[1])

        fig, axes = plt.subplots(
            N_CHANNELS, 1,
            figsize=(18, N_CHANNELS * 0.85),
            sharex=True
        )
        fig.suptitle(
            f"{Path(EDF_PATH).name}  |  Seizure {idx+1} zoom  |  "
            f"t = {zoom_start:.0f}s – {zoom_end:.0f}s  "
            f"(ictal: {s_sec}s – {e_sec}s)",
            fontsize=11, y=1.001
        )

        for i, (ax, ch) in enumerate(zip(axes, ch_names)):
            signal = z_data[i]
            draw_phases(ax, [(s_sec, e_sec)], zoom_start, zoom_end)
            ax.plot(z_times, signal, lw=0.5, color="steelblue")
            ax.set_ylabel(ch, fontsize=7, rotation=0,
                          labelpad=55, va="center")
            ax.set_yticks([])
            for spine in ["top", "right", "left"]:
                ax.spines[spine].set_visible(False)

        axes[-1].set_xlabel("Time (seconds)", fontsize=10)
        axes[0].legend(handles=patches, loc="upper right",
                       fontsize=8, framealpha=0.7)
        plt.tight_layout()
        out3 = f"figures/eeg_{Path(EDF_PATH).stem}_seizure{idx+1}_zoom.png"
        plt.savefig(out3, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {out3}")