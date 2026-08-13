"""
plot_02_waveforms.py — Sample waveforms: background-only vs signal+background,
                        raw (10k samples) and downsampled (1250 samples).

Loads from ml_ready/ (always available) and optionally from waveforms_bkg.npy /
waveforms_sig.npy (large files, may not be present).

Outputs:
  plot_02a_sample_waveforms_raw.png   (requires waveforms_bkg.npy / _sig.npy)
  plot_02b_sample_waveforms_ds.png    (from ml_ready/)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

SEED       = 42
N_SHOW     = 4
DOWNSAMPLE = 8
DS_LEN     = 1250
WAVEFORM_LEN = DS_LEN * DOWNSAMPLE
ML_DIR     = "ml_ready"

rng = np.random.default_rng(SEED)

# ── 02a — Raw 10k-sample waveforms (optional) ──────────────────────────────────
if Path("waveforms_bkg.npy").is_file() and Path("waveforms_sig.npy").is_file():
    print("Loading raw waveforms …")
    wf_bkg = np.load("waveforms_bkg.npy", mmap_mode="r")
    wf_sig = np.load("waveforms_sig.npy", mmap_mode="r")
    lbl    = np.load("labels_sig.npy")

    sig_idx = np.where(lbl == 1)[0]
    bkg_idx = rng.choice(len(wf_bkg), N_SHOW, replace=False)
    sig_sel = rng.choice(sig_idx,    N_SHOW, replace=False)

    t_raw = np.arange(DS_LEN) * DOWNSAMPLE

    fig, axes = plt.subplots(N_SHOW, 2, figsize=(16, 3 * N_SHOW), sharey=False)
    fig.suptitle("Sample Waveforms — Raw (10 000 samples @ 1 ns/sample)",
                 fontsize=13, fontweight="bold")

    for i in range(N_SHOW):
        for col, wf_arr, idx, title, col_c in [
            (0, wf_bkg, bkg_idx[i], "Background only",    "steelblue"),
            (1, wf_sig, sig_sel[i], "Signal + background", "tomato"),
        ]:
            ax = axes[i, col]
            ax.plot(t_raw, wf_arr[idx], color=col_c, lw=0.7)
            ax.set_ylabel("ADC", fontsize=8)
            if i == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            if i == N_SHOW - 1:
                ax.set_xlabel("Original sample index")
            ax.grid(True, ls=":", alpha=0.3)

    plt.tight_layout()
    plt.savefig("plot_02a_sample_waveforms_raw.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved → plot_02a_sample_waveforms_raw.png")
else:
    print("  waveforms_bkg.npy / waveforms_sig.npy not found — skipping 02a")

# ── 02b — Downsampled 1250-sample waveforms from ml_ready/ ────────────────────
print("Loading ml_ready/ …")
X = np.load(f"{ML_DIR}/X_train.npy")
y = np.load(f"{ML_DIR}/y_train.npy")
mu, sig_stat = np.load(f"{ML_DIR}/norm_stats.npy")

sig_idx = np.where(y == 1)[0]
bkg_idx = np.where(y == 0)[0]
sel_sig = rng.choice(sig_idx, N_SHOW, replace=False)
sel_bkg = rng.choice(bkg_idx, N_SHOW, replace=False)

t_ds = np.arange(DS_LEN) * DOWNSAMPLE   # in original sample units

fig, axes = plt.subplots(N_SHOW, 2, figsize=(16, 3 * N_SHOW), sharey=False)
fig.suptitle("Downsampled Waveforms (1250 samples × 8 ns = 10 μs window)",
             fontsize=13, fontweight="bold")

for i in range(N_SHOW):
    for col, idx, title, col_c in [
        (0, sel_bkg[i], "Background only",    "steelblue"),
        (1, sel_sig[i], "Signal + background", "tomato"),
    ]:
        ax    = axes[i, col]
        wf    = X[idx].astype(np.float32)
        wf_z  = (wf - mu) / (sig_stat + 1e-8)

        ax.plot(t_ds, wf,  color="gray",  lw=0.7, alpha=0.6, label="Raw ADC")
        ax.plot(t_ds, wf_z * sig_stat + mu, color=col_c, lw=0.9, alpha=0.0)
        ax2 = ax.twinx()
        ax2.plot(t_ds, wf_z, color=col_c, lw=0.8, alpha=0.85, label="z-score")
        ax2.set_ylabel("z-score", fontsize=7, color=col_c)
        ax2.tick_params(axis="y", labelcolor=col_c, labelsize=7)

        # signal window
        ax.axvspan(1000, 3000, color="gold", alpha=0.15, label="Signal window")

        ax.set_ylabel("ADC counts", fontsize=8)
        if i == 0:
            ax.set_title(title, fontsize=10, fontweight="bold")
        if i == N_SHOW - 1:
            ax.set_xlabel("Original sample index (ns)")
        ax.grid(True, ls=":", alpha=0.3)
        if i == 0 and col == 0:
            ax.legend(fontsize=7, loc="upper right")

plt.tight_layout()
plt.savefig("plot_02b_sample_waveforms_ds.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_02b_sample_waveforms_ds.png")
