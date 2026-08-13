"""
plot_03_dataset.py — Dataset statistics: class balance, mean waveforms,
                     z-score distribution, signal window illustration.

Memory-efficient: uses mmap_mode="r" and samples for distribution plots.

Outputs:
  plot_03a_class_balance.png
  plot_03b_mean_waveforms.png
  plot_03c_zscore_distribution.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ML_DIR     = "ml_ready"
DOWNSAMPLE = 8
DS_LEN     = 1250
SIG_WIN_LO = 1000   # original sample units
SIG_WIN_HI = 3000
N_SAMPLE   = 5000   # events to sample for distribution plots (avoids OOM)
SEED       = 42
rng        = np.random.default_rng(SEED)

print("Loading ml_ready/ (mmap) …")
mu, sig_n = np.load(f"{ML_DIR}/norm_stats.npy")

# Load with mmap — no full copy in RAM
X_train = np.load(f"{ML_DIR}/X_train.npy", mmap_mode="r")
y_train = np.load(f"{ML_DIR}/y_train.npy")
X_val   = np.load(f"{ML_DIR}/X_val.npy",   mmap_mode="r")
y_val   = np.load(f"{ML_DIR}/y_val.npy")
X_test  = np.load(f"{ML_DIR}/X_test.npy",  mmap_mode="r")
y_test  = np.load(f"{ML_DIR}/y_test.npy")

t_ds = np.arange(DS_LEN) * DOWNSAMPLE

# ── 03a — Class balance ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Dataset Statistics", fontsize=13, fontweight="bold")

for ax, X, y, split in [(axes[0], X_train, y_train, "Train"),
                          (axes[1], X_val,   y_val,   "Validation"),
                          (axes[2], X_test,  y_test,  "Test")]:
    n_sig = int(y.sum())
    n_bkg = len(y) - n_sig
    bars = ax.bar(["Background", "Signal"], [n_bkg, n_sig],
                  color=["steelblue", "tomato"], edgecolor="white", width=0.5)
    for bar, n in zip(bars, [n_bkg, n_sig]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f"{n:,}\n({100*n/len(y):.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Events")
    ax.set_title(f"{split}  (N={len(y):,})")
    ax.grid(True, ls=":", alpha=0.4, axis="y")
    ax.set_ylim(0, max(n_bkg, n_sig) * 1.18)

plt.tight_layout()
plt.savefig("plot_03a_class_balance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_03a_class_balance.png")

# ── 03b — Mean waveforms ───────────────────────────────────────────────────────
# Compute mean and std incrementally across splits to avoid full concatenation
print("  Computing mean waveforms …")

def online_mean_std(X_mmap, y, label):
    """Compute per-class mean waveform using mmap without loading full array."""
    idx_sig = np.where(y == 1)[0]
    idx_bkg = np.where(y == 0)[0]
    # Load only what's needed — process in chunks of 1000
    def chunk_mean_std(X, idx):
        n = len(idx)
        mean = np.zeros(DS_LEN, dtype=np.float64)
        M2   = np.zeros(DS_LEN, dtype=np.float64)
        count = 0
        for start in range(0, n, 1000):
            batch_idx = idx[start:start+1000]
            batch = X[batch_idx].astype(np.float64)
            batch_z = (batch - mu) / (sig_n + 1e-8)
            for row in batch_z:
                count += 1
                delta  = row - mean
                mean  += delta / count
                M2    += delta * (row - mean)
        std = np.sqrt(M2 / max(count - 1, 1))
        return mean, std, count
    m_s, s_s, n_s = chunk_mean_std(X_mmap, idx_sig)
    m_b, s_b, n_b = chunk_mean_std(X_mmap, idx_bkg)
    print(f"    {label}: sig={n_s}, bkg={n_b}")
    return m_s, s_s, m_b, s_b

# Use training set for mean waveform (largest statistics)
ms, ss, mb, sb = online_mean_std(X_train, y_train, "train")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fig.suptitle("Mean z-score Waveform: Signal vs Background (train set)",
             fontsize=13, fontweight="bold")

ax = axes[0]
ax.plot(t_ds, ms, color="tomato",    lw=1.5, label="Signal mean")
ax.plot(t_ds, mb, color="steelblue", lw=1.5, label="Background mean")
ax.fill_between(t_ds, ms - ss, ms + ss, color="tomato",    alpha=0.15)
ax.fill_between(t_ds, mb - sb, mb + sb, color="steelblue", alpha=0.15)
ax.axvspan(SIG_WIN_LO, SIG_WIN_HI, color="gold", alpha=0.2, label="Signal window")
ax.set_ylabel("Mean z-score")
ax.set_title("Mean ± 1σ across all training events")
ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[1]
diff = ms - mb
ax.plot(t_ds, diff, color="black", lw=1.5, label="Signal − Background")
ax.axhline(0, color="gray", lw=0.8, ls="--")
ax.axvspan(SIG_WIN_LO, SIG_WIN_HI, color="gold", alpha=0.2, label="Signal window")
ax.fill_between(t_ds, diff, 0, where=diff > 0, color="tomato",    alpha=0.3)
ax.fill_between(t_ds, diff, 0, where=diff < 0, color="steelblue", alpha=0.3)
ax.set_xlabel("Original sample index (ns)")
ax.set_ylabel("Mean difference (z-score)")
ax.set_title("Discriminating power: mean signal − mean background")
ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_03b_mean_waveforms.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_03b_mean_waveforms.png")

# ── 03c — Z-score value distribution (sampled subset) ─────────────────────────
print(f"  Sampling {N_SAMPLE} events per class for distribution plots …")

sig_idx = np.where(y_train == 1)[0]
bkg_idx = np.where(y_train == 0)[0]
sel_sig = rng.choice(sig_idx, min(N_SAMPLE, len(sig_idx)), replace=False)
sel_bkg = rng.choice(bkg_idx, min(N_SAMPLE, len(bkg_idx)), replace=False)

X_sig_z = (X_train[sel_sig].astype(np.float32) - mu) / (sig_n + 1e-8)
X_bkg_z = (X_train[sel_bkg].astype(np.float32) - mu) / (sig_n + 1e-8)

win_lo_bin = SIG_WIN_LO // DOWNSAMPLE
win_hi_bin = SIG_WIN_HI // DOWNSAMPLE

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Z-score Feature Distribution (sampled)", fontsize=13, fontweight="bold")

ax = axes[0]
bins = np.linspace(-15, 5, 100)
ax.hist(X_bkg_z.ravel(), bins=bins, density=True, color="steelblue", alpha=0.6,
        label=f"Background  (N={len(sel_bkg):,})")
ax.hist(X_sig_z.ravel(), bins=bins, density=True, color="tomato",    alpha=0.6,
        label=f"Signal  (N={len(sel_sig):,})")
ax.set_xlabel("z-score value"); ax.set_ylabel("Density")
ax.set_title("All 1250 time bins")
ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4); ax.set_yscale("log")

ax = axes[1]
ax.hist(X_bkg_z[:, win_lo_bin:win_hi_bin].ravel(), bins=bins, density=True,
        color="steelblue", alpha=0.6, label="Background")
ax.hist(X_sig_z[:, win_lo_bin:win_hi_bin].ravel(), bins=bins, density=True,
        color="tomato",    alpha=0.6, label="Signal")
ax.set_xlabel("z-score value"); ax.set_ylabel("Density")
ax.set_title(f"Signal window bins only (DS bins {win_lo_bin}–{win_hi_bin})")
ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4); ax.set_yscale("log")

plt.tight_layout()
plt.savefig("plot_03c_zscore_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_03c_zscore_distribution.png")
