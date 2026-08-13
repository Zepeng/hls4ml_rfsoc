"""
plot_01_libraries.py — Baseline noise library and single-PE pulse library.

Outputs:
  plot_01a_baseline_library.png
  plot_01b_pulse_library.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASELINE_FILE = "baseline_library.npy"
PULSE_FILE    = "pulse_library.npy"
PRE_SAMPLES   = 10
POST_SAMPLES  = 45
N_SHOW        = 6
SEED          = 42
rng = np.random.default_rng(SEED)

# ── 01a — Baseline library ─────────────────────────────────────────────────────
print("Loading baseline library …")
baseline_lib = np.load(BASELINE_FILE, mmap_mode="r")
n_bl, bl_len = baseline_lib.shape
print(f"  {n_bl} baselines × {bl_len} samples")

idx = rng.choice(n_bl, N_SHOW, replace=False)
t   = np.arange(bl_len)

fig, axes = plt.subplots(2, 1, figsize=(12, 6),
                          gridspec_kw={"height_ratios": [2, 1]})
fig.suptitle("Baseline Noise Library", fontsize=13, fontweight="bold")

ax = axes[0]
for i, k in enumerate(idx):
    ax.plot(t, baseline_lib[k], lw=0.6, alpha=0.8,
            label=f"sample {k}")
ax.set_xlabel("Sample index")
ax.set_ylabel("ADC counts (baseline-subtracted)")
ax.set_title(f"{N_SHOW} random baseline waveforms (of {n_bl} total)")
ax.legend(fontsize=7, ncol=3)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[1]
flat = baseline_lib[rng.choice(n_bl, 200, replace=False)].ravel()
ax.hist(flat, bins=100, color="steelblue", edgecolor="none", density=True)
ax.set_xlabel("ADC counts")
ax.set_ylabel("Density")
ax.set_title("Noise amplitude distribution (200 baselines, all samples)")
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_01a_baseline_library.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_01a_baseline_library.png")

# ── 01b — Pulse library ────────────────────────────────────────────────────────
print("Loading pulse library …")
pulse_lib = np.load(PULSE_FILE)
n_pl, pulse_len = pulse_lib.shape
pulse_mins  = np.abs(pulse_lib[:, PRE_SAMPLES])
templates   = (pulse_lib / pulse_mins[:, None]).astype(np.float32)
print(f"  {n_pl} pulse templates × {pulse_len} samples")

idx2 = rng.choice(n_pl, N_SHOW, replace=False)
tp   = np.arange(pulse_len) - PRE_SAMPLES   # time relative to peak

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Single-PE Pulse Library", fontsize=13, fontweight="bold")

ax = axes[0]
for k in idx2:
    ax.plot(tp, templates[k], lw=1.0, alpha=0.8)
ax.axvline(0, color="black", lw=0.8, ls="--", label="peak")
ax.set_xlabel("Time relative to peak (samples)")
ax.set_ylabel("Normalised amplitude")
ax.set_title(f"{N_SHOW} random pulse templates (of {n_pl} total)")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[1]
ax.plot(tp, templates.mean(axis=0), color="tomato", lw=2, label="Mean template")
ax.fill_between(tp,
                templates.mean(axis=0) - templates.std(axis=0),
                templates.mean(axis=0) + templates.std(axis=0),
                color="tomato", alpha=0.25, label="±1σ")
ax.axvline(0, color="black", lw=0.8, ls="--")
ax.set_xlabel("Time relative to peak (samples)")
ax.set_ylabel("Normalised amplitude")
ax.set_title("Mean ± 1σ pulse shape")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_01b_pulse_library.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_01b_pulse_library.png")
