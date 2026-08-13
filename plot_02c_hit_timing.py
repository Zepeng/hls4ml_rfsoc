"""
plot_02c_hit_timing.py — Hit time distributions from ROOT files.

Plots:
  1. Background peak start times (PeakStart from MCBkg ROOT file)
     across the full 35 000 ns window and within the 10 000 ns waveform window.
  2. Signal scintillation time profile (TF1 ScPro from CsIScPro.root).
  3. Signal neutrino arrival time distributions by type (Dis_E_T.root).
  4. Overlay: background + signal timing in the waveform window.

Outputs:
  plot_02c_bkg_hit_timing.png
  plot_02c_sig_timing.png
  plot_02c_timing_overlay.png
"""

import numpy as np
import awkward as ak
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Configuration (match waveforms_sig.py) ────────────────────────────────────
ROOT_FILE    = "MCBkg5000_10stats_0.root"
DIST_DIR     = "/home/zepengli/CsI/UCAS_CryoCsI_SinglePE/MCWave/PeakDis_Sig"
WAVEFORM_LEN = 10_000   # ns (1 GS/s)
MAX_T        = 35_000   # ns  full MC window
SIG_OFF_MIN  = 1_000    # sample index (= ns)
SIG_OFF_MAX  = 3_000
WINDOW_STARTS = [0, 5000, 10000, 15000, 20000, 25000]  # sliding windows

# ── Load background ROOT file ──────────────────────────────────────────────────
print(f"Loading {ROOT_FILE} …")
with uproot.open(ROOT_FILE) as f:
    tree           = f["MCBkg"]
    n_peaks        = tree["N_Peaks"].array(library="np")
    peak_start_all = tree["PeakStart"].array(library="ak")
    peak_q_all     = tree["PeakQ"].array(library="ak")

n_events = len(n_peaks)
print(f"  {n_events:,} MC events  "
      f"  total hits: {int(ak.sum(ak.num(peak_start_all))):,}")

# Flatten all hit times and charges (full 35 000 ns window)
ts_flat = np.asarray(ak.flatten(peak_start_all), dtype=np.float32)
qs_flat = np.asarray(ak.flatten(peak_q_all),     dtype=np.float32)

# Hits that fall within at least one 10 000 ns sliding window
in_any_window = np.zeros(len(ts_flat), dtype=bool)
for ws in WINDOW_STARTS:
    in_any_window |= (ts_flat >= ws) & (ts_flat < ws + WAVEFORM_LEN)

# ── plot_02c_bkg_hit_timing.png ───────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Background MC Hit Time & Charge Distributions", fontsize=13, fontweight="bold")

ax = axes[0, 0]
ax.hist(ts_flat, bins=175, range=(0, MAX_T), color="steelblue",
        edgecolor="none", density=True)
for ws in WINDOW_STARTS:
    ax.axvspan(ws, ws + WAVEFORM_LEN, color="gold", alpha=0.15)
ax.axvspan(0, WAVEFORM_LEN, color="gold", alpha=0.3,
           label=f"6 × 10 μs sliding windows")
ax.set_xlabel("Hit time (ns)")
ax.set_ylabel("Density")
ax.set_title("All background hits — full 35 μs window")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[0, 1]
ax.hist(ts_flat[in_any_window] % WAVEFORM_LEN, bins=100, range=(0, WAVEFORM_LEN),
        color="steelblue", edgecolor="none", density=True)
ax.axvspan(SIG_OFF_MIN, SIG_OFF_MAX, color="gold", alpha=0.3,
           label="Signal injection window")
ax.set_xlabel("Window-relative hit time (ns)")
ax.set_ylabel("Density")
ax.set_title("Background hits within any 10 μs window")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[1, 0]
ax.hist(qs_flat, bins=80, range=(0, 20), color="steelblue",
        edgecolor="none", density=True)
ax.set_xlabel("Hit charge (PE)")
ax.set_ylabel("Density")
ax.set_title("Background hit charge distribution")
ax.grid(True, ls=":", alpha=0.4)
ax.set_yscale("log")

ax = axes[1, 1]
bins_t = np.linspace(0, WAVEFORM_LEN, 101)
bins_q = np.linspace(0,           20,  81)
ts_win = ts_flat[in_any_window] % WAVEFORM_LEN
qs_win = qs_flat[in_any_window]
h, xe, ye = np.histogram2d(ts_win, qs_win, bins=[bins_t, bins_q])
im = ax.pcolormesh(xe, ye, h.T, cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=1))
ax.axvspan(SIG_OFF_MIN, SIG_OFF_MAX, color="gold", alpha=0.2, label="Signal window")
ax.set_xlabel("Window-relative hit time (ns)")
ax.set_ylabel("Hit charge (PE)")
ax.set_title("Background: time vs charge (2D)")
ax.legend(fontsize=8)
plt.colorbar(im, ax=ax, label="Counts")

plt.tight_layout()
plt.savefig("plot_02c_bkg_hit_timing.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_02c_bkg_hit_timing.png")

# ── Load signal distributions ──────────────────────────────────────────────────
dist_dir = Path(DIST_DIR)
if not dist_dir.is_dir():
    print(f"\n  {DIST_DIR} not found — skipping signal timing plots")
    exit(0)

print(f"\nLoading signal distributions from {DIST_DIR} …")

# Scintillation time profile (TF1 ScPro) — photon emission time
with uproot.open(dist_dir / "CsIScPro.root") as f:
    tf1 = f["ScPro"]
    saved = tf1.member("fSave")
    if saved is not None and len(saved) > 2:
        y_scpro = np.array(saved[:-2], dtype=np.float64)
        x_lo, x_hi = float(saved[-2]), float(saved[-1])
        x_scpro = np.linspace(x_lo, x_hi, len(y_scpro))
    else:
        x_lo = float(tf1.member("fXmin"))
        x_hi = float(tf1.member("fXmax"))
        x_scpro = np.linspace(x_lo, x_hi, 1000)
        y_scpro = np.ones(1000)   # fallback flat

y_scpro = np.clip(y_scpro, 0, None)
y_scpro /= (y_scpro * (x_scpro[1] - x_scpro[0])).sum()   # normalise to density
print(f"  ScPro: x=[{x_lo:.1f}, {x_hi:.1f}] ns  ({len(x_scpro)} points)")

# Neutrino arrival time histograms
nu_types = {
    "ν_μ":      "T_v_mu_H",
    "ν̄_μ":     "T_v_anti_mu_H",
    "ν_e":      "T_v_e_H",
}
nu_times = {}
with uproot.open(dist_dir / "Dis_E_T.root") as f:
    for label, key in nu_types.items():
        h = f[key]
        edges  = np.array(h.axes[0].edges(), dtype=np.float64)
        counts = np.clip(np.array(h.values(), dtype=np.float64).ravel(), 0, None)
        nu_times[label] = (edges, counts)
        print(f"  {label}: {key}  ({len(counts)} bins, range [{edges[0]:.0f}, {edges[-1]:.0f}] ns)")

# ── plot_02c_sig_timing.png ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Signal Timing Distributions", fontsize=13, fontweight="bold")

ax = axes[0]
ax.plot(x_scpro / 2.0, y_scpro * 2.0, color="tomato", lw=2,
        label="CsI[Tl] scintillation profile (ScPro)")
ax.set_xlabel("Time relative to interaction (sample index, 1 ns/sample)")
ax.set_ylabel("Probability density")
ax.set_title("Photon emission time profile")
ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4)
ax.set_xlim(0, None)

cols = ["tomato", "steelblue", "seagreen"]
ax = axes[1]
for (label, (edges, counts)), col in zip(nu_times.items(), cols):
    centres = 0.5 * (edges[:-1] + edges[1:])
    total   = counts.sum()
    if total > 0:
        ax.step(centres, counts / total, where="mid", color=col, lw=2, label=label)
ax.set_xlabel("Neutrino arrival time (ns)")
ax.set_ylabel("Probability density")
ax.set_title("Neutrino arrival time by type (relative to beam)")
ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_02c_sig_timing.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_02c_sig_timing.png")

# ── plot_02c_timing_overlay.png — signal vs background in waveform window ─────
fig, ax = plt.subplots(figsize=(11, 5))
fig.suptitle("Hit Timing in 10 μs Waveform Window — Signal vs Background",
             fontsize=13, fontweight="bold")

# Background: normalised density in window
t_win = ts_flat[in_any_window] % WAVEFORM_LEN
ax.hist(t_win, bins=100, range=(0, WAVEFORM_LEN), density=True,
        color="steelblue", alpha=0.5, edgecolor="none", label="Background hits")

# Signal: scintillation profile convolved with uniform start time
# Average over all possible sig_starts in [SIG_OFF_MIN, SIG_OFF_MAX]
sig_profile = np.zeros(WAVEFORM_LEN)
for start in range(SIG_OFF_MIN, SIG_OFF_MAX + 1, 10):
    t_abs = x_scpro / 2.0 + start    # sample index
    mask  = (t_abs >= 0) & (t_abs < WAVEFORM_LEN)
    for ti, yi in zip(t_abs[mask], y_scpro[mask]):
        bin_i = int(ti)
        if 0 <= bin_i < WAVEFORM_LEN:
            sig_profile[bin_i] += yi
sig_profile /= sig_profile.sum()
t_bins = np.arange(WAVEFORM_LEN)
ax.plot(t_bins, sig_profile * WAVEFORM_LEN / 100,
        color="tomato", lw=2, label="Signal photon hits (avg over start times)")

ax.axvspan(SIG_OFF_MIN, SIG_OFF_MAX, color="gold", alpha=0.2,
           label=f"Signal injection window [{SIG_OFF_MIN}, {SIG_OFF_MAX}] ns")
ax.set_xlabel("Window-relative time (ns / sample index)")
ax.set_ylabel("Density")
ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4)
ax.set_xlim(0, WAVEFORM_LEN)

plt.tight_layout()
plt.savefig("plot_02c_timing_overlay.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_02c_timing_overlay.png")

# ── plot_02c_variables.png — BkgQ_win, SigIntegral, n_bkg_hits distributions ─
print("\nComputing per-event background charge in window …")
MIN_TOTAL_Q  = 5.0
WAVEFORM_LEN = 10_000

# Per-event: total charge and hit count in [0, WAVEFORM_LEN) using first window
bkg_q_win    = []
n_bkg_hits   = []
for evt_ts, evt_qs in zip(peak_start_all, peak_q_all):
    ts  = np.asarray(evt_ts, dtype=np.float32)
    qs  = np.asarray(evt_qs, dtype=np.float32)
    mask = ts < WAVEFORM_LEN
    bkg_q_win.append(float(qs[mask].sum()))
    n_bkg_hits.append(int(mask.sum()))

bkg_q_win  = np.array(bkg_q_win)
n_bkg_hits = np.array(n_bkg_hits)
print(f"  BkgQ_win : mean={bkg_q_win.mean():.2f}  "
      f"median={np.median(bkg_q_win):.2f}  "
      f"p90={np.percentile(bkg_q_win,90):.2f} PE")
print(f"  n_bkg_hits: mean={n_bkg_hits.mean():.1f}  "
      f"median={np.median(n_bkg_hits):.0f}")

# Signal energy distributions from Dis_E_T.root
nu_energies = {}
with uproot.open(dist_dir / "Dis_E_T.root") as f:
    for label, key in [("ν_μ", "E_v_mu"),
                        ("ν̄_μ", "E_v_anti_mu"),
                        ("ν_e", "E_v_e")]:
        h      = f[key]
        edges  = np.array(h.axes[0].edges(), dtype=np.float64)
        counts = np.clip(np.array(h.values(), dtype=np.float64).ravel(), 0, None)
        nu_energies[label] = (edges, counts)

# Sample signal energies for overlay
rng_plot = np.random.default_rng(42)
sig_e_samples = []
for label, (edges, counts) in nu_energies.items():
    centres = 0.5 * (edges[:-1] + edges[1:])
    total   = counts.sum()
    if total > 0:
        probs   = counts / total
        samples = rng_plot.choice(centres, size=len(bkg_q_win) // 3, p=probs)
        sig_e_samples.append(samples)
sig_e_all = np.concatenate(sig_e_samples) if sig_e_samples else np.array([])

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Event-Level Variables: Background Q and Signal Energy",
             fontsize=13, fontweight="bold")

# 1. Background Q in window distribution
ax = axes[0, 0]
bins_q = np.linspace(0, np.percentile(bkg_q_win, 99), 80)
ax.hist(bkg_q_win, bins=bins_q, color="steelblue",
        edgecolor="none", density=True, label="BkgQ_win")
ax.axvline(MIN_TOTAL_Q, color="tomato", ls="--", lw=1.5,
           label=f"MIN_TOTAL_Q = {MIN_TOTAL_Q} PE")
ax.set_xlabel("Background charge in window (PE)")
ax.set_ylabel("Density")
ax.set_title(f"BkgQ_win  (N={len(bkg_q_win):,} events, first 10 μs window)")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

# 2. Signal energy (SigIntegral proxy) by neutrino type
ax = axes[0, 1]
cols = ["tomato", "steelblue", "seagreen"]
for (label, (edges, counts)), col in zip(nu_energies.items(), cols):
    centres = 0.5 * (edges[:-1] + edges[1:])
    total   = counts.sum()
    if total > 0:
        ax.step(centres, counts / total / np.diff(edges),
                where="mid", color=col, lw=2, label=label)
ax.axvline(MIN_TOTAL_Q, color="black", ls="--", lw=1.5,
           label=f"MIN_TOTAL_Q = {MIN_TOTAL_Q} PE")
ax.set_xlabel("Signal energy / SigIntegral (PE)")
ax.set_ylabel("Probability density")
ax.set_title("Signal energy distribution by neutrino type")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

# 3. Overlay: BkgQ_win vs SigIntegral — separation
ax = axes[1, 0]
q_max = max(np.percentile(bkg_q_win, 99),
            np.percentile(sig_e_all, 99) if len(sig_e_all) else 50)
bins_ov = np.linspace(0, q_max, 80)
ax.hist(bkg_q_win, bins=bins_ov, density=True, color="steelblue",
        alpha=0.6, edgecolor="none", label="Background Q_win")
if len(sig_e_all):
    ax.hist(sig_e_all, bins=bins_ov, density=True, color="tomato",
            alpha=0.6, edgecolor="none", label="Signal SigIntegral (all ν types)")
ax.axvline(MIN_TOTAL_Q, color="black", ls="--", lw=1.5,
           label=f"MIN_TOTAL_Q = {MIN_TOTAL_Q} PE")
ax.set_xlabel("Charge / Energy (PE)")
ax.set_ylabel("Density")
ax.set_title("BkgQ_win vs Signal SigIntegral — charge separation")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

# 4. Number of background hits in window
ax = axes[1, 1]
bins_n = np.arange(0, np.percentile(n_bkg_hits, 99) + 2) - 0.5
ax.hist(n_bkg_hits, bins=bins_n, color="steelblue",
        edgecolor="white", density=True)
ax.set_xlabel("Number of background peaks in window")
ax.set_ylabel("Density")
ax.set_title(f"Background peaks per event in 10 μs window\n"
             f"mean={n_bkg_hits.mean():.1f}  "
             f"median={np.median(n_bkg_hits):.0f}  "
             f"p90={np.percentile(n_bkg_hits,90):.0f}")
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_02c_variables.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_02c_variables.png")
