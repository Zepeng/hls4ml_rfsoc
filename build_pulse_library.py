"""
Build a PMT pulse library from DT5751 data.
Selects single-PE waveforms (AMP_LO <= amplitude < AMP_HI), subtracts the
per-waveform baseline, locates the pulse minimum, and extracts
PRE_SAMPLES points before + 1 at minimum + POST_SAMPLES after.
Saves the result as a 2-D float32 array (N_pulses, PRE_SAMPLES + 1 + POST_SAMPLES).
"""

import uproot
import numpy as np
import matplotlib.pyplot as plt
import argparse

# ── Configuration ──────────────────────────────────────────────────────────────
ROOT_FILE       = "DT5751.root"
SAVE_FILE       = "pulse_library.npy"
AMP_LO          = 4.5          # lower amplitude bound (ADC counts above baseline)
AMP_HI          = 7.0          # upper amplitude bound
BASELINE_WINDOW = 50           # samples at start used for baseline estimation
PRE_SAMPLES     = 10           # samples to keep before pulse minimum
POST_SAMPLES    = 45           # samples to keep after pulse minimum
NS_PER_SAMPLE   = 1            # DT5751 at 1 GS/s → 1 ns/sample
PULSE_LEN       = PRE_SAMPLES + 1 + POST_SAMPLES   # 56
SEARCH_START    = BASELINE_WINDOW                  # skip baseline window when searching
MAX_EVENTS      = 60_000
N_PLOT          = 9
SEED            = 42


def compute_amplitude(wf, baseline_window=BASELINE_WINDOW):
    wf_f = np.asarray(wf, dtype=np.float32)
    baseline = wf_f[:baseline_window].mean()
    # Pulse is negative-going: amplitude = depth of the dip below baseline.
    # Consistent with extract_pulse which uses argmin to locate the pulse.
    amplitude = baseline - wf_f[baseline_window:].min()
    return amplitude, baseline


def extract_pulse(wf_sub, pre=PRE_SAMPLES, post=POST_SAMPLES, search_start=SEARCH_START):
    """
    Find the minimum of wf_sub after `search_start` and extract a window of
    (pre + 1 + post) samples centred on it.
    Returns the pulse array, or None if the minimum is too close to either edge.
    """
    search_region = wf_sub[search_start:]
    local_min_idx = int(np.argmin(search_region))
    min_idx = local_min_idx + search_start

    start = min_idx - pre
    stop  = min_idx + post + 1
    if start < 0 or stop > len(wf_sub):
        return None, min_idx

    return wf_sub[start:stop].copy(), min_idx


def main(root_file, save_file, amp_lo, amp_hi, max_events, n_plot, seed):
    rng = np.random.default_rng(seed)

    print(f"Opening {root_file} …")
    with uproot.open(root_file) as f:
        tree = f["WaveDump"]
        waveforms = tree["waveform_ch0"].array(library="np", entry_stop=max_events)

    print(f"  Loaded {len(waveforms):,} waveforms.")

    # ── Select single-PE waveforms ─────────────────────────────────────────────
    pulses      = []
    min_indices = []
    n_skipped   = 0

    for wf in waveforms:
        amp, baseline = compute_amplitude(wf)
        if not (amp_lo <= amp < amp_hi):
            continue

        wf_sub = np.asarray(wf, dtype=np.float32) - baseline
        pulse, min_idx = extract_pulse(wf_sub)
        if pulse is None:
            n_skipped += 1
            continue

        pulses.append(pulse)
        min_indices.append(min_idx)

    n_pulses = len(pulses)
    print(f"  Single-PE waveforms ({amp_lo} <= amp < {amp_hi}): {n_pulses + n_skipped:,}")
    print(f"  Skipped (edge overflow):  {n_skipped:,}")
    print(f"  Saved to library:         {n_pulses:,}")

    if n_pulses == 0:
        raise RuntimeError("No pulses extracted — check amplitude cuts.")

    library = np.array(pulses, dtype=np.float32)
    np.save(save_file, library)
    print(f"\nSaved → {save_file}  shape={library.shape}  dtype={library.dtype}")

    t_pulse = np.arange(PULSE_LEN) * NS_PER_SAMPLE
    t_min   = PRE_SAMPLES * NS_PER_SAMPLE

    # ── Sample pulse plots ─────────────────────────────────────────────────────
    print("\nPlotting sample pulses …")
    n_plot_actual = min(n_plot, n_pulses)
    ncols = 3
    nrows = (n_plot_actual + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), squeeze=False)

    plot_indices = rng.choice(n_pulses, size=n_plot_actual, replace=False)
    for idx, pi in enumerate(plot_indices):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        ax.plot(t_pulse - t_min, library[pi], lw=1.0, color="darkorange")
        ax.axvline(0, color="gray", lw=0.8, ls="--", label="minimum")
        ax.axhline(0, color="gray", lw=0.5, ls=":")
        ax.set_title(
            f"Pulse {pi}  |  min={library[pi][PRE_SAMPLES]:.2f} ADC\n"
            f"  raw min_idx={min_indices[pi]}",
            fontsize=8,
        )
        ax.set_xlabel("Time rel. to minimum (ns)")
        ax.set_ylabel("ADC − baseline")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for idx in range(n_plot_actual, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(
        f"Single-PE pulse library  ({amp_lo} ≤ amp < {amp_hi} ADC)\n"
        f"{PRE_SAMPLES} samples before + 1 at minimum + {POST_SAMPLES} after",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig("pulse_library_samples.png", dpi=150)
    print("Saved → pulse_library_samples.png")

    # ── Average pulse shape ────────────────────────────────────────────────────
    mean_pulse = library.mean(axis=0)
    std_pulse  = library.std(axis=0)
    t_rel      = (np.arange(PULSE_LEN) - PRE_SAMPLES) * NS_PER_SAMPLE

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.fill_between(t_rel, mean_pulse - std_pulse, mean_pulse + std_pulse,
                     alpha=0.3, color="darkorange", label="±1σ")
    ax2.plot(t_rel, mean_pulse, color="darkorange", lw=1.5, label="mean pulse")
    ax2.axvline(0, color="gray", lw=0.8, ls="--")
    ax2.axhline(0, color="gray", lw=0.5, ls=":")
    ax2.set_xlabel("Time relative to minimum (ns)")
    ax2.set_ylabel("ADC − baseline")
    ax2.set_title(f"Average single-PE pulse shape  (N={n_pulses:,})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("pulse_library_average.png", dpi=150)
    print("Saved → pulse_library_average.png")

    # ── Pulse minimum distribution ─────────────────────────────────────────────
    min_vals = library[:, PRE_SAMPLES]
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    ax3.hist(min_vals, bins=100, color="steelblue", edgecolor="none")
    ax3.set_xlabel("Pulse minimum value (ADC − baseline)")
    ax3.set_ylabel("Pulses")
    ax3.set_title("Distribution of pulse minimum values")
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("pulse_library_min_dist.png", dpi=150)
    print("Saved → pulse_library_min_dist.png")

    print(f"\nSummary:")
    print(f"  Amplitude cut         : [{amp_lo}, {amp_hi}) ADC")
    print(f"  Pulse window          : {PRE_SAMPLES} + 1 + {POST_SAMPLES} = {PULSE_LEN} samples")
    print(f"  Pulses in library     : {n_pulses:,}")
    print(f"  Mean pulse minimum    : {min_vals.mean():.3f} ± {min_vals.std():.3f} ADC")
    print(f"  Mean pulse shape min  : {mean_pulse.min():.3f} ADC  at t={t_rel[mean_pulse.argmin()]:.0f} ns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build PMT pulse library from DT5751.root")
    parser.add_argument("--root-file",  default=ROOT_FILE)
    parser.add_argument("--save-file",  default=SAVE_FILE)
    parser.add_argument("--amp-lo",     type=float, default=AMP_LO)
    parser.add_argument("--amp-hi",     type=float, default=AMP_HI)
    parser.add_argument("--ns-per-sample", type=int, default=NS_PER_SAMPLE,
                        help="Nanoseconds per sample (default 1 for 1 GS/s)")
    parser.add_argument("--max-events", type=int,   default=MAX_EVENTS)
    parser.add_argument("--n-plot",     type=int,   default=N_PLOT)
    parser.add_argument("--seed",       type=int,   default=SEED)
    args = parser.parse_args()
    main(args.root_file, args.save_file, args.amp_lo, args.amp_hi,
         args.max_events, args.n_plot, args.seed)
