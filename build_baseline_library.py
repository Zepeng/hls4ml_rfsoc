"""
Build a baseline library from DT5751 data.
Selects noise-only waveforms (amplitude < AMP_MAX), subtracts the per-waveform
baseline, then stitches N_STITCH consecutive waveforms into one baseline sample.
Saves the result as a 2-D float32 array (N_samples, N_STITCH * waveform_length).
"""

import uproot
import numpy as np
import matplotlib.pyplot as plt
import argparse

# ── Configuration ──────────────────────────────────────────────────────────────
ROOT_FILE       = "DT5751.root"
SAVE_FILE       = "baseline_library.npy"
AMP_MAX         = 4.0          # max |deviation| from baseline allowed (both signs)
N_STITCH        = 10           # waveforms to concatenate per baseline sample
BASELINE_WINDOW = 50           # samples at start used for baseline estimation
NS_PER_SAMPLE   = 1            # DT5751 at 1 GS/s → 1 ns/sample
MAX_EVENTS      = 60_000       # entry_stop passed to uproot
N_PLOT          = 8            # number of stitched baselines to plot
SEED            = 42


def compute_amplitude(wf, baseline_window=BASELINE_WINDOW):
    wf_f = np.asarray(wf, dtype=np.float32)
    baseline = wf_f[:baseline_window].mean()
    wf_sub = wf_f - baseline
    # Use max absolute deviation so large negative spikes also get rejected
    amplitude = np.abs(wf_sub).max()
    return amplitude, baseline


def main(root_file, save_file, amp_max, n_stitch, ns_per_sample, max_events, n_plot, seed):
    rng = np.random.default_rng(seed)

    print(f"Opening {root_file} …")
    with uproot.open(root_file) as f:
        tree = f["WaveDump"]
        waveforms = tree["waveform_ch0"].array(library="np", entry_stop=max_events)

    print(f"  Loaded {len(waveforms):,} waveforms.")

    # ── Pass 1: collect indices of noise waveforms (no float32 copies) ─────────
    noise_indices = []
    for i, wf in enumerate(waveforms):
        amp, _ = compute_amplitude(wf)
        if amp < amp_max:
            noise_indices.append(i)

    n_noise = len(noise_indices)
    print(f"  Noise-only waveforms (amp < {amp_max}): {n_noise:,}")

    if n_noise < n_stitch:
        raise RuntimeError(f"Not enough noise waveforms ({n_noise}) to stitch {n_stitch}.")

    wf_len = len(waveforms[noise_indices[0]])
    stitched_len = n_stitch * wf_len
    n_samples = n_noise // n_stitch
    print(f"  Waveform length: {wf_len} samples")
    print(f"  Stitched length: {stitched_len} samples  ({n_stitch} × {wf_len})")
    print(f"  Library samples: {n_samples:,}")

    # ── Pass 2: write stitched baselines directly to memmap ────────────────────
    # Shuffle indices so stitched groups are not sequential
    rng.shuffle(noise_indices)
    noise_indices = noise_indices[: n_samples * n_stitch]

    library = np.lib.format.open_memmap(
        save_file, mode="w+", dtype=np.float32, shape=(n_samples, stitched_len)
    )
    for i in range(n_samples):
        group = noise_indices[i * n_stitch : (i + 1) * n_stitch]
        for k, idx in enumerate(group):
            wf_f = np.asarray(waveforms[idx], dtype=np.float32)
            wf_sub = wf_f - wf_f.mean()
            library[i, k * wf_len : (k + 1) * wf_len] = wf_sub

    del library  # flush memmap to disk
    print(f"\nSaved → {save_file}  shape=({n_samples}, {stitched_len})  dtype=float32")

    library = np.load(save_file, mmap_mode="r")  # re-open read-only for plots

    # ── Sample plots ───────────────────────────────────────────────────────────
    print("\nPlotting sample stitched baselines …")
    n_plot_actual = min(n_plot, n_samples)
    ncols = 2
    nrows = (n_plot_actual + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3 * nrows), squeeze=False)

    plot_indices = rng.choice(n_samples, size=n_plot_actual, replace=False)
    t = np.arange(stitched_len) * ns_per_sample

    for idx, sample_idx in enumerate(plot_indices):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        baseline_wf = library[sample_idx]
        ax.plot(t, baseline_wf, lw=0.6, color="steelblue")
        # Mark stitch boundaries
        for k in range(1, n_stitch):
            ax.axvline(k * wf_len * ns_per_sample, color="red", lw=0.8, ls="--", alpha=0.5)
        ax.axhline(0, color="gray", lw=0.5, ls=":")
        ax.set_title(f"Baseline sample {sample_idx}  |  σ={baseline_wf.std():.3f} ADC", fontsize=9)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("ADC − baseline")
        ax.grid(True, alpha=0.3)

    for idx in range(n_plot_actual, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(
        f"Stitched baseline samples  (amp < {amp_max} ADC, {n_stitch} waveforms per sample)\n"
        f"Red dashes = stitch boundaries",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig("baseline_library_samples.png", dpi=150)
    print("Saved → baseline_library_samples.png")

    # ── Noise RMS distribution ─────────────────────────────────────────────────
    rms_vals = library.std(axis=1)
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.hist(rms_vals, bins=100, color="steelblue", edgecolor="none")
    ax2.set_xlabel("RMS of stitched baseline [ADC counts]")
    ax2.set_ylabel("Library samples")
    ax2.set_title("Baseline library: per-sample RMS distribution")
    ax2.axvline(rms_vals.mean(), color="red", lw=1.2, ls="--",
                label=f"mean={rms_vals.mean():.3f}")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("baseline_library_rms.png", dpi=150)
    print("Saved → baseline_library_rms.png")

    print(f"\nSummary:")
    print(f"  Input events         : {len(waveforms):,}")
    print(f"  Noise-only events    : {n_noise:,}  (amp < {amp_max})")
    print(f"  Stitched samples     : {n_samples:,}  ({n_stitch} × {wf_len} = {stitched_len} pts)")
    print(f"  Baseline RMS (mean)  : {rms_vals.mean():.3f} ADC counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build baseline library from DT5751.root")
    parser.add_argument("--root-file",  default=ROOT_FILE)
    parser.add_argument("--save-file",  default=SAVE_FILE)
    parser.add_argument("--amp-max",    type=float, default=AMP_MAX)
    parser.add_argument("--n-stitch",       type=int,   default=N_STITCH)
    parser.add_argument("--ns-per-sample",  type=int,   default=NS_PER_SAMPLE,
                        help="Nanoseconds per sample (default 2 for 500 MS/s; use 1 for 1 GS/s)")
    parser.add_argument("--max-events", type=int,   default=MAX_EVENTS)
    parser.add_argument("--n-plot",     type=int,   default=N_PLOT)
    parser.add_argument("--seed",       type=int,   default=SEED)
    args = parser.parse_args()
    main(args.root_file, args.save_file, args.amp_max, args.n_stitch,
         args.ns_per_sample, args.max_events, args.n_plot, args.seed)
