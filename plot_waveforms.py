import uproot
import numpy as np
import matplotlib.pyplot as plt
import argparse


def compute_amplitudes(waveforms, baseline_samples=50):
    baselines = np.array([np.mean(np.array(wf, dtype=np.float32)[:baseline_samples]) for wf in waveforms])
    mins = np.array([np.min(np.array(wf, dtype=np.float32)[baseline_samples:]) for wf in waveforms])
    return baselines - mins, baselines


def plot_amplitude_histogram(amplitudes):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(amplitudes, bins=300, color="darkorange", edgecolor="none")
    ax.set_xlabel("Amplitude (baseline − min) [ADC counts]")
    ax.set_ylabel("Events")
    ax.set_title(f"Baseline-subtracted amplitude  ({len(amplitudes)} events)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("waveform_magnitudes.png", dpi=150)
    print("Saved waveform_magnitudes.png")


GROUPS = [
    ("baseline", 0.0,  4.0,  "steelblue"),
    ("pulse",    4.5,  7.0,  "darkorange"),
]


def plot_waveforms_by_group(waveforms, amplitudes, baselines, groups, n_per_group=3):
    """Plot n_per_group sample waveforms for each (label, amp_lo, amp_hi) group."""
    ncols = n_per_group
    nrows = len(groups)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows), squeeze=False)

    for row, (label, amp_lo, amp_hi, color) in enumerate(groups):
        mask = np.where((amplitudes >= amp_lo) & (amplitudes < amp_hi))[0]
        chosen = mask[:n_per_group] if len(mask) >= n_per_group else mask
        print(f"  {label:>10}: amp [{amp_lo}, {amp_hi})  →  {len(mask):,} events")

        for col in range(ncols):
            ax = axes[row][col]
            if col < len(chosen):
                idx = chosen[col]
                wf = np.array(waveforms[idx], dtype=np.float32)
                t_ns = np.arange(len(wf))  # 1 GS/s → 1 ns/sample
                ax.plot(t_ns, wf, lw=0.8, color=color)
                ax.axhline(baselines[idx], color="red", lw=0.8, ls="--",
                           label=f"baseline={baselines[idx]:.1f}")
                ax.set_title(
                    f"{label}  |  amp={amplitudes[idx]:.2f} ADC  |  evt {idx}",
                    fontsize=8,
                )
                ax.set_xlabel("Time (ns)")
                ax.set_ylabel("ADC counts")
                ax.legend(fontsize=7, loc="upper right")
                ax.grid(True, alpha=0.3)
            else:
                ax.set_visible(False)

        if len(chosen) == 0:
            print(f"  Warning: no events found for group '{label}'")

    fig.suptitle("Sample waveforms by amplitude group", fontsize=12)
    fig.tight_layout()
    fig.savefig("waveforms_by_group.png", dpi=150)
    print("Saved waveforms_by_group.png")


def main(filepath, n_per_group=3, max_events=10000):
    with uproot.open(filepath) as f:
        tree = f["WaveDump"]
        waveforms = tree["waveform_ch0"].array(library="np", entry_stop=max_events)

    amplitudes, baselines = compute_amplitudes(waveforms)

    plot_amplitude_histogram(amplitudes)

    print("Event counts per group:")
    plot_waveforms_by_group(waveforms, amplitudes, baselines, GROUPS, n_per_group=n_per_group)

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot DT5751 waveforms by amplitude group")
    parser.add_argument("filepath", help="Path to DT5751.root")
    parser.add_argument("--n-per-group", type=int, default=3, help="Sample waveforms per group (default 3)")
    parser.add_argument("--max-events",  type=int, default=10000, help="Max events to load (default 10000)")
    args = parser.parse_args()
    main(args.filepath, args.n_per_group, args.max_events)
