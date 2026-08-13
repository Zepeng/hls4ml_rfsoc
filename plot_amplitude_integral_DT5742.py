"""
Plot amplitude and integral distributions from DT5742 data.
12-bit ADC at 5 Gsps, downsampled to 1 Gsps.
Uses first 970 raw samples → 194 downsampled samples at 1 ns/sample.
"""

import os
import uproot
import numpy as np
import matplotlib.pyplot as plt
import argparse
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

ROOT_FILE   = "DT5742.root"
BRANCH      = "waveform_ch2"
MAX_EVENTS  = 60_000

# ── Downsampling ───────────────────────────────────────────────────────────────
RAW_SAMPLES = 970        # use first 970 of 1024 raw points
DOWNSAMPLE  = 5          # 5 Gsps → 1 Gsps
N_SAMPLES   = RAW_SAMPLES // DOWNSAMPLE   # 194 samples at 1 Gsps

# ── Analysis windows (downsampled samples = ns) ────────────────────────────────
BASELINE_WINDOW = 30     # first 30 ns for amplitude baseline estimate
LOCAL_BL_START  = 5      # local baseline window start (for integral / display)
LOCAL_BL_STOP   = 22     # local baseline window end
INTEGRAL_START  = 25     # search window for minimum start  ← tune after seeing plots
INTEGRAL_STOP   = 140    # search window for minimum end    ← tune after seeing plots
INT_PRE         = 7      # samples before minimum included in integral
INT_POST        = 13     # samples after  minimum included in integral
AMP_LO          = 10.0   # minimum signal amplitude (ADC)  ← tune
AMP_HI          = 200.0  # maximum signal amplitude (ADC)  ← tune


def downsample_wf(wf_raw):
    return np.asarray(wf_raw[:RAW_SAMPLES], dtype=np.float32)[::DOWNSAMPLE]


def get_baseline(wf_f):
    return wf_f[LOCAL_BL_START:LOCAL_BL_STOP].mean()


def find_pulse_peaks(wf_f, baseline,
                     search_start=INTEGRAL_START, search_stop=INTEGRAL_STOP,
                     prominence=10.0, distance=5):
    signal = baseline - wf_f
    local_peaks, props = find_peaks(
        signal[search_start:search_stop], prominence=prominence, distance=distance
    )
    if len(local_peaks) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    global_peaks = local_peaks + search_start
    order = np.argsort(props["prominences"])[::-1]
    return global_peaks[order], props["prominences"][order]


def compute_amp_integral(wf_ds):
    baseline  = get_baseline(wf_ds)
    signal    = baseline - wf_ds[BASELINE_WINDOW:]
    amplitude = signal.max()
    min_idx   = int(np.argmin(wf_ds[BASELINE_WINDOW:])) + BASELINE_WINDOW
    int_s     = max(0, min_idx - INT_PRE)
    int_e     = min(N_SAMPLES, min_idx + INT_POST + 1)
    integral  = (baseline - wf_ds[int_s:int_e]).sum()
    return amplitude, integral, min_idx


def main(root_file, branch, max_events, seed=42):
    rng = np.random.default_rng(seed)

    print(f"Opening {root_file} …")
    with uproot.open(root_file) as f:
        tree      = f["WaveDump"]
        n_total   = min(int(tree.num_entries), max_events)
        waveforms = np.empty((n_total, N_SAMPLES), dtype=np.float32)
        count     = 0
        for batch in tree.iterate([branch], step_size=2000,
                                   entry_stop=max_events, library="np"):
            for wf_raw in batch[branch]:
                if count >= n_total:
                    break
                waveforms[count] = downsample_wf(wf_raw)
                count += 1
            if count >= n_total:
                break

    waveforms = waveforms[:count]
    print(f"  Streamed & downsampled {count:,} waveforms  ({RAW_SAMPLES} raw → {N_SAMPLES} @ 1 Gsps)")

    amplitudes   = np.empty(len(waveforms), dtype=np.float32)
    integrals    = np.empty(len(waveforms), dtype=np.float32)
    min_indices  = np.empty(len(waveforms), dtype=np.int32)
    baseline_rms = np.empty(len(waveforms), dtype=np.float32)
    for i, wf in enumerate(waveforms):
        amplitudes[i], integrals[i], min_indices[i] = compute_amp_integral(wf)
        baseline_rms[i] = wf[:BASELINE_WINDOW].std()

    bkg_std_thresh = 3.0 * float(np.median(baseline_rms))  # MSE cut for background windows

    window_ok = (integrals > -1000.0) & (min_indices >= INTEGRAL_START) & (min_indices < INTEGRAL_STOP)
    below_mask           = (amplitudes < AMP_LO) & (integrals > -1000.0)
    below_cut_integrals  = integrals[below_mask]
    below_cut_amplitudes = amplitudes[below_mask]
    below_cut_waveforms  = waveforms[below_mask]
    below_cut_min_idx    = min_indices[below_mask]

    mask = (amplitudes >= AMP_LO) & (amplitudes < AMP_HI) & window_ok
    amplitudes   = amplitudes[mask]
    integrals    = integrals[mask]
    min_indices  = min_indices[mask]
    baseline_rms = baseline_rms[mask]
    waveforms    = waveforms[mask]

    print(f"  Signal ({AMP_LO} ≤ amp < {AMP_HI}, min in [{INTEGRAL_START},{INTEGRAL_STOP})): {len(amplitudes):,}")
    print(f"  Below amp cut (amp < {AMP_LO}): {len(below_cut_integrals):,}")
    print(f"  Amplitude : {amplitudes.min():.2f} – {amplitudes.max():.2f} ADC")
    print(f"  Integral  : {integrals.min():.1f} – {integrals.max():.1f} ADC·samples")

    fig, axes = plt.subplots(5, 3, figsize=(21, 35))
    ax1, ax2, ax3 = axes[0]
    ax4, ax5, ax6 = axes[1]
    ax7, ax8, ax9 = axes[2]
    ax10, ax11, ax12 = axes[3]
    ax13, ax14, ax15 = axes[4]

    gauss = lambda x, A, mu, sigma: A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    # ── Amplitude ─────────────────────────────────────────────────────────────
    ax1.hist(amplitudes, bins=200, color="steelblue", edgecolor="none")
    ax1.set_xlabel("Amplitude (ADC counts)")
    ax1.set_ylabel("Waveforms")
    ax1.set_title("Pulse amplitude distribution")
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale("log")

    # ── Integral ──────────────────────────────────────────────────────────────
    lo2, hi2 = np.percentile(np.concatenate([integrals, below_cut_integrals]), [1, 99])
    bins = np.linspace(lo2, hi2, 201)
    counts_lo, _ = np.histogram(below_cut_integrals, bins=bins)
    ax2.hist(integrals, bins=bins, histtype="step", color="darkorange",
             lw=1.2, label=f"amp ≥ {AMP_LO} (N={len(integrals):,})")
    ax2.hist(below_cut_integrals, bins=bins, histtype="step", color="steelblue",
             lw=1.2, ls="--", label=f"amp < {AMP_LO} (N={len(below_cut_integrals):,})")
    try:
        bc = 0.5 * (bins[:-1] + bins[1:])
        p0 = [counts_lo.max(), below_cut_integrals.mean(), below_cut_integrals.std()]
        popt, _ = curve_fit(gauss, bc, counts_lo, p0=p0, maxfev=5000)
        ax2.plot(np.linspace(bins[0], bins[-1], 500),
                 gauss(np.linspace(bins[0], bins[-1], 500), *popt),
                 color="steelblue", lw=1.5,
                 label=f"Gauss fit  μ={popt[1]:.1f}  σ={abs(popt[2]):.1f}")
    except RuntimeError:
        pass
    ax2.set_xlabel("Integral (ADC · samples)")
    ax2.set_ylabel("Waveforms")
    ax2.set_title(f"Pulse integral  (min −{INT_PRE} … +{INT_POST} samples)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=0.5)

    # ── 2D: amplitude vs integral ──────────────────────────────────────────────
    _, _, _, img = ax3.hist2d(amplitudes, integrals, bins=200, cmap="Blues")
    fig.colorbar(img, ax=ax3, label="Waveforms")
    ax3.set_xlabel("Amplitude (ADC counts)")
    ax3.set_ylabel("Integral (ADC · samples)")
    ax3.set_title("Amplitude vs Integral")
    ax3.grid(True, alpha=0.3)

    # ── Sample waveform helper ─────────────────────────────────────────────────
    t_full = np.arange(N_SAMPLES)

    def plot_sample_waveforms(ax, indices, title):
        y_offset = 0.0
        for idx in indices:
            wf_f = waveforms[idx]
            baseline = get_baseline(wf_f)
            line, = ax.plot(t_full, wf_f - baseline + y_offset, lw=0.8,
                            label=f"#{idx}  amp={amplitudes[idx]:.1f}  ∫={integrals[idx]:.0f}")
            color = line.get_color()
            peaks, prominences = find_pulse_peaks(wf_f, baseline)
            for rank, (pk, prom) in enumerate(zip(peaks, prominences)):
                y_pk = (wf_f[pk] - baseline) + y_offset
                ax.plot(pk, y_pk, "*" if rank == 0 else "o", color=color,
                        ms=10 if rank == 0 else 6,
                        markeredgecolor="black", markeredgewidth=0.5, zorder=5)
                ax.annotate(f"p={prom:.0f}", xy=(pk, y_pk),
                            xytext=(4, 4), textcoords="offset points", fontsize=6, color=color)
            y_offset += amplitudes[idx] * 2 + 10
        ax.axvline(BASELINE_WINDOW, color="gray", lw=0.8, ls="--", alpha=0.6, label="baseline end")
        ax.axhline(0, color="gray", lw=0.5, ls=":")
        ax.set_xlabel("Sample (ns)")
        ax.set_ylabel("ADC − baseline")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    sample_idx = rng.choice(len(waveforms), size=min(20, len(waveforms)), replace=False)
    plot_sample_waveforms(ax4, sample_idx, "20 sample waveforms")

    low_int_idx = np.where(integrals < np.percentile(integrals, 25))[0]
    if len(low_int_idx) >= 5:
        plot_sample_waveforms(ax5, rng.choice(low_int_idx, size=min(20, len(low_int_idx)), replace=False),
                              "20 sample waveforms (low integral quartile)")
    else:
        ax5.set_visible(False)

    # ── Baseline RMS ──────────────────────────────────────────────────────────
    ax6.hist(baseline_rms, bins=100, color="mediumpurple", edgecolor="none")
    ax6.axvline(baseline_rms.mean(), color="red", lw=1.2, ls="--",
                label=f"mean={baseline_rms.mean():.2f} ADC")
    ax6.set_xlabel("Baseline RMS (ADC counts)")
    ax6.set_ylabel("Waveforms")
    ax6.set_title(f"Baseline fluctuation  (first {BASELINE_WINDOW} samples)")
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    # ── Single-peak aligned waveforms ─────────────────────────────────────────
    single_peak_idx = [
        i for i in range(len(amplitudes))
        if len(find_pulse_peaks(waveforms[i], get_baseline(waveforms[i]))[0]) == 1
    ]
    n_sp = len(single_peak_idx)
    pre, post = 20, 60
    t_rel = np.arange(-pre, post + 1)
    sp_sample = rng.choice(single_peak_idx, size=min(20, n_sp), replace=False) if n_sp > 0 else []
    for idx in sp_sample:
        wf_f = waveforms[idx]
        baseline = get_baseline(wf_f)
        mi = int(min_indices[idx])
        s, e = mi - pre, mi + post + 1
        if s < 0 or e > N_SAMPLES:
            continue
        ax7.plot(t_rel, wf_f[s:e] - baseline, lw=0.7, alpha=0.75,
                 label=f"#{idx}  amp={amplitudes[idx]:.1f}  ∫={integrals[idx]:.0f}")
    ax7.axvline(0, color="gray", lw=0.8, ls="--", label="minimum")
    ax7.axhline(0, color="gray", lw=0.5, ls=":")
    ax7.set_xlabel("Sample relative to minimum (ns)")
    ax7.set_ylabel("ADC − baseline")
    ax7.set_title(f"Single-peak waveforms aligned to minimum  (N={n_sp})")
    ax7.legend(fontsize=6, ncol=2)
    ax7.grid(True, alpha=0.3)

    # ── Panel 8: integral distribution ────────────────────────────────────────
    sp_integrals = integrals[single_peak_idx]
    lo8, hi8 = np.percentile(np.concatenate([sp_integrals, below_cut_integrals]), [1, 99])
    bins8 = np.linspace(lo8, hi8, 201)
    counts_lo8, _ = np.histogram(below_cut_integrals, bins=bins8)
    ax8.hist(sp_integrals, bins=bins8, histtype="step", color="darkorange",
             lw=1.2, label=f"single-peak (N={len(sp_integrals):,})")
    ax8.hist(below_cut_integrals, bins=bins8, histtype="step", color="steelblue",
             lw=1.2, ls="--", label=f"amp < {AMP_LO} (N={len(below_cut_integrals):,})")
    try:
        bc8 = 0.5 * (bins8[:-1] + bins8[1:])
        p0 = [counts_lo8.max(), below_cut_integrals.mean(), below_cut_integrals.std()]
        popt8, _ = curve_fit(gauss, bc8, counts_lo8, p0=p0, maxfev=5000)
        ax8.plot(np.linspace(bins8[0], bins8[-1], 500),
                 gauss(np.linspace(bins8[0], bins8[-1], 500), *popt8),
                 color="steelblue", lw=1.5,
                 label=f"Gauss fit  μ={popt8[1]:.1f}  σ={abs(popt8[2]):.1f}")
    except RuntimeError:
        pass
    ax8.set_xlabel("Integral (ADC · samples)")
    ax8.set_ylabel("Waveforms")
    ax8.set_title(f"Integral: single-peak selection vs amp < {AMP_LO}")
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)
    ax8.set_yscale("log")
    ax8.set_ylim(bottom=0.5)

    # ── Panel 9: signal & background templates + optimal filter ───────────────
    sig_windows, bkg_windows = [], []
    for idx in single_peak_idx:
        wf_f = waveforms[idx]
        bl   = get_baseline(wf_f)
        mi   = int(min_indices[idx])
        s, e = mi - pre, mi + post + 1
        if s < 0 or e > N_SAMPLES:
            continue
        sig_windows.append(wf_f[s:e] - bl)
        bkg_candidate = wf_f[:BASELINE_WINDOW] - bl   # guaranteed pre-pulse region
        if bkg_candidate.std() < bkg_std_thresh:
            bkg_windows.append(bkg_candidate)

    if not sig_windows:
        for ax in [ax9, ax10, ax11, ax12, ax13, ax14, ax15]:
            ax.set_visible(False)
        fig.suptitle(f"DT5742  —  {len(waveforms):,} waveforms  (no single-peak events)", fontsize=11)
        fig.tight_layout()
        fig.savefig("amplitude_integral_DT5742.png", dpi=150)
        return

    sig_arr  = np.array(sig_windows)
    bkg_arr  = np.array(bkg_windows)
    sig_mean = sig_arr.mean(axis=0)
    sig_std  = sig_arr.std(axis=0)
    bkg_mean = bkg_arr.mean(axis=0)
    bkg_std  = bkg_arr.std(axis=0)
    t_sig = np.arange(-pre, post + 1)
    t_bkg = np.arange(len(bkg_mean))

    ax9.fill_between(t_sig, sig_mean - sig_std, sig_mean + sig_std, alpha=0.3, color="darkorange")
    ax9.plot(t_sig, sig_mean, color="darkorange", lw=1.5, label=f"signal template (N={len(sig_arr):,})")
    ax9.axvline(0, color="darkorange", lw=0.8, ls="--", alpha=0.5)
    ax9.fill_between(t_bkg, bkg_mean - bkg_std, bkg_mean + bkg_std, alpha=0.3, color="steelblue")
    ax9.plot(t_bkg, bkg_mean, color="steelblue", lw=1.5, label=f"background template (N={len(bkg_arr):,})")
    ax9.axhline(0, color="gray", lw=0.5, ls=":")
    ax9.set_xlabel("Sample  (signal: rel. to minimum;  background: from sample BASELINE_WINDOW)")
    ax9.set_ylabel("ADC − baseline")
    ax9.set_title("Signal & background templates  (mean ± 1σ)")
    ax9.legend(fontsize=8)
    ax9.grid(True, alpha=0.3)

    # ── Optimal filter ─────────────────────────────────────────────────────────
    N_fft     = len(sig_mean)
    sig_fft   = np.fft.rfft(sig_mean, n=N_fft)
    bkg_pad   = np.pad(bkg_arr, ((0, 0), (0, max(0, N_fft - bkg_arr.shape[1]))))[:, :N_fft]
    noise_psd = np.mean(np.abs(np.fft.rfft(bkg_pad, n=N_fft, axis=1))**2, axis=0)
    noise_psd = np.maximum(noise_psd, 1e-10)
    H         = np.conj(sig_fft) / noise_psd
    norm      = np.real(np.dot(sig_fft * H, np.ones(len(H))))
    scale     = -np.sum(sig_mean)

    def apply_of(wf_f, mi):
        bl = get_baseline(wf_f)
        s, e = mi - pre, mi + post + 1
        if s < 0 or e > N_SAMPLES:
            return None
        seg = wf_f[s:e] - bl
        return np.real(np.sum(np.fft.rfft(seg, n=N_fft) * H)) / norm * scale

    of_indices, of_integrals, raw_integrals_sp = [], [], []
    for idx in single_peak_idx:
        v = apply_of(waveforms[idx], int(min_indices[idx]))
        if v is None:
            continue
        of_indices.append(idx)
        of_integrals.append(v)
        raw_integrals_sp.append(integrals[idx])

    of_indices       = np.array(of_indices,       dtype=int)
    of_integrals     = np.array(of_integrals)
    raw_integrals_sp = np.array(raw_integrals_sp)

    of_bkg_indices, of_bkg_integrals = [], []
    for i, (wf_i, mi) in enumerate(zip(below_cut_waveforms, below_cut_min_idx)):
        v = apply_of(wf_i, int(mi))
        if v is None:
            continue
        of_bkg_indices.append(i)
        of_bkg_integrals.append(v)

    of_bkg_indices   = np.array(of_bkg_indices,   dtype=int)
    of_bkg_integrals = np.array(of_bkg_integrals)
    of_bkg_amps      = below_cut_amplitudes[of_bkg_indices]

    # ── Panel 10: OF vs raw integral ──────────────────────────────────────────
    all10 = np.concatenate([of_integrals, raw_integrals_sp, of_bkg_integrals, below_cut_integrals])
    lo10, hi10 = np.percentile(all10, [1, 99])
    bins10 = np.linspace(lo10, hi10, 151)
    bc10   = 0.5 * (bins10[:-1] + bins10[1:])
    x10    = np.linspace(bins10[0], bins10[-1], 500)

    ax10.hist(of_integrals,     bins=bins10, histtype="step", color="darkorange",
              lw=1.2, label=f"OF integral (N={len(of_integrals):,})")
    ax10.hist(raw_integrals_sp, bins=bins10, histtype="step", color="tomato",
              lw=1.2, ls="--", label=f"raw integral (N={len(raw_integrals_sp):,})")
    counts_lo10, _ = np.histogram(below_cut_integrals, bins=bins10)
    ax10.hist(below_cut_integrals, bins=bins10, histtype="step", color="steelblue",
              lw=1.2, ls="--", label=f"raw amp < {AMP_LO} (N={len(below_cut_integrals):,})")
    ax10.hist(of_bkg_integrals, bins=bins10, histtype="step", color="mediumseagreen",
              lw=1.2, ls=":", label=f"OF amp < {AMP_LO} (N={len(of_bkg_integrals):,})")
    mid_mask = (of_bkg_amps >= AMP_LO * 0.5) & (of_bkg_amps < AMP_LO)
    ax10.hist(of_bkg_integrals[mid_mask], bins=bins10, histtype="step", color="darkgreen",
              lw=1.5, label=f"OF {AMP_LO*0.5:.0f} ≤ amp < {AMP_LO} (N={mid_mask.sum():,})")
    try:
        p0 = [counts_lo10.max(), below_cut_integrals.mean(), below_cut_integrals.std()]
        popt10, _ = curve_fit(gauss, bc10, counts_lo10, p0=p0, maxfev=5000)
        ax10.plot(x10, gauss(x10, *popt10), color="steelblue", lw=1.5,
                  label=f"Gauss fit (raw)  μ={popt10[1]:.1f}  σ={abs(popt10[2]):.1f}")
    except RuntimeError:
        pass
    counts_of10, _ = np.histogram(of_bkg_integrals, bins=bins10)
    try:
        p0_of = [counts_of10.max(), of_bkg_integrals.mean(), of_bkg_integrals.std()]
        popt_of, _ = curve_fit(gauss, bc10, counts_of10, p0=p0_of, maxfev=5000)
        ax10.plot(x10, gauss(x10, *popt_of), color="mediumseagreen", lw=1.5, ls=":",
                  label=f"Gauss fit (OF)  μ={popt_of[1]:.1f}  σ={abs(popt_of[2]):.1f}")
    except RuntimeError:
        pass
    ax10.set_xlabel("Integral (ADC · samples)")
    ax10.set_ylabel("Waveforms")
    ax10.set_title("Optimal-filter vs raw integral")
    ax10.legend(fontsize=8)
    ax10.grid(True, alpha=0.3)
    ax10.set_yscale("log")
    top10 = max(np.histogram(of_integrals, bins=bins10)[0].max(),
                np.histogram(raw_integrals_sp, bins=bins10)[0].max()) * 50
    ax10.set_ylim(0.5, top10)

    # ── Aligned waveform helper ────────────────────────────────────────────────
    def plot_of_aligned(ax, wf_src, mi_src, of_vals, raw_vals, title, n=5):
        pool   = list(range(len(of_vals)))
        chosen = rng.choice(pool, size=min(n, len(pool)), replace=False)
        y_off  = 0.0
        for k in chosen:
            wf_a = np.asarray(wf_src[k], dtype=np.float32)
            bl   = get_baseline(wf_a)
            mi   = int(mi_src[k])
            s, e = mi - pre, mi + post + 1
            if s < 0 or e > N_SAMPLES:
                continue
            raw_lbl = f"  raw∫={raw_vals[k]:.0f}" if raw_vals is not None else ""
            ax.plot(t_rel, wf_a[s:e] - bl + y_off, lw=0.7, alpha=0.8,
                    label=f"OF∫={of_vals[k]:.0f}{raw_lbl}")
            y_off += 12.0
        ax.axvline(0, color="gray", lw=0.8, ls="--", label="minimum")
        ax.axhline(0, color="gray", lw=0.5, ls=":")
        ax.set_xlabel("Sample relative to minimum (ns)")
        ax.set_ylabel("ADC − baseline")
        ax.set_title(title)
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3)

    bkg_wf_src = [below_cut_waveforms[i] for i in of_bkg_indices]
    bkg_mi_src = [below_cut_min_idx[i]   for i in of_bkg_indices]
    plot_of_aligned(ax11, bkg_wf_src, bkg_mi_src, of_bkg_integrals,
                    raw_vals=None, title=f"OF waveforms: amp < {AMP_LO}")

    m12 = of_integrals < 40.0
    plot_of_aligned(ax12, [waveforms[i] for i in of_indices[m12]],
                    [min_indices[i] for i in of_indices[m12]],
                    of_integrals[m12], raw_integrals_sp[m12],
                    title=f"OF waveforms: OF∫ < 40  (N={m12.sum():,})")

    m13 = of_integrals >= np.percentile(of_integrals, 67)
    plot_of_aligned(ax13, [waveforms[i] for i in of_indices[m13]],
                    [min_indices[i] for i in of_indices[m13]],
                    of_integrals[m13], raw_integrals_sp[m13],
                    title="OF waveforms: high-integral third")

    # ── Panel 14: aligned single-peak average ─────────────────────────────────
    ax14.fill_between(t_sig, sig_mean - sig_std, sig_mean + sig_std,
                      alpha=0.3, color="darkorange")
    ax14.plot(t_sig, sig_mean, color="darkorange", lw=1.5,
              label=f"mean pulse  (N={len(sig_arr):,})")
    ax14.axvline(0, color="gray", lw=0.8, ls="--")
    ax14.axhline(0, color="gray", lw=0.5, ls=":")
    ax14.set_xlabel("Sample relative to minimum (ns)")
    ax14.set_ylabel("ADC − baseline")
    ax14.set_title("Average pulse shape (mean ± 1σ)")
    ax14.legend(fontsize=8)
    ax14.grid(True, alpha=0.3)

    # ── Panel 15 (bottom right): below-cut events with OF integral > 40 ────────
    # Require mi - pre >= BASELINE_WINDOW so the full display window [mi-pre:mi+post+1]
    # falls within the amplitude-checked region wf[BASELINE_WINDOW:], preventing large
    # pulses in the unchecked early samples from appearing in the window.
    of40_ks = [k for k in np.where(of_bkg_integrals > 30.0)[0]
               if int(below_cut_min_idx[of_bkg_indices[k]]) - pre >= BASELINE_WINDOW]
    if len(of40_ks) > 0:
        plot_of_aligned(ax15,
                        [below_cut_waveforms[of_bkg_indices[k]] for k in of40_ks],
                        [below_cut_min_idx[of_bkg_indices[k]]   for k in of40_ks],
                        of_bkg_integrals[of40_ks], raw_vals=None,
                        title=f"OF waveforms: amp < {AMP_LO},  OF∫ > 30  (N={len(of40_ks):,})")
    else:
        ax15.set_visible(False)

    fig.suptitle(f"DT5742 ({BRANCH})  —  {len(waveforms):,} waveforms  "
                 f"[{RAW_SAMPLES} raw → {N_SAMPLES} ds @ 1 Gsps]", fontsize=11)
    fig.tight_layout()

    outdir = "amplitude_integral_DT5742"
    os.makedirs(outdir, exist_ok=True)

    # ── Composite figure ───────────────────────────────────────────────────────
    composite = os.path.join(outdir, "amplitude_integral_DT5742.png")
    fig.savefig(composite, dpi=150)
    print(f"\nSaved composite → {composite}")

    # ── Individual panels ──────────────────────────────────────────────────────
    panel_info = [
        (ax1,  "01_amplitude"),
        (ax2,  "02_integral"),
        (ax3,  "03_2d_amp_vs_int"),
        (ax4,  "04_sample_waveforms"),
        (ax5,  "05_low_integral_waveforms"),
        (ax6,  "06_baseline_rms"),
        (ax7,  "07_single_peak_aligned"),
        (ax8,  "08_integral_distribution"),
        (ax9,  "09_templates"),
        (ax10, "10_of_vs_raw"),
        (ax11, "11_of_bkg_waveforms"),
        (ax12, "12_of_low_integral"),
        (ax13, "13_of_high_integral"),
        (ax14, "14_mean_pulse"),
        (ax15, "15_of_above40"),
    ]
    import gc
    all_ax  = fig.get_axes()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, name in panel_info:
        if not ax.get_visible():
            continue
        bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        # Hide all other axes so their labels/titles don't bleed into this panel
        vis = {a: a.get_visible() for a in all_ax}
        for a in all_ax:
            a.set_visible(a is ax)
        fname = os.path.join(outdir, f"{name}.png")
        fig.savefig(fname, dpi=150, bbox_inches=bbox)
        for a, v in vis.items():   # restore visibility
            a.set_visible(v)
        gc.collect()
        print(f"  panel → {fname}")

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse DT5742 waveforms (12-bit, 5 Gsps → 1 Gsps)")
    parser.add_argument("--root-file",   default=ROOT_FILE)
    parser.add_argument("--branch",      default=BRANCH)
    parser.add_argument("--max-events",  type=int, default=MAX_EVENTS)
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()
    main(args.root_file, args.branch, args.max_events, args.seed)
