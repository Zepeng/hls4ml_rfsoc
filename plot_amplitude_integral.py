"""
Plot amplitude and integral distributions from DT5751 data.
Amplitude = baseline - min(waveform after baseline window)  [ADC counts]
Integral  = sum(baseline - waveform after baseline window)  [ADC·samples]
"""

import uproot
import numpy as np
import matplotlib.pyplot as plt
import argparse
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

ROOT_FILE       = "DT5751.root"
BASELINE_WINDOW = 50
MAX_EVENTS      = 60_000


INTEGRAL_START = 650
INTEGRAL_STOP  = 820
LOCAL_BL_START = 500   # baseline window: just before signal region
LOCAL_BL_STOP  = 640

def find_pulse_peaks(wf_f, baseline,
                     search_start=INTEGRAL_START, search_stop=INTEGRAL_STOP,
                     prominence=4.0, distance=5):
    """
    Find peaks in the positive-flipped signal within [search_start, search_stop).
    Any peak with prominence >= threshold is kept; returns indices and prominences
    sorted by prominence descending.
    """
    signal = baseline - wf_f
    local_peaks, props = find_peaks(
        signal[search_start:search_stop], prominence=prominence, distance=distance
    )
    if len(local_peaks) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    global_peaks = local_peaks + search_start
    order = np.argsort(props["prominences"])[::-1]
    return global_peaks[order], props["prominences"][order]


def get_baseline(wf_f):
    return wf_f[LOCAL_BL_START:LOCAL_BL_STOP].mean()


def compute_amp_integral(wf, baseline_window=BASELINE_WINDOW):
    wf_f      = np.asarray(wf, dtype=np.float32)
    baseline  = get_baseline(wf_f)
    signal    = baseline - wf_f[baseline_window:]   # positive for negative-going pulses
    amplitude = signal.max()
    min_idx   = int(np.argmin(wf_f[baseline_window:])) + baseline_window
    integral  = (baseline - wf_f[INTEGRAL_START:INTEGRAL_STOP]).sum()
    return amplitude, integral, min_idx


def main(root_file, max_events, seed=42):
    rng = np.random.default_rng(seed)

    print(f"Opening {root_file} …")
    with uproot.open(root_file) as f:
        tree = f["WaveDump"]
        waveforms = tree["waveform_ch0"].array(library="np", entry_stop=max_events)

    print(f"  Loaded {len(waveforms):,} waveforms — computing amplitudes and integrals …")

    amplitudes   = np.empty(len(waveforms), dtype=np.float32)
    integrals    = np.empty(len(waveforms), dtype=np.float32)
    min_indices  = np.empty(len(waveforms), dtype=np.int32)
    baseline_rms = np.empty(len(waveforms), dtype=np.float32)
    for i, wf in enumerate(waveforms):
        amplitudes[i], integrals[i], min_indices[i] = compute_amp_integral(wf)
        baseline_rms[i] = np.asarray(wf[:BASELINE_WINDOW], dtype=np.float32).std()

    AMP_LO = 2.0
    window_ok = (integrals > -100.0) & (min_indices >= INTEGRAL_START) & (min_indices < INTEGRAL_STOP)
    below_mask            = (amplitudes < AMP_LO) & (integrals > -100.0)
    below_cut_integrals   = integrals[below_mask]
    below_cut_amplitudes  = amplitudes[below_mask]
    below_cut_waveforms   = waveforms[below_mask]
    below_cut_min_idx     = min_indices[below_mask]

    mask = (amplitudes >= AMP_LO) & (amplitudes < 10.0) & window_ok
    amplitudes   = amplitudes[mask]
    integrals    = integrals[mask]
    min_indices  = min_indices[mask]
    baseline_rms = baseline_rms[mask]
    waveforms    = waveforms[mask]

    print(f"  After cuts ({AMP_LO} < amp < 10, integral > -100, min in [{INTEGRAL_START},{INTEGRAL_STOP})): {len(amplitudes):,} waveforms")
    print(f"  Below amp cut (amp < {AMP_LO}): {len(below_cut_integrals):,} waveforms")
    print(f"  Amplitude : {amplitudes.min():.2f} – {amplitudes.max():.2f} ADC")
    print(f"  Integral  : {integrals.min():.1f} – {integrals.max():.1f} ADC·samples")

    fig, axes = plt.subplots(5, 3, figsize=(21, 35))
    ax1, ax2, ax3 = axes[0]
    ax4, ax5, ax6 = axes[1]
    ax7, ax8, ax9 = axes[2]
    ax10, ax11, ax12 = axes[3]
    ax13, ax14, ax15 = axes[4]

    # ── Amplitude ─────────────────────────────────────────────────────────────
    ax1.hist(amplitudes, bins=200, color="steelblue", edgecolor="none")
    ax1.axvline(4.5, color="red",    lw=1.2, ls="--", label="single-PE lo (4.5)")
    ax1.axvline(7.0, color="tomato", lw=1.2, ls="--", label="single-PE hi (7.0)")
    ax1.set_xlabel("Amplitude (ADC counts)")
    ax1.set_ylabel("Waveforms")
    ax1.set_title("Pulse amplitude distribution")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale("log")

    # ── Integral ──────────────────────────────────────────────────────────────
    lo2, hi2 = np.percentile(np.concatenate([integrals, below_cut_integrals]), [1, 99])
    bins = np.linspace(lo2, hi2, 201)
    ax2.hist(integrals, bins=bins, histtype="step", color="darkorange",
             lw=1.2, label=f"amp ≥ {AMP_LO} (N={len(integrals):,})")
    counts_lo, _ = np.histogram(below_cut_integrals, bins=bins)
    ax2.hist(below_cut_integrals, bins=bins, histtype="step", color="steelblue",
             lw=1.2, ls="--", label=f"amp < {AMP_LO} (N={len(below_cut_integrals):,})")
    try:
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        gauss = lambda x, A, mu, sigma: A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        p0 = [counts_lo.max(), below_cut_integrals.mean(), below_cut_integrals.std()]
        popt, _ = curve_fit(gauss, bin_centers, counts_lo, p0=p0, maxfev=5000)
        x_fit = np.linspace(bins[0], bins[-1], 500)
        ax2.plot(x_fit, gauss(x_fit, *popt), color="steelblue", lw=1.5,
                 label=f"Gauss fit  μ={popt[1]:.1f}  σ={abs(popt[2]):.1f}")
    except RuntimeError:
        pass
    ax2.set_xlabel("Integral (ADC · samples)")
    ax2.set_ylabel("Waveforms")
    ax2.set_title(f"Pulse integral distribution (samples {INTEGRAL_START}–{INTEGRAL_STOP})")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=0.5)

    # ── 2D: amplitude vs integral ─────────────────────────────────────────────
    _, _, _, img = ax3.hist2d(amplitudes, integrals, bins=200, cmap="Blues")
    fig.colorbar(img, ax=ax3, label="Waveforms")
    ax3.axvline(4.5, color="red",    lw=1.0, ls="--")
    ax3.axvline(7.0, color="tomato", lw=1.0, ls="--")
    ax3.set_xlabel("Amplitude (ADC counts)")
    ax3.set_ylabel("Integral (ADC · samples)")
    ax3.set_title("Amplitude vs Integral")
    ax3.grid(True, alpha=0.3)

    def plot_sample_waveforms(ax, indices, title):
        y_offset = 0.0
        y_step   = 12.0
        for idx in indices:
            wf_f = np.asarray(waveforms[idx], dtype=np.float32)
            baseline = get_baseline(wf_f)
            t = np.arange(len(wf_f))
            line, = ax.plot(t, wf_f - baseline + y_offset, lw=0.8,
                            label=f"#{idx}  amp={amplitudes[idx]:.1f}  ∫={integrals[idx]:.0f}")
            color = line.get_color()

            peaks, prominences = find_pulse_peaks(wf_f, baseline)
            for rank, (pk, prom) in enumerate(zip(peaks, prominences)):
                y_pk = (wf_f[pk] - baseline) + y_offset   # plotted y at peak sample
                marker = "*" if rank == 0 else "o"
                ms     = 10  if rank == 0 else 6
                ax.plot(pk, y_pk, marker, color=color, ms=ms,
                        markeredgecolor="black", markeredgewidth=0.5, zorder=5)
                ax.annotate(f"p={prom:.1f}", xy=(pk, y_pk),
                            xytext=(4, 4), textcoords="offset points",
                            fontsize=6, color=color)

            y_offset += y_step
        ax.axvline(BASELINE_WINDOW, color="gray", lw=0.8, ls="--", alpha=0.6, label="baseline end")
        ax.axhline(0, color="gray", lw=0.5, ls=":")
        ax.set_xlabel("Sample")
        ax.set_ylabel("ADC − baseline")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # ── Sample waveforms (all passing cuts) ───────────────────────────────────
    sample_idx = rng.choice(len(waveforms), size=20, replace=False)
    plot_sample_waveforms(ax4, sample_idx, "20 sample waveforms")

    # ── Sample waveforms with integral < 10 ───────────────────────────────────
    low_int_idx = np.where(integrals < 10.0)[0]
    if len(low_int_idx) >= 5:
        lo_sample_idx = rng.choice(low_int_idx, size=20, replace=False)
        plot_sample_waveforms(ax5, lo_sample_idx, "20 sample waveforms (integral < 10)")
    else:
        plot_sample_waveforms(ax5, low_int_idx, f"Sample waveforms (integral < 10, N={len(low_int_idx)})")

    # ── Baseline fluctuation magnitude ────────────────────────────────────────
    ax6.hist(baseline_rms, bins=100, color="mediumpurple", edgecolor="none")
    ax6.axvline(baseline_rms.mean(), color="red", lw=1.2, ls="--",
                label=f"mean={baseline_rms.mean():.3f} ADC")
    ax6.set_xlabel("Baseline RMS (ADC counts)")
    ax6.set_ylabel("Waveforms")
    ax6.set_title(f"Baseline fluctuation  (first {BASELINE_WINDOW} samples)")
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    # ── Single-peak waveforms: 2.1 < amp < 6, no secondary peaks ─────────────
    single_peak_idx = [
        i for i in np.where((amplitudes > 2.1) & (amplitudes < 6.0) & (integrals >= 0.0))[0]
        if len(find_pulse_peaks(
            np.asarray(waveforms[i], dtype=np.float32),
            get_baseline(np.asarray(waveforms[i], dtype=np.float32))
        )[0]) == 1
    ]
    n_sp = len(single_peak_idx)
    sp_sample = (rng.choice(single_peak_idx, size=min(20, n_sp), replace=False)
                 if n_sp > 0 else [])

    pre, post = 50, 100
    t_rel = np.arange(-pre, post + 1)
    for idx in sp_sample:
        wf_f = np.asarray(waveforms[idx], dtype=np.float32)
        baseline = get_baseline(wf_f)
        min_idx  = int(min_indices[idx])
        start, stop = min_idx - pre, min_idx + post + 1
        if start < 0 or stop > len(wf_f):
            continue
        ax7.plot(t_rel, wf_f[start:stop] - baseline, lw=0.7, alpha=0.75,
                 label=f"#{idx}  amp={amplitudes[idx]:.1f}  ∫={integrals[idx]:.0f}")
    ax7.axvline(0,  color="gray", lw=0.8, ls="--", label="minimum")
    ax7.axhline(0,  color="gray", lw=0.5, ls=":")
    ax7.set_xlabel("Sample relative to minimum")
    ax7.set_ylabel("ADC − baseline")
    ax7.set_title(f"Single-peak waveforms aligned to minimum  (2.1 < amp < 6, integral ≥ 0, N={n_sp})")
    ax7.legend(fontsize=6, ncol=2)
    ax7.grid(True, alpha=0.3)

    # ── Panel 8: integral distribution after panel-7 selection ───────────────
    sp_integrals = integrals[single_peak_idx]
    lo8, hi8 = np.percentile(np.concatenate([sp_integrals, below_cut_integrals]), [1, 99])
    bins8 = np.linspace(lo8, hi8, 201)
    ax8.hist(sp_integrals, bins=bins8, histtype="step", color="darkorange",
             lw=1.2, label=f"panel-7 selection (N={len(sp_integrals):,})")
    counts_lo8, _ = np.histogram(below_cut_integrals, bins=bins8)
    ax8.hist(below_cut_integrals, bins=bins8, histtype="step", color="steelblue",
             lw=1.2, ls="--", label=f"amp < {AMP_LO} (N={len(below_cut_integrals):,})")
    try:
        bin_centers8 = 0.5 * (bins8[:-1] + bins8[1:])
        p0 = [counts_lo8.max(), below_cut_integrals.mean(), below_cut_integrals.std()]
        popt8, _ = curve_fit(gauss, bin_centers8, counts_lo8, p0=p0, maxfev=5000)
        x_fit8 = np.linspace(bins8[0], bins8[-1], 500)
        ax8.plot(x_fit8, gauss(x_fit8, *popt8), color="steelblue", lw=1.5,
                 label=f"Gauss fit  μ={popt8[1]:.1f}  σ={abs(popt8[2]):.1f}")
    except RuntimeError:
        pass
    ax8.set_xlabel("Integral (ADC · samples)")
    ax8.set_ylabel("Waveforms")
    ax8.set_title(f"Integral: panel-7 selection vs amp < {AMP_LO}  (samples {INTEGRAL_START}–{INTEGRAL_STOP})")
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)
    ax8.set_yscale("log")
    ax8.set_ylim(bottom=0.5)
    # ── Panel 9: signal and background templates ──────────────────────────────
    sig_windows = []
    bkg_windows = []
    for idx in single_peak_idx:
        wf_f    = np.asarray(waveforms[idx], dtype=np.float32)
        baseline = get_baseline(wf_f)
        min_idx  = int(min_indices[idx])
        start, stop = min_idx - pre, min_idx + post + 1
        if start < 0 or stop > len(wf_f):
            continue
        sig_windows.append(wf_f[start:stop] - baseline)
        bkg_windows.append(wf_f[50:200]     - baseline)

    if sig_windows:
        sig_arr  = np.array(sig_windows)   # (N, pre+1+post)
        bkg_arr  = np.array(bkg_windows)   # (N, 150)
        sig_mean = sig_arr.mean(axis=0)
        sig_std  = sig_arr.std(axis=0)
        bkg_mean = bkg_arr.mean(axis=0)
        bkg_std  = bkg_arr.std(axis=0)
        t_sig = np.arange(-pre, post + 1)        # -50 … +100
        t_bkg = np.arange(len(bkg_mean))          # 0 … 149

        ax9.fill_between(t_sig, sig_mean - sig_std, sig_mean + sig_std,
                         alpha=0.3, color="darkorange")
        ax9.plot(t_sig, sig_mean, color="darkorange", lw=1.5,
                 label=f"signal template (N={len(sig_arr):,})")
        ax9.axvline(0, color="darkorange", lw=0.8, ls="--", alpha=0.5)

        ax9.fill_between(t_bkg, bkg_mean - bkg_std, bkg_mean + bkg_std,
                         alpha=0.3, color="steelblue")
        ax9.plot(t_bkg, bkg_mean, color="steelblue", lw=1.5,
                 label=f"background template (N={len(bkg_arr):,})")

        ax9.axhline(0, color="gray", lw=0.5, ls=":")
        ax9.set_xlabel("Sample  (signal: rel. to minimum;  background: rel. to sample 50)")
        ax9.set_ylabel("ADC − baseline")
        ax9.set_title("Signal & background templates  (mean ± 1σ)")
        ax9.legend(fontsize=8)
        ax9.grid(True, alpha=0.3)

        # ── Optimal filter ────────────────────────────────────────────────────
        N_fft    = len(sig_mean)
        sig_fft  = np.fft.rfft(sig_mean, n=N_fft)
        bkg_pad  = np.pad(bkg_arr, ((0, 0), (0, N_fft - bkg_arr.shape[1])))
        noise_psd = np.mean(np.abs(np.fft.rfft(bkg_pad, n=N_fft, axis=1))**2, axis=0)
        noise_psd = np.maximum(noise_psd, 1e-10)
        H        = np.conj(sig_fft) / noise_psd
        norm     = np.real(np.dot(sig_fft * H, np.ones(len(H))))

        of_indices, of_integrals, raw_integrals_sp = [], [], []
        for idx in single_peak_idx:
            wf_f_i    = np.asarray(waveforms[idx], dtype=np.float32)
            baseline_i = get_baseline(wf_f_i)
            min_idx_i  = int(min_indices[idx])
            s, e = min_idx_i - pre, min_idx_i + post + 1
            if s < 0 or e > len(wf_f_i):
                continue
            seg     = wf_f_i[s:e] - baseline_i
            seg_fft = np.fft.rfft(seg, n=N_fft)
            of_amp  = np.real(np.sum(seg_fft * H)) / norm * (-np.sum(sig_mean))
            of_indices.append(idx)
            of_integrals.append(of_amp)
            raw_integrals_sp.append(integrals[idx])

        of_indices       = np.array(of_indices,       dtype=int)
        of_integrals     = np.array(of_integrals)
        raw_integrals_sp = np.array(raw_integrals_sp)

        of_bkg_indices, of_bkg_integrals = [], []
        for i, (wf_i, mi) in enumerate(zip(below_cut_waveforms, below_cut_min_idx)):
            wf_f_i    = np.asarray(wf_i, dtype=np.float32)
            baseline_i = get_baseline(wf_f_i)
            s, e = int(mi) - pre, int(mi) + post + 1
            if s < 0 or e > len(wf_f_i):
                continue
            seg     = wf_f_i[s:e] - baseline_i
            seg_fft = np.fft.rfft(seg, n=N_fft)
            of_bkg_indices.append(i)
            of_bkg_integrals.append(
                np.real(np.sum(seg_fft * H)) / norm * (-np.sum(sig_mean))
            )
        of_bkg_indices   = np.array(of_bkg_indices,   dtype=int)
        of_bkg_integrals = np.array(of_bkg_integrals)
        of_bkg_amps      = below_cut_amplitudes[of_bkg_indices]

        # ── Panel 10: optimal-filter integral vs raw integral ─────────────────
        lo10, hi10 = np.percentile(
            np.concatenate([of_integrals, raw_integrals_sp,
                            of_bkg_integrals, below_cut_integrals]), [1, 99])
        bins10 = np.linspace(lo10, hi10, 151)
        ax10.hist(of_integrals, bins=bins10, histtype="step", color="darkorange",
                  lw=1.2, label=f"optimal-filter integral (N={len(of_integrals):,})")
        ax10.hist(raw_integrals_sp, bins=bins10, histtype="step", color="tomato",
                  lw=1.2, ls="--", label=f"raw integral (N={len(raw_integrals_sp):,})")
        counts_lo10, _ = np.histogram(below_cut_integrals, bins=bins10)
        ax10.hist(below_cut_integrals, bins=bins10, histtype="step", color="steelblue",
                  lw=1.2, ls="--", label=f"raw amp < {AMP_LO} (N={len(below_cut_integrals):,})")
        ax10.hist(of_bkg_integrals, bins=bins10, histtype="step", color="mediumseagreen",
                  lw=1.2, ls=":", label=f"OF amp < {AMP_LO} (N={len(of_bkg_integrals):,})")
        mid_mask = (of_bkg_amps >= 1.0) & (of_bkg_amps < AMP_LO)
        ax10.hist(of_bkg_integrals[mid_mask], bins=bins10, histtype="step", color="darkgreen",
                  lw=1.5, label=f"OF 1 ≤ amp < {AMP_LO} (N={mid_mask.sum():,})")
        bc10 = 0.5 * (bins10[:-1] + bins10[1:])
        x10  = np.linspace(bins10[0], bins10[-1], 500)
        try:
            p0      = [counts_lo10.max(), below_cut_integrals.mean(), below_cut_integrals.std()]
            popt10, _ = curve_fit(gauss, bc10, counts_lo10, p0=p0, maxfev=5000)
            ax10.plot(x10, gauss(x10, *popt10), color="steelblue", lw=1.5,
                      label=f"Gauss fit (raw)  μ={popt10[1]:.1f}  σ={abs(popt10[2]):.1f}")
        except RuntimeError:
            pass
        counts_of_bkg, _ = np.histogram(of_bkg_integrals, bins=bins10)
        try:
            p0_of   = [counts_of_bkg.max(), of_bkg_integrals.mean(), of_bkg_integrals.std()]
            popt_of, _ = curve_fit(gauss, bc10, counts_of_bkg, p0=p0_of, maxfev=5000)
            ax10.plot(x10, gauss(x10, *popt_of), color="mediumseagreen", lw=1.5, ls=":",
                      label=f"Gauss fit (OF)  μ={popt_of[1]:.1f}  σ={abs(popt_of[2]):.1f}")
        except RuntimeError:
            pass
        ax10.set_xlabel("Integral (ADC · samples)")
        ax10.set_ylabel("Waveforms")
        ax10.set_title("Optimal-filter vs raw integral  (panel-7 selection)")
        ax10.legend(fontsize=8)
        ax10.grid(True, alpha=0.3)
        ax10.set_yscale("log")
        top10 = max(np.histogram(of_integrals, bins=bins10)[0].max(),
                    np.histogram(raw_integrals_sp, bins=bins10)[0].max()) * 50
        ax10.set_ylim(0.5, top10)
        # ── Helper: plot aligned waveforms with OF label ──────────────────────
        def plot_of_aligned(ax, wf_src, mi_src, of_vals, raw_vals, title, n=5):
            pool = list(range(len(of_vals)))
            chosen = rng.choice(pool, size=min(n, len(pool)), replace=False)
            y_off = 0.0
            for k in chosen:
                wf_a = np.asarray(wf_src[k], dtype=np.float32)
                bl   = get_baseline(wf_a)
                mi      = int(mi_src[k])
                s, e    = mi - pre, mi + post + 1
                if s < 0 or e > len(wf_a):
                    continue
                raw_lbl = f"  raw∫={raw_vals[k]:.0f}" if raw_vals is not None else ""
                ax.plot(t_rel, wf_a[s:e] - bl + y_off, lw=0.7, alpha=0.8,
                        label=f"OF∫={of_vals[k]:.0f}{raw_lbl}")
                y_off += 12.0
            ax.axvline(0, color="gray", lw=0.8, ls="--", label="minimum")
            ax.axhline(0, color="gray", lw=0.5, ls=":")
            ax.set_xlabel("Sample relative to minimum")
            ax.set_ylabel("ADC − baseline")
            ax.set_title(title)
            ax.legend(fontsize=6, ncol=2)
            ax.grid(True, alpha=0.3)

        # ax11: blue (below-cut) events, any OF integral
        bkg_wf_src  = [below_cut_waveforms[i] for i in of_bkg_indices]
        bkg_mi_src  = [below_cut_min_idx[i]   for i in of_bkg_indices]
        plot_of_aligned(ax11, bkg_wf_src, bkg_mi_src, of_bkg_integrals,
                        raw_vals=None,
                        title=f"OF waveforms: amp < {AMP_LO} (blue histogram)")

        # ax12: orange, OF integral in [10, 20]
        m12 = (of_integrals >= 10) & (of_integrals <= 20)
        wf12 = [waveforms[i] for i in of_indices[m12]]
        mi12 = [min_indices[i] for i in of_indices[m12]]
        plot_of_aligned(ax12, wf12, mi12, of_integrals[m12], raw_integrals_sp[m12],
                        title="OF waveforms: orange 10 ≤ OF∫ ≤ 20")

        # ax13: orange, OF integral in [30, 50]
        m13 = (of_integrals >= 30) & (of_integrals <= 50)
        wf13 = [waveforms[i] for i in of_indices[m13]]
        mi13 = [min_indices[i] for i in of_indices[m13]]
        plot_of_aligned(ax13, wf13, mi13, of_integrals[m13], raw_integrals_sp[m13],
                        title="OF waveforms: orange 30 ≤ OF∫ ≤ 50")

        # ax14: red (raw integral), raw integral > 100
        m14 = raw_integrals_sp > 100
        wf14 = [waveforms[i] for i in of_indices[m14]]
        mi14 = [min_indices[i] for i in of_indices[m14]]
        plot_of_aligned(ax14, wf14, mi14, of_integrals[m14], raw_integrals_sp[m14],
                        title="OF waveforms: red raw∫ > 100")

        # ax15: below-cut events in the OF right-side bump (OF integral > μ+5σ)
        of_bkg_mean  = of_bkg_integrals.mean()
        of_bkg_sigma = of_bkg_integrals.std()
        bump_thresh  = of_bkg_mean + 5 * of_bkg_sigma
        bump_mask    = of_bkg_integrals > bump_thresh
        if bump_mask.sum() > 0:
            bump_wf_src = [below_cut_waveforms[of_bkg_indices[k]] for k in np.where(bump_mask)[0]]
            bump_mi_src = [below_cut_min_idx[of_bkg_indices[k]]   for k in np.where(bump_mask)[0]]
            bump_of     = of_bkg_integrals[bump_mask]
            plot_of_aligned(ax15, bump_wf_src, bump_mi_src, bump_of,
                            raw_vals=None,
                            title=f"OF bump waveforms: amp < {AMP_LO},  OF∫ > {bump_thresh:.1f}  (μ+5σ)")
        else:
            ax15.set_visible(False)
    else:
        ax9.set_visible(False)
        ax10.set_visible(False)
        ax11.set_visible(False)
        ax12.set_visible(False)
        ax13.set_visible(False)
        ax14.set_visible(False)
        ax15.set_visible(False)

    fig.suptitle(f"DT5751  —  {len(waveforms):,} waveforms", fontsize=11)
    fig.tight_layout()
    out = "amplitude_integral.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot amplitude and integral distributions from DT5751.root")
    parser.add_argument("--root-file",   default=ROOT_FILE)
    parser.add_argument("--max-events",  type=int, default=MAX_EVENTS)
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()
    main(args.root_file, args.max_events, args.seed)
