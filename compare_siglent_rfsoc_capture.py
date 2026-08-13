#!/usr/bin/env python3
"""Align a Siglent waveform prediction with an RFSoC four-channel capture.

The Siglent diagnostic file contains the 75 MSa/s waveform requested from the
generator.  The RFSoC text capture contains four 614.4 MSa/s ADC channels in
ADC_D, ADC_C, ADC_B, ADC_A order.  This script resamples the requested waveform
to the RFSoC rate, searches for a small circular timing offset, and fits the
measured ADC gain.  A gain estimate is useful only when the fitted correlation
is strong; the script deliberately warns instead of recommending an amplitude
correction for an uncorrelated capture.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


RFSOC_SAMPLE_RATE_HZ = 614_400_000.0
RFSOC_WINDOW_START_SAMPLE = 3_276
RFSOC_WINDOW_SAMPLES = 6_144
CHANNEL_NAMES = ("ADC_D", "ADC_C", "ADC_B", "ADC_A")


@dataclass(frozen=True)
class FitResult:
    lag_samples: int
    correlation: float
    gain: float
    intercept: float
    residual_rms: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "capture",
        type=Path,
        help="Four-column text file written by test_adc_word2",
    )
    parser.add_argument(
        "diagnostic",
        type=Path,
        help="CSV diagnostic written by export_siglent_raw_waveform.py",
    )
    parser.add_argument(
        "--channel",
        choices=CHANNEL_NAMES,
        default="ADC_B",
        help="Driven ADC channel (default: ADC_B)",
    )
    parser.add_argument(
        "--window-start-sample",
        type=int,
        default=RFSOC_WINDOW_START_SAMPLE,
        help="First capture sample in the 10 us BDT window (default: 3276)",
    )
    parser.add_argument(
        "--window-samples",
        type=int,
        default=RFSOC_WINDOW_SAMPLES,
        help="Number of RFSoC samples in the BDT window (default: 6144)",
    )
    parser.add_argument(
        "--max-lag-us",
        type=float,
        default=5.0,
        help=(
            "Maximum positive or negative circular alignment offset "
            "(default: 5 us, the full independent range of a 10 us period)"
        ),
    )
    parser.add_argument(
        "--assumed-counts-per-volt",
        type=float,
        help=(
            "Signed target counts per generator volt. Normally inferred from "
            "the diagnostic file; use this only for a legacy diagnostic whose "
            "target and generator-voltage columns use different timing"
        ),
    )
    parser.add_argument(
        "--trigger-source",
        choices=("independent", "driven-channel-sync"),
        default="independent",
        help=(
            "independent: PPS comes from CH2 or another independent source; "
            "driven-channel-sync: PPS is derived from the driven waveform. "
            "Default: independent"
        ),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        help="Optional output PNG comparing the aligned traces",
    )
    return parser.parse_args()


def load_capture(path: Path, start: int, count: int) -> np.ndarray:
    capture = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if capture.shape[1] != 4:
        raise ValueError(
            f"{path} has {capture.shape[1]} columns; expected ADC_D/C/B/A"
        )
    if start < 0 or count <= 0 or start + count > len(capture):
        raise ValueError(
            f"requested capture window [{start}, {start + count}) is outside "
            f"the {len(capture)}-sample file"
        )
    return capture[start : start + count]


def centered_scale(source: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return target/source least-squares scale and centered correlation."""
    x = np.asarray(source, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("scale inputs must be same-length 1-D arrays")
    x = x - x.mean()
    y = y - y.mean()
    x_energy = float(np.dot(x, x))
    y_energy = float(np.dot(y, y))
    if x_energy == 0.0 or y_energy == 0.0:
        raise ValueError("cannot calibrate a constant waveform")
    scale = float(np.dot(x, y) / x_energy)
    correlation = float(np.dot(x, y) / np.sqrt(x_energy * y_energy))
    return scale, correlation


def load_diagnostic(path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    names = table.dtype.names or ()
    required = {"target_rfsoc_counts", "actual_generator_volts"}
    missing = sorted(required.difference(names))
    if missing:
        raise ValueError(f"{path} is missing diagnostic columns: {missing}")
    target = np.atleast_1d(table["target_rfsoc_counts"]).astype(np.float64)
    volts = np.atleast_1d(table["actual_generator_volts"]).astype(np.float64)
    if len(target) < 8 or not np.all(np.isfinite(target)):
        raise ValueError("diagnostic target waveform is invalid")
    # New exporter files include the target trace on the generator's shifted
    # phase axis.  It is the correct column for recovering the signed transfer
    # encoded into the CSV.  With zero embedded delay, legacy target counts are
    # equivalent.
    transfer_target_name = "generator_phase_target_rfsoc_counts"
    transfer_target = (
        np.atleast_1d(table[transfer_target_name]).astype(np.float64)
        if transfer_target_name in names
        else target
    )
    signed_counts_per_volt, transfer_correlation = centered_scale(
        volts, transfer_target
    )
    return target, volts, signed_counts_per_volt, transfer_correlation


def resample_period(values: np.ndarray, output_points: int) -> np.ndarray:
    # Reduce the exact integer ratio so resample_poly does not do needless work.
    divisor = np.gcd(len(values), output_points)
    result = resample_poly(
        values,
        output_points // divisor,
        len(values) // divisor,
        window=("kaiser", 5.0),
        padtype="wrap",
    )
    if len(result) != output_points:
        raise AssertionError(
            f"resampling returned {len(result)} points, expected {output_points}"
        )
    return result


def fit_at_lag(template: np.ndarray, measured: np.ndarray, lag: int) -> FitResult:
    aligned = np.roll(template, lag)
    x = aligned - aligned.mean()
    y = measured - measured.mean()
    x_energy = float(np.dot(x, x))
    y_energy = float(np.dot(y, y))
    if x_energy == 0.0 or y_energy == 0.0:
        raise ValueError("cannot correlate a constant waveform")
    gain = float(np.dot(x, y) / x_energy)
    intercept = float(measured.mean() - gain * aligned.mean())
    residual = measured - (gain * aligned + intercept)
    correlation = float(np.dot(x, y) / np.sqrt(x_energy * y_energy))
    return FitResult(
        lag_samples=lag,
        correlation=correlation,
        gain=gain,
        intercept=intercept,
        residual_rms=float(np.sqrt(np.mean(residual * residual))),
    )


def best_fit(
    template: np.ndarray, measured: np.ndarray, max_lag_samples: int
) -> FitResult:
    centered_template = template - template.mean()
    centered_measured = measured - measured.mean()
    circular_correlation = np.fft.ifft(
        np.fft.fft(centered_measured) * np.conj(np.fft.fft(centered_template))
    ).real
    indices = np.arange(len(template), dtype=np.int64)
    signed_lags = np.where(indices <= len(template) // 2, indices, indices - len(template))
    allowed = np.abs(signed_lags) <= max_lag_samples
    allowed_indices = indices[allowed]
    best_index = int(allowed_indices[np.argmax(np.abs(circular_correlation[allowed]))])
    return fit_at_lag(template, measured, int(signed_lags[best_index]))


def measured_adc_gain(fit: FitResult, target_counts_per_volt: float) -> float:
    return target_counts_per_volt * fit.gain


def print_fit(name: str, fit: FitResult, target_counts_per_volt: float) -> None:
    lag_us = fit.lag_samples / RFSOC_SAMPLE_RATE_HZ * 1e6
    print(f"{name} best alignment:")
    print(f"  lag                 : {fit.lag_samples:+d} samples ({lag_us:+.6f} us)")
    print(f"  correlation         : {fit.correlation:+.6f}")
    print(f"  fitted scale        : {fit.gain:+.6f} measured/expected")
    print(f"  fitted intercept    : {fit.intercept:+.6f} ADC counts")
    print(f"  residual RMS        : {fit.residual_rms:.6f} ADC counts")
    if abs(fit.correlation) < 0.20:
        print("  calibration         : INVALID (correlation is below 0.20)")
        return
    measured_gain = measured_adc_gain(fit, target_counts_per_volt)
    print(f"  measured ADC gain   : {measured_gain:+.6f} counts/V")
    print(f"  voltage correction  : {1.0 / abs(fit.gain):.6f} x")
    if fit.gain < 0:
        print("  polarity            : inverted relative to the diagnostic waveform")


def write_plot(
    path: Path,
    expected: np.ndarray,
    measured: np.ndarray,
    summed: np.ndarray,
    fit: FitResult,
) -> None:
    import matplotlib.pyplot as plt

    aligned = np.roll(expected, fit.lag_samples)
    fitted = fit.gain * aligned + fit.intercept
    time_us = np.arange(len(expected)) / RFSOC_SAMPLE_RATE_HZ * 1e6
    figure, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(time_us, measured, linewidth=0.7, label="Measured driven channel")
    axes[0].plot(time_us, fitted, linewidth=1.0, label="Aligned and fitted prediction")
    axes[0].set_ylabel("ADC counts")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(time_us, summed, linewidth=0.7, label="Measured four-channel sum")
    axes[1].plot(time_us, fitted, linewidth=1.0, label="Driven-channel fit")
    axes[1].set_xlabel("Time after BDT-window start [us]")
    axes[1].set_ylabel("ADC counts")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.suptitle(
        f"Siglent/RFSoC alignment: lag={fit.lag_samples:+d} samples, "
        f"correlation={fit.correlation:+.3f}, scale={fit.gain:+.3f}"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.max_lag_us < 0.0:
        raise ValueError("--max-lag-us must be non-negative")
    if args.assumed_counts_per_volt == 0.0:
        raise ValueError("--assumed-counts-per-volt must be nonzero")

    capture = load_capture(
        args.capture, args.window_start_sample, args.window_samples
    )
    (
        diagnostic_counts,
        diagnostic_volts,
        inferred_counts_per_volt,
        transfer_correlation,
    ) = load_diagnostic(args.diagnostic)
    target_counts_per_volt = (
        inferred_counts_per_volt
        if args.assumed_counts_per_volt is None
        else args.assumed_counts_per_volt
    )
    if args.assumed_counts_per_volt is None and abs(transfer_correlation) < 0.999:
        raise ValueError(
            "diagnostic target-to-voltage transfer is not reliable "
            f"(correlation={transfer_correlation:+.6f}); pass the signed "
            "--assumed-counts-per-volt used to generate this legacy file"
        )
    expected = resample_period(diagnostic_counts, args.window_samples)
    driven = capture[:, CHANNEL_NAMES.index(args.channel)]
    summed = capture.sum(axis=1)
    max_lag_samples = min(
        args.window_samples // 2,
        int(round(args.max_lag_us * 1e-6 * RFSOC_SAMPLE_RATE_HZ)),
    )

    zero_fit = fit_at_lag(expected, driven, 0)
    driven_fit = best_fit(expected, driven, max_lag_samples)
    sum_fit = fit_at_lag(expected, summed, driven_fit.lag_samples)

    print(f"Capture BDT window: [{args.window_start_sample}, "
          f"{args.window_start_sample + args.window_samples})")
    print(f"Diagnostic points: {len(diagnostic_counts)} -> {len(expected)}")
    print(
        "Diagnostic target transfer: "
        f"{target_counts_per_volt:+.6f} counts/V"
    )
    print(
        f"Expected target range: {expected.min():.6f} to "
        f"{expected.max():.6f} ADC counts"
    )
    print(
        f"Driven-channel range: {driven.min():.6f} to "
        f"{driven.max():.6f} ADC counts"
    )
    print(f"Zero-lag correlation: {zero_fit.correlation:+.6f}")
    print_fit(args.channel, driven_fit, target_counts_per_volt)
    print_fit("Four-channel sum at the same lag", sum_fit, target_counts_per_volt)

    if abs(driven_fit.correlation) >= 0.20:
        peak_voltage = float(np.max(np.abs(diagnostic_volts)))
        recommended_vpp = 2.0 * peak_voltage / abs(driven_fit.gain) * 1.05
        print(f"Minimum generator range with 5% headroom: {recommended_vpp:.9g} Vpp")
        measured_gain = measured_adc_gain(driven_fit, target_counts_per_volt)
        print(
            "Use --rfsoc-counts-per-generator-volt "
            f"{abs(measured_gain):.9g} "
            "when regenerating the CSV."
        )
        response_polarity = 1 if measured_gain > 0.0 else -1
        print(f"Use --adc-response-polarity {response_polarity:+d}.")
        lag_us = driven_fit.lag_samples / RFSOC_SAMPLE_RATE_HZ * 1e6
        print(f"Measured circular timing offset: {lag_us:+.9g} us.")
        if args.trigger_source == "independent":
            print(
                "Use --trigger-alignment-delay-us "
                f"{-lag_us:+.9g}; then re-align/arm the independent trigger."
            )
        else:
            print(
                "Do not correct timing by rotating the driven waveform while "
                "its own Sync supplies PPS; use an independent trigger."
            )

    if args.plot is not None:
        write_plot(args.plot, expected, driven, summed, driven_fit)
        print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
