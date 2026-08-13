#!/usr/bin/env python3
"""Export one raw simulated waveform for a Siglent SDG2042X.

Unlike the older RFSoC exporter, this script expects a time-domain waveform,
normally the 10,000-point output of ``generate_single_simulated_event.py``.
It never treats 1,250 FPGA BDT features as an analog waveform.

The SDG2042X can play user-defined samples point by point at up to 75 MSa/s.
The default therefore converts a 10 us, 1 GS/s input waveform to 750 TrueArb
points.  The primary output is an SDG2X-format CSV file that the generator can
recall directly from a USB stick.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly

from rfsoc_fake_preprocessing import (
    NOMINAL_DT5751_FULL_SCALE_VPP,
    NOMINAL_RFSOC_ADC_SCALE,
    NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT,
)


SDG2042X_TRUEARB_MIN_SAMPLE_RATE_HZ = 1.0e-6
SDG2042X_TRUEARB_MAX_SAMPLE_RATE_HZ = 75_000_000.0
SDG2042X_MIN_POINTS = 8
SDG2042X_MAX_POINTS = 8_000_000
NOMINAL_AWG_SAMPLE_RATE_HZ = SDG2042X_TRUEARB_MAX_SAMPLE_RATE_HZ
NOMINAL_SIGLENT_AMPLITUDE_VPP = 0.020


def load_raw_waveform(path: Path, index: int | None) -> np.ndarray:
    waveform = np.load(path, allow_pickle=False)
    if waveform.ndim == 1:
        if index is not None:
            raise ValueError("--index is only valid for a 2-D waveform stack")
        result = waveform
    elif waveform.ndim == 2:
        if index is None:
            raise ValueError("a 2-D waveform stack requires --index")
        if not 0 <= index < len(waveform):
            raise IndexError(f"--index {index} is outside [0, {len(waveform)})")
        result = waveform[index]
    else:
        raise ValueError(f"expected a 1-D waveform or 2-D stack, got {waveform.shape}")
    if len(result) < 8:
        raise ValueError("Siglent arbitrary waveforms require at least 8 points")
    if result.dtype.kind not in "iuf" or not np.all(np.isfinite(result)):
        raise TypeError("waveform must contain finite numeric samples")
    return result.astype(np.float64)


def remove_baseline(values: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    if mode == "none":
        baseline = 0.0
    elif mode == "median":
        baseline = float(np.median(values))
    elif mode == "mean":
        baseline = float(np.mean(values))
    elif mode == "first":
        baseline = float(values[0])
    else:
        raise ValueError(f"unsupported baseline mode {mode!r}")
    return values - baseline, baseline


def resample_for_awg(
    values: np.ndarray,
    input_sample_rate_hz: float,
    awg_sample_rate_hz: float,
) -> tuple[np.ndarray, float]:
    if input_sample_rate_hz <= 0 or awg_sample_rate_hz <= 0:
        raise ValueError("sample rates must be positive")
    duration_s = len(values) / input_sample_rate_hz
    output_points = int(round(duration_s * awg_sample_rate_hz))
    if output_points < 8:
        raise ValueError("AWG sample rate produces fewer than 8 points")
    if output_points == len(values):
        return values.copy(), duration_s

    ratio = Fraction(output_points, len(values))
    resampled = resample_poly(
        values,
        ratio.numerator,
        ratio.denominator,
        window=("kaiser", 5.0),
        padtype="constant",
    )
    if len(resampled) != output_points:
        raise AssertionError(
            f"resampling produced {len(resampled)} points, expected {output_points}"
        )
    return resampled, output_points / awg_sample_rate_hz


def validate_sdg2042x_configuration(
    *,
    point_count: int,
    sample_rate_hz: float,
    channel: int,
    waveform_name: str,
) -> None:
    """Reject settings outside the SDG2042X TrueArb limits."""
    if not SDG2042X_MIN_POINTS <= point_count <= SDG2042X_MAX_POINTS:
        raise ValueError(
            "SDG2042X TrueArb waveform length must be in "
            f"[{SDG2042X_MIN_POINTS}, {SDG2042X_MAX_POINTS}] points; "
            f"got {point_count}"
        )
    if not (
        SDG2042X_TRUEARB_MIN_SAMPLE_RATE_HZ
        <= sample_rate_hz
        <= SDG2042X_TRUEARB_MAX_SAMPLE_RATE_HZ
    ):
        raise ValueError(
            "SDG2042X TrueArb sample rate must be in "
            f"[{SDG2042X_TRUEARB_MIN_SAMPLE_RATE_HZ:g}, "
            f"{SDG2042X_TRUEARB_MAX_SAMPLE_RATE_HZ:g}] Sa/s; "
            f"got {sample_rate_hz:g}"
        )
    if channel not in (1, 2):
        raise ValueError("SDG2042X channel must be 1 or 2")
    if not re.fullmatch(r"[A-Za-z0-9_]+", waveform_name):
        raise ValueError(
            "waveform name must contain only ASCII letters, digits, and underscores"
        )


def write_sdg2042x_usb_csv(
    path: Path,
    actual_volts: np.ndarray,
    *,
    sample_rate_hz: float,
    amplitude_vpp: float,
    offset_v: float,
    channel: int,
) -> float:
    """Write Siglent's SDG2X CSV format for recall from external USB memory."""
    values = np.asarray(actual_volts, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("USB waveform values must be a finite 1-D array")
    validate_sdg2042x_configuration(
        point_count=len(values),
        sample_rate_hz=sample_rate_hz,
        channel=channel,
        waveform_name=path.stem,
    )
    if not np.isfinite(amplitude_vpp) or amplitude_vpp <= 0:
        raise ValueError("amplitude_vpp must be finite and positive")
    if not np.isfinite(offset_v):
        raise ValueError("offset_v must be finite")

    arb_frequency_hz = sample_rate_hz / len(values)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(["data length", len(values)])
        writer.writerow(["frequency", f"{arb_frequency_hz:.12g}"])
        writer.writerow(["amp", f"{amplitude_vpp:.12g}"])
        writer.writerow(["offset", f"{offset_v:.12g}"])
        writer.writerow(["phase", "0"])
        for _ in range(7):
            writer.writerow(["", ""])
        writer.writerow(["xpos", "value"])
        for index, value in enumerate(values):
            writer.writerow(
                [
                    f"{index / sample_rate_hz:.12e}",
                    f"{value:.12e}",
                ]
            )
    return arb_frequency_hz


def resolve_output_prefix(output_prefix: Path, usb_dir: Path | None) -> Path:
    """Place the output at the USB mount without silently creating a fake mount."""
    if usb_dir is None:
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        return output_prefix
    if not usb_dir.exists():
        raise FileNotFoundError(
            f"USB directory does not exist: {usb_dir}; mount the stick first"
        )
    if not usb_dir.is_dir():
        raise NotADirectoryError(f"USB output path is not a directory: {usb_dir}")
    return usb_dir / output_prefix.name


def convert_counts_to_siglent(
    dt5751_counts: np.ndarray,
    *,
    rfsoc_adc_scale: float,
    rfsoc_counts_per_generator_volt: float,
    adc_response_polarity: int = 1,
    amplitude_vpp: float,
    offset_v: float,
    polarity: int,
    max_code: int = 32_767,
    allow_clipping: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert DT5751-domain samples to target RFSoC counts, volts, and DAC codes."""
    if not np.isfinite(rfsoc_adc_scale) or rfsoc_adc_scale <= 0:
        raise ValueError("rfsoc_adc_scale must be finite and positive")
    if (
        not np.isfinite(rfsoc_counts_per_generator_volt)
        or rfsoc_counts_per_generator_volt <= 0
    ):
        raise ValueError("rfsoc_counts_per_generator_volt must be finite and positive")
    if not np.isfinite(amplitude_vpp) or amplitude_vpp <= 0:
        raise ValueError("amplitude_vpp must be finite and positive")
    if not np.isfinite(offset_v):
        raise ValueError("offset_v must be finite")
    if polarity not in (-1, 1):
        raise ValueError("polarity must be +1 or -1")
    if adc_response_polarity not in (-1, 1):
        raise ValueError("adc_response_polarity must be +1 or -1")
    if not 1 <= max_code <= 32_767:
        raise ValueError("max_code must be in [1, 32767]")

    target_rfsoc_counts = polarity * rfsoc_adc_scale * dt5751_counts
    # ``polarity`` controls the desired digitized signal.  The response
    # polarity instead describes the measured electrical transfer from the
    # generator connector to signed RFSoC samples.  Keeping the two separate
    # lets an inverting ADC path reproduce the original target counts without
    # also inverting the diagnostic target.
    generator_volts = target_rfsoc_counts / (
        adc_response_polarity * rfsoc_counts_per_generator_volt
    )
    normalized = (generator_volts - offset_v) / (amplitude_vpp / 2.0)
    clipping_mask = (normalized < -1.0) | (normalized > 1.0)
    clipped_count = int(np.count_nonzero(clipping_mask))
    if clipped_count and not allow_clipping:
        required_low = float(generator_volts.min())
        required_high = float(generator_volts.max())
        raise ValueError(
            "waveform exceeds the requested generator range; "
            f"requires [{required_low:.6g}, {required_high:.6g}] V, while "
            f"amplitude/offset provide [{offset_v-amplitude_vpp/2:.6g}, "
            f"{offset_v+amplitude_vpp/2:.6g}] V"
        )
    codes = np.rint(np.clip(normalized, -1.0, 1.0) * max_code).astype("<i2")
    actual_volts = offset_v + codes.astype(np.float64) / max_code * (amplitude_vpp / 2.0)
    return target_rfsoc_counts, generator_volts, actual_volts, codes, clipped_count


def apply_circular_delay(
    values: np.ndarray,
    *,
    delay_us: float,
    sample_rate_hz: float,
) -> tuple[np.ndarray, float, float]:
    """Apply a fractional delay to a periodic, band-limited TrueArb trace."""
    if not np.isfinite(delay_us):
        raise ValueError("delay_us must be finite")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be finite and positive")
    array = np.asarray(values)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError("values must be a nonempty 1-D array")
    delay_samples = delay_us * 1e-6 * sample_rate_hz
    frequencies = np.fft.fftfreq(len(array))
    phase = np.exp(-2j * np.pi * frequencies * delay_samples)
    delayed = np.fft.ifft(np.fft.fft(array.astype(np.float64)) * phase).real
    return delayed, delay_samples, delay_us


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("waveform", type=Path, help="Raw 1-D .npy waveform or 2-D stack")
    parser.add_argument("--index", type=int)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("siglent_event"),
        help="Output path and filename base; use only letters, digits, underscores",
    )
    parser.add_argument(
        "--usb-dir",
        type=Path,
        help=(
            "Mounted USB-stick directory; files are written here using the "
            "--output-prefix base name"
        ),
    )
    parser.add_argument("--input-sample-rate-hz", type=float, default=1_000_000_000)
    parser.add_argument(
        "--awg-sample-rate-hz",
        type=float,
        default=NOMINAL_AWG_SAMPLE_RATE_HZ,
        help="TrueArb point rate (default: SDG2042X maximum 75 MSa/s)",
    )
    parser.add_argument(
        "--rfsoc-adc-scale",
        type=float,
        default=NOMINAL_RFSOC_ADC_SCALE,
        help=(
            "Target RFSoC counts per simulated DT5751 count "
            f"(default: nominal {NOMINAL_RFSOC_ADC_SCALE:.10g})"
        ),
    )
    parser.add_argument(
        "--rfsoc-counts-per-generator-volt",
        type=float,
        default=NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT,
        help=(
            "RFSoC ADC counts per generator volt, including cabling/gain "
            f"(default: nominal {NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT:.10g})"
        ),
    )
    parser.add_argument(
        "--adc-response-polarity",
        type=int,
        choices=(-1, 1),
        default=1,
        help=(
            "Measured sign of RFSoC ADC counts per positive generator volt. "
            "Use -1 for an inverting generator-to-ADC path. Default: +1"
        ),
    )
    parser.add_argument(
        "--amplitude-vpp",
        type=float,
        default=NOMINAL_SIGLENT_AMPLITUDE_VPP,
        help="Generator channel range (default: nominal 0.020 Vpp)",
    )
    parser.add_argument("--offset-v", type=float, default=0.0)
    parser.add_argument("--polarity", type=int, choices=(-1, 1), default=1)
    parser.add_argument(
        "--trigger-alignment-delay-us",
        type=float,
        default=0.0,
        help=(
            "Circularly delay the generator samples with a Fourier phase "
            "shift. This changes trigger-relative timing only when the trigger "
            "is independent of CH1; CH1 rear Sync can shift with the CH1 Arb "
            "waveform. Default: 0"
        ),
    )
    parser.add_argument(
        "--center",
        choices=("none", "median", "mean", "first"),
        default="none",
        help="Optional baseline subtraction; default keeps the generated values unchanged",
    )
    parser.add_argument("--max-code", type=int, default=32_767)
    parser.add_argument("--allow-clipping", action="store_true")
    parser.add_argument(
        "--channel", type=int, choices=(1, 2), default=1, help="SDG output channel"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_raw_waveform(args.waveform, args.index)
    centered, removed_baseline = remove_baseline(raw, args.center)
    resampled, actual_duration_s = resample_for_awg(
        centered,
        args.input_sample_rate_hz,
        args.awg_sample_rate_hz,
    )
    prefix = resolve_output_prefix(args.output_prefix, args.usb_dir)
    validate_sdg2042x_configuration(
        point_count=len(resampled),
        sample_rate_hz=args.awg_sample_rate_hz,
        channel=args.channel,
        waveform_name=prefix.name,
    )
    generator_resampled, delay_samples, applied_delay_us = apply_circular_delay(
        resampled,
        delay_us=args.trigger_alignment_delay_us,
        sample_rate_hz=args.awg_sample_rate_hz,
    )
    (
        generator_phase_target_counts,
        requested_volts,
        actual_volts,
        codes,
        clipped_count,
    ) = (
        convert_counts_to_siglent(
            generator_resampled,
            rfsoc_adc_scale=args.rfsoc_adc_scale,
            rfsoc_counts_per_generator_volt=args.rfsoc_counts_per_generator_volt,
            adc_response_polarity=args.adc_response_polarity,
            amplitude_vpp=args.amplitude_vpp,
            offset_v=args.offset_v,
            polarity=args.polarity,
            max_code=args.max_code,
            allow_clipping=args.allow_clipping,
        )
    )
    # Keep this target on the desired trigger-relative time axis.  The
    # generator-phase target above is delayed solely to compensate the
    # measured rear-Sync alignment.
    target_counts = args.polarity * args.rfsoc_adc_scale * resampled

    usb_csv_path = prefix.with_suffix(".csv")
    diagnostic_csv_path = prefix.parent / f"{prefix.name}_diagnostic.txt"
    settings_path = prefix.parent / f"{prefix.name}_settings.txt"
    arb_frequency_hz = write_sdg2042x_usb_csv(
        usb_csv_path,
        actual_volts,
        sample_rate_hz=args.awg_sample_rate_hz,
        amplitude_vpp=args.amplitude_vpp,
        offset_v=args.offset_v,
        channel=args.channel,
    )
    with diagnostic_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "index",
                "time_ns",
                "dt5751_counts_resampled",
                "target_rfsoc_counts",
                "generator_phase_target_rfsoc_counts",
                "requested_generator_volts",
                "dac_code",
                "actual_generator_volts",
            ]
        )
        for index, values in enumerate(
            zip(
                resampled,
                target_counts,
                generator_phase_target_counts,
                requested_volts,
                codes,
                actual_volts,
            )
        ):
            (
                dt_counts,
                rfsoc_counts,
                generator_phase_counts,
                requested_v,
                code,
                actual_v,
            ) = values
            writer.writerow(
                [
                    index,
                    f"{index / args.awg_sample_rate_hz * 1e9:.10g}",
                    f"{dt_counts:.10g}",
                    f"{rfsoc_counts:.10g}",
                    f"{generator_phase_counts:.10g}",
                    f"{requested_v:.10g}",
                    int(code),
                    f"{actual_v:.10g}",
                ]
            )

    with settings_path.open("w", encoding="utf-8") as handle:
        handle.write("Siglent SDG2042X simulated event settings\n")
        handle.write("==========================================\n")
        handle.write(f"Input: {args.waveform}\n")
        handle.write(f"Input index: {args.index}\n")
        handle.write(f"Input points: {len(raw)}\n")
        handle.write(f"Output points: {len(codes)}\n")
        handle.write(f"Input sample rate: {args.input_sample_rate_hz:.10g} Hz\n")
        handle.write(f"AWG point rate: {args.awg_sample_rate_hz:.10g} Hz\n")
        handle.write("ARB mode: TrueArb (point by point)\n")
        handle.write(f"Actual period: {actual_duration_s * 1e6:.10g} us\n")
        handle.write(f"ARB frequency: {arb_frequency_hz:.10g} Hz\n")
        handle.write(f"SDG channel: C{args.channel}\n")
        handle.write(f"USB waveform file: {usb_csv_path.name}\n")
        handle.write(f"Channel amplitude: {args.amplitude_vpp:.10g} Vpp\n")
        handle.write(f"Channel offset: {args.offset_v:.10g} V\n")
        handle.write("Output load setting: 50 ohm\n")
        handle.write("USB format: Siglent SDG2X CSV template\n")
        handle.write(f"Removed baseline ({args.center}): {removed_baseline:.10g}\n")
        handle.write(
            "Nominal calibration assumption: DT5751 "
            f"{NOMINAL_DT5751_FULL_SCALE_VPP:.10g} Vpp / 10 bit, "
            "Siglent load setting 50 ohm, RFSoC DSA 0 dB\n"
        )
        handle.write(f"RFSoC ADC scale: {args.rfsoc_adc_scale:.10g}\n")
        handle.write(
            "RFSoC counts per generator volt: "
            f"{args.rfsoc_counts_per_generator_volt:.10g}\n"
        )
        handle.write(f"Desired signal polarity: {args.polarity:+d}\n")
        handle.write(f"ADC response polarity: {args.adc_response_polarity:+d}\n")
        handle.write(
            "Requested trigger-alignment delay: "
            f"{args.trigger_alignment_delay_us:.10g} us\n"
        )
        handle.write(
            f"Applied circular delay: {delay_samples:.10g} TrueArb samples "
            f"({applied_delay_us:.10g} us)\n"
        )
        if args.trigger_alignment_delay_us != 0.0:
            handle.write(
                "Timing warning: a CH1-derived rear Sync can move with the "
                "shifted CH1 Arb waveform. Use CH2 Sync or another independent "
                "trigger when this delay must change trigger-relative timing.\n"
            )
        handle.write(f"Clipped output points: {clipped_count}\n")
        handle.write("\nSDG2042X front-panel recall\n")
        handle.write("1. Insert the USB stick and wait for USB Device (0:).\n")
        handle.write("2. Keep the selected channel output OFF.\n")
        handle.write("3. Press Store/Recall, then File Type, then Data.\n")
        handle.write("4. Select USB Device (0:) and Browse.\n")
        handle.write(f"5. Select {usb_csv_path.name} and press Recall.\n")
        handle.write(
            f"6. Verify Arb Mode=TrueArb and SRate={args.awg_sample_rate_hz:.10g} Sa/s.\n"
        )
        handle.write(
            f"7. Verify frequency={arb_frequency_hz:.10g} Hz, "
            f"amplitude={args.amplitude_vpp:.10g} Vpp, "
            f"offset={args.offset_v:.10g} V, and load=50 ohm.\n"
        )
        handle.write(
            f"8. For RFSoC triggering, set rear Sync ON with source CH{args.channel}.\n"
        )
        handle.write("9. Turn the channel output ON only after checking the setup.\n")

    print(f"Wrote USB waveform {usb_csv_path}")
    print(f"Wrote diagnostics {diagnostic_csv_path}")
    print(f"Wrote {settings_path}")
    print(f"Output points: {len(codes)}")
    print(f"Set AWG point rate: {args.awg_sample_rate_hz:.10g} samples/s")
    print(f"Set ARB frequency: {arb_frequency_hz:.10g} Hz")
    print(f"Set channel amplitude: {args.amplitude_vpp:.10g} Vpp")
    print(f"Set channel offset: {args.offset_v:.10g} V")
    print(
        f"Applied trigger-alignment delay: {delay_samples:.10g} TrueArb samples "
        f"({applied_delay_us:.10g} us)"
    )
    print(
        "Requested generator range: "
        f"{requested_volts.min():.10g} to {requested_volts.max():.10g} V"
    )
    print(
        "Expected RFSoC range (driven channel only): "
        f"{target_counts.min():.10g} to {target_counts.max():.10g} counts"
    )
    if args.usb_dir is not None:
        print("USB package is ready; eject the stick safely before removing it")


if __name__ == "__main__":
    main()
