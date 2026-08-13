#!/usr/bin/env python3
"""Generate one raw, measurement-driven CsI signal waveform.

The output is a 10 us time-domain waveform with 10,000 samples at 1 GS/s.  It
is intended for playback through a function generator into one RFSoC ADC
channel.  It is deliberately saved before RFSoC resampling, RFDC-word
averaging, or BDT feature selection.

Signal charge/timing is sampled from the ROOT distributions used by
``waveform_sig_v2.py``.  The ADC baseline and individual pulse shapes are drawn
from the measured libraries used by ``waveforms_bkg_v4.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


WAVEFORM_LEN = 10_000
SAMPLE_RATE_HZ = 1_000_000_000
PRE_SAMPLES = 10
POST_SAMPLES = 45
DEFAULT_MAX_T_NS = 35_000

SIGNAL_NAMES = {
    1: "nu_mu",
    2: "anti_nu_mu",
    3: "nu_e",
}
ENERGY_HISTOGRAMS = {
    1: "E_v_mu",
    2: "E_v_anti_mu",
    3: "E_v_e",
}
NEUTRINO_TIME_HISTOGRAMS = {
    1: "T_v_mu_H",
    2: "T_v_anti_mu_H",
    3: "T_v_e_H",
}


class HistSampler:
    """Draw scalar values uniformly within bins of a one-dimensional ROOT hist."""

    def __init__(self, hist):
        self.edges = np.asarray(hist.axes[0].edges(), dtype=np.float64)
        counts = np.clip(np.asarray(hist.values(), dtype=np.float64).ravel(), 0, None)
        if counts.sum() <= 0:
            raise ValueError("histogram has no positive entries")
        self.cdf = np.cumsum(counts) / counts.sum()

    def sample(self, rng: np.random.Generator) -> float:
        index = int(np.clip(np.searchsorted(self.cdf, rng.random()), 0, len(self.cdf) - 1))
        return float(rng.uniform(self.edges[index], self.edges[index + 1]))


class Hist3DSampler:
    """Draw one correlated (charge, PSD, width) tuple from a ROOT TH3."""

    def __init__(self, hist):
        self.edges = [np.asarray(axis.edges(), dtype=np.float64) for axis in hist.axes]
        values = np.clip(np.asarray(hist.values(), dtype=np.float64), 0, None)
        if values.sum() <= 0:
            raise ValueError("three-dimensional histogram has no positive entries")
        self.shape = values.shape
        self.probabilities = (values / values.sum()).ravel()

    def sample(self, rng: np.random.Generator) -> tuple[float, float, float]:
        flat_index = int(rng.choice(len(self.probabilities), p=self.probabilities))
        indices = np.unravel_index(flat_index, self.shape)
        return tuple(
            float(rng.uniform(edges[index], edges[index + 1]))
            for edges, index in zip(self.edges, indices)
        )


class TF1Sampler:
    """Sample a serialized ROOT TF1 using its saved lookup table."""

    def __init__(self, tf1_obj):
        saved = tf1_obj.member("fSave")
        if saved is not None and len(saved) > 2:
            values = np.asarray(saved[:-2], dtype=np.float64)
            x_low = float(saved[-2])
            x_high = float(saved[-1])
            self.x = np.linspace(x_low, x_high, len(values))
        else:
            x_low = float(tf1_obj.member("fXmin"))
            x_high = float(tf1_obj.member("fXmax"))
            self.x = np.linspace(x_low, x_high, 10_000)
            try:
                parameters = [
                    float(value)
                    for value in tf1_obj.member("fParams").member("fParameters")
                ]
            except Exception as exc:
                raise ValueError("TF1 has neither fSave nor readable parameters") from exc
            if len(parameters) >= 4:
                a1, tau1, a2, tau2 = parameters[:4]
                values = a1 * np.exp(-self.x / tau1) + a2 * np.exp(-self.x / tau2)
            elif len(parameters) >= 2:
                amplitude, tau = parameters[:2]
                values = amplitude * np.exp(-self.x / tau)
            else:
                raise ValueError("TF1 does not contain a supported exponential model")

        values = np.clip(values, 0, None)
        cumulative = np.cumsum(values)
        if cumulative.size == 0 or cumulative[-1] <= 0:
            raise ValueError("TF1 integrates to zero")
        self.cdf = cumulative / cumulative[-1]

    def sample(self, rng: np.random.Generator) -> float:
        return float(np.interp(rng.random(), self.cdf, self.x))


@dataclass(frozen=True)
class SignalDistributions:
    charge_psd_width: Hist3DSampler
    scintillation_time: TF1Sampler
    energy: dict[int, HistSampler]
    neutrino_time: dict[int, HistSampler]


def load_signal_distributions(directory: Path) -> SignalDistributions:
    try:
        import uproot
    except ModuleNotFoundError as exc:
        raise RuntimeError("uproot is required to read the ROOT inputs") from exc

    required = {
        "charge/PSD/width": directory / "QvsPSDvsWidth.root",
        "scintillation time": directory / "CsIScPro.root",
        "energy/time": directory / "Dis_E_T.root",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing signal-distribution files: " + ", ".join(missing))

    with uproot.open(required["charge/PSD/width"]) as root_file:
        charge_psd_width = Hist3DSampler(root_file["QvsPSDvsWidth_10"])
    with uproot.open(required["scintillation time"]) as root_file:
        scintillation_time = TF1Sampler(root_file["ScPro"])
    with uproot.open(required["energy/time"]) as root_file:
        energy = {
            signal_type: HistSampler(root_file[name])
            for signal_type, name in ENERGY_HISTOGRAMS.items()
        }
        neutrino_time = {
            signal_type: HistSampler(root_file[name])
            for signal_type, name in NEUTRINO_TIME_HISTOGRAMS.items()
        }

    return SignalDistributions(
        charge_psd_width=charge_psd_width,
        scintillation_time=scintillation_time,
        energy=energy,
        neutrino_time=neutrino_time,
    )


def load_background_event(
    root_path: Path,
    event_index: int | None,
    window_start_ns: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    try:
        import uproot
    except ModuleNotFoundError as exc:
        raise RuntimeError("uproot is required to read the background ROOT file") from exc

    if not root_path.is_file():
        raise FileNotFoundError(f"background ROOT file not found: {root_path}")
    with uproot.open(root_path) as root_file:
        tree = root_file["MCBkg"]
        count = int(tree.num_entries)
        if count == 0:
            raise ValueError(f"{root_path}: MCBkg tree is empty")
        if event_index is None:
            event_index = int(rng.integers(0, count))
        if not 0 <= event_index < count:
            raise IndexError(f"background event {event_index} is outside [0, {count})")

        def one(branch):
            return np.asarray(
                tree[branch].array(
                    entry_start=event_index,
                    entry_stop=event_index + 1,
                    library="ak",
                )[0]
            )

        charges = one("PeakQ").astype(np.float32)
        times = one("PeakStart").astype(np.int64)
        widths = one("PeakWidth").astype(np.int64)

    window_end_ns = window_start_ns + WAVEFORM_LEN
    mask = (times >= window_start_ns) & (times < window_end_ns)
    return (
        charges[mask],
        times[mask] - window_start_ns,
        widths[mask],
        event_index,
    )


def generate_signal_peaks(
    distributions: SignalDistributions,
    signal_type: int,
    signal_start_ns: int,
    rng: np.random.Generator,
    scintillation_time_scale: float,
    max_t_ns: int,
) -> tuple[list[float], list[int], list[int], float]:
    """Generate and merge signal peaks using the established CsI algorithm."""
    target_charge = distributions.energy[signal_type].sample(rng)
    if target_charge <= 0:
        raise ValueError(f"sampled nonpositive signal charge {target_charge}")

    charges: list[float] = []
    times: list[int] = []
    widths: list[int] = []
    accumulated = 0.0
    while accumulated < target_charge:
        charge, _psd, width = distributions.charge_psd_width.sample(rng)
        if charge <= 0:
            continue
        time_ns = int(
            round(distributions.scintillation_time.sample(rng) * scintillation_time_scale)
        )
        charges.append(charge)
        times.append(time_ns)
        widths.append(max(0, int(round(width))))
        accumulated += charge
        if len(charges) > 1_000_000:
            raise RuntimeError("signal peak generation did not converge")

    charges[-1] -= accumulated - target_charge
    order = np.argsort(times)
    charges = [charges[index] for index in order]
    times = [times[index] for index in order]
    widths = [widths[index] for index in order]

    index = 0
    while index < len(times) - 1:
        if times[index + 1] - times[index] <= widths[index]:
            charges[index] += charges[index + 1]
            widths[index] = times[index + 1] + widths[index + 1] - times[index]
            charges.pop(index + 1)
            times.pop(index + 1)
            widths.pop(index + 1)
        else:
            index += 1

    cutoff = max_t_ns - signal_start_ns
    keep = [index for index, time_ns in enumerate(times) if time_ns <= cutoff]
    return (
        [charges[index] for index in keep],
        [times[index] + signal_start_ns for index in keep],
        [widths[index] for index in keep],
        target_charge,
    )


def merge_background_and_signal(
    background_charges,
    background_times,
    background_widths,
    signal_charges,
    signal_times,
    signal_widths,
) -> tuple[list[float], list[int], list[int]]:
    """Merge overlapping background peaks into signal peaks as in v2/v4."""
    bq = list(background_charges)
    bt = list(background_times)
    bw = list(background_widths)
    sq = list(signal_charges)
    st = list(signal_times)
    sw = list(signal_widths)

    background_index = 0
    while background_index < len(bt):
        merged = False
        for signal_index in range(len(st)):
            if bt[background_index] >= st[signal_index] and (
                bt[background_index] - st[signal_index] <= sw[signal_index]
            ):
                sq[signal_index] += bq[background_index]
                sw[signal_index] = (
                    bt[background_index] + bw[background_index] - st[signal_index]
                )
                bq.pop(background_index)
                bt.pop(background_index)
                bw.pop(background_index)
                merged = True
                break
            if bt[background_index] < st[signal_index] and (
                st[signal_index] - bt[background_index] <= bw[background_index]
            ):
                sq[signal_index] += bq[background_index]
                sw[signal_index] = st[signal_index] + sw[signal_index] - bt[background_index]
                st[signal_index] = bt[background_index]
                bq.pop(background_index)
                bt.pop(background_index)
                bw.pop(background_index)
                merged = True
                break
        if not merged:
            background_index += 1

    charges = bq + sq
    times = bt + st
    widths = bw + sw
    order = np.argsort(times)
    return (
        [charges[index] for index in order],
        [times[index] for index in order],
        [widths[index] for index in order],
    )


def build_measurement_driven_waveform(
    charges,
    times_ns,
    baseline_library: np.ndarray,
    pulse_library: np.ndarray,
    rng: np.random.Generator,
    pulse_scale: float = 6.0,
    baseline_index: int | None = None,
    pre_samples: int = PRE_SAMPLES,
    post_samples: int = POST_SAMPLES,
) -> tuple[np.ndarray, dict]:
    """Render hit lists using a measured baseline and measured SPE templates."""
    baseline_library = np.asarray(baseline_library)
    pulse_library = np.asarray(pulse_library)
    pulse_length = pre_samples + 1 + post_samples
    if baseline_library.ndim != 2 or baseline_library.shape[0] == 0:
        raise ValueError("baseline library must be a nonempty 2-D array")
    if pulse_library.ndim != 2 or pulse_library.shape[1] != pulse_length:
        raise ValueError(
            f"pulse library must have shape (N, {pulse_length}), got {pulse_library.shape}"
        )
    if pulse_library.shape[0] == 0:
        raise ValueError("pulse library is empty")
    if not np.isfinite(pulse_scale) or pulse_scale <= 0:
        raise ValueError("pulse_scale must be finite and positive")

    if baseline_index is None:
        baseline_index = int(rng.integers(0, len(baseline_library)))
    if not 0 <= baseline_index < len(baseline_library):
        raise IndexError("baseline_index is outside the baseline library")
    baseline = np.asarray(baseline_library[baseline_index], dtype=np.float32)
    if len(baseline) >= WAVEFORM_LEN:
        waveform = baseline[:WAVEFORM_LEN].copy()
    else:
        repeats = -(-WAVEFORM_LEN // len(baseline))
        waveform = np.tile(baseline, repeats)[:WAVEFORM_LEN].astype(np.float32)

    pulse_minima = np.abs(pulse_library[:, pre_samples].astype(np.float64))
    if np.any(pulse_minima == 0):
        raise ValueError("pulse library contains a zero-amplitude template")
    templates = pulse_library.astype(np.float32) / pulse_minima[:, None]
    template_indices = []
    for charge, time_ns in zip(charges, times_ns):
        if not 0 <= time_ns < WAVEFORM_LEN:
            continue
        template_index = int(rng.integers(0, len(templates)))
        template_indices.append(template_index)
        template = templates[template_index]
        peak = int(round(float(time_ns)))
        start = peak - pre_samples
        stop = peak + post_samples + 1
        waveform_start = max(0, start)
        waveform_stop = min(WAVEFORM_LEN, stop)
        template_start = waveform_start - start
        template_stop = template_start + waveform_stop - waveform_start
        waveform[waveform_start:waveform_stop] += (
            float(charge) * pulse_scale * template[template_start:template_stop]
        )

    rounded = np.rint(waveform)
    clipped_samples = int(np.count_nonzero((rounded < -32_768) | (rounded > 32_767)))
    output = np.clip(rounded, -32_768, 32_767).astype(np.int16)
    return output, {
        "baseline_library_index": baseline_index,
        "pulse_template_indices": template_indices,
        "clipped_sample_count": clipped_samples,
    }


def write_outputs(prefix: Path, waveform: np.ndarray, metadata: dict) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(prefix.with_suffix(".npy"), waveform)
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_ns", "dt5751_adc_counts"])
        writer.writerows(enumerate(waveform))
    with prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--background-root",
        type=Path,
        default=Path(os.environ.get("CSI_SIG_BKG_ROOT", "MCBkg5000_10stats_0.root")),
    )
    parser.add_argument(
        "--distribution-dir",
        type=Path,
        default=Path(os.environ.get("CSI_SIGNAL_DIST_DIR", "PeakDis_Sig")),
    )
    parser.add_argument(
        "--baseline-library",
        type=Path,
        default=Path(os.environ.get("CSI_BASELINE_LIBRARY", "baseline_library.npy")),
    )
    parser.add_argument(
        "--pulse-library",
        type=Path,
        default=Path(os.environ.get("CSI_PULSE_LIBRARY", "pulse_library.npy")),
    )
    parser.add_argument("--output-prefix", type=Path, default=Path("simulated_event_raw"))
    parser.add_argument("--background-index", type=int)
    parser.add_argument("--window-start-ns", type=int, default=0)
    parser.add_argument(
        "--signal-type",
        choices=("random", "1", "2", "3"),
        default="random",
        help="1=nu_mu, 2=anti_nu_mu, 3=nu_e; default: random",
    )
    parser.add_argument(
        "--signal-offset-ns",
        type=float,
        default=2_000.0,
        help="Added to the sampled neutrino time, matching waveform_sig_v2.py",
    )
    parser.add_argument("--scintillation-time-scale", type=float, default=0.5)
    parser.add_argument("--min-signal-hits", type=int, default=5)
    parser.add_argument("--max-tries", type=int, default=1_000)
    parser.add_argument("--max-t-ns", type=int, default=DEFAULT_MAX_T_NS)
    parser.add_argument("--pulse-scale", type=float, default=6.0)
    parser.add_argument("--baseline-index", type=int)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_signal_hits < 1:
        raise SystemExit("--min-signal-hits must be at least 1")
    if args.max_tries < 1:
        raise SystemExit("--max-tries must be at least 1")
    if args.scintillation_time_scale <= 0:
        raise SystemExit("--scintillation-time-scale must be positive")

    rng = np.random.default_rng(args.seed)
    distributions = load_signal_distributions(args.distribution_dir)
    background_charges, background_times, background_widths, background_index = (
        load_background_event(
            args.background_root,
            args.background_index,
            args.window_start_ns,
            rng,
        )
    )

    signal_type = (
        int(rng.integers(1, 4)) if args.signal_type == "random" else int(args.signal_type)
    )
    for attempt in range(1, args.max_tries + 1):
        signal_start_ns = int(
            round(
                distributions.neutrino_time[signal_type].sample(rng)
                + args.signal_offset_ns
            )
        )
        signal_charges, signal_times, signal_widths, target_charge = generate_signal_peaks(
            distributions,
            signal_type,
            signal_start_ns,
            rng,
            args.scintillation_time_scale,
            args.max_t_ns,
        )
        signal_hits_in_window = sum(0 <= time < WAVEFORM_LEN for time in signal_times)
        if signal_hits_in_window >= args.min_signal_hits:
            break
    else:
        raise RuntimeError(
            f"could not generate {args.min_signal_hits} in-window signal hits "
            f"after {args.max_tries} attempts"
        )

    charges, times, widths = merge_background_and_signal(
        background_charges,
        background_times,
        background_widths,
        signal_charges,
        signal_times,
        signal_widths,
    )
    baseline_library = np.load(args.baseline_library, mmap_mode="r", allow_pickle=False)
    pulse_library = np.load(args.pulse_library, allow_pickle=False)
    waveform, rendering = build_measurement_driven_waveform(
        charges,
        times,
        baseline_library,
        pulse_library,
        rng,
        pulse_scale=args.pulse_scale,
        baseline_index=args.baseline_index,
    )

    metadata = {
        "format": "raw-single-channel-csi-simulated-event-v1",
        "output_npy": str(args.output_prefix.with_suffix(".npy")),
        "shape": [WAVEFORM_LEN],
        "dtype": "int16",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "sample_period_ns": 1.0,
        "duration_us": 10.0,
        "pre_fpga_processing": True,
        "background_root": str(args.background_root),
        "background_event_index": background_index,
        "background_window_start_ns": args.window_start_ns,
        "background_hit_count": len(background_times),
        "distribution_directory": str(args.distribution_dir),
        "baseline_library": str(args.baseline_library),
        "pulse_library": str(args.pulse_library),
        "signal_type": signal_type,
        "signal_name": SIGNAL_NAMES[signal_type],
        "signal_start_ns": signal_start_ns,
        "signal_target_charge_pe": target_charge,
        "signal_hit_count": len(signal_times),
        "signal_hits_in_window": signal_hits_in_window,
        "signal_peak_times_ns": signal_times,
        "signal_peak_charges_pe": signal_charges,
        "pulse_scale_dt5751_counts_per_pe": args.pulse_scale,
        "generation_attempts": attempt,
        "seed": args.seed,
        "rendering": rendering,
        "waveform_min": int(waveform.min()),
        "waveform_max": int(waveform.max()),
    }
    write_outputs(args.output_prefix, waveform, metadata)

    print(f"Wrote {args.output_prefix.with_suffix('.npy')}  shape={waveform.shape}")
    print(f"Wrote {args.output_prefix.with_suffix('.csv')}")
    print(f"Wrote {args.output_prefix.with_suffix('.json')}")
    print(
        f"Signal: {SIGNAL_NAMES[signal_type]}, start={signal_start_ns} ns, "
        f"in-window hits={signal_hits_in_window}, target charge={target_charge:.3f} PE"
    )
    print(f"Waveform range: {int(waveform.min())} to {int(waveform.max())} DT5751 counts")


if __name__ == "__main__":
    main()
