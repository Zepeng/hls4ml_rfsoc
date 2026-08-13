#!/usr/bin/env python3
"""Convert one-channel, 1 GS/s fake waveforms to RFSoC BDT features.

The measured CsI baseline and pulse libraries used by ``waveforms_bkg.py`` and
``waveforms_sig.py`` are sampled at 1 GS/s.  The RFSoC4x2 ADC is sampled at
614.4 MS/s and its BDT preprocessor averages the two samples in each RFDC word
before choosing 1,250 bin-center words from a 10 us window.

This module performs that conversion for the intended single-active-channel
configuration.  Its defaults use the nominal DT5751/RFSoC4x2 voltage mapping;
all calibration values remain configurable so measured values can replace the
nominal assumptions later.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import resample_poly

from prepare_rfsoc_ml_ready import (
    CAPTURE_SAMPLES,
    CHANNEL_COUNT,
    CHANNEL_NAMES,
    OUTPUT_DTYPE,
    SAMPLES_PER_WORD,
    SOURCE_BINS,
    SOURCE_START_WORD,
    SOURCE_WINDOW_WORDS,
    _divide_by_two_toward_zero,
)


MEASUREMENT_SAMPLE_RATE_HZ = 1_000_000_000
RFSOC_SAMPLE_RATE_HZ = 614_400_000
MEASUREMENT_SAMPLES = 10_000
RFSOC_WINDOW_SAMPLES = 2 * SOURCE_WINDOW_WORDS

# Nominal analog calibration used when no RFSoC captures are available.
#
# * DT5751: 10-bit conversion over an assumed 1.0 Vpp input range.
# * RFSoC4x2: approximately 92,700 signed, MSB-aligned RFSoC counts per volt
#   set by a generator configured for a 50-ohm load, with RFSoC DSA = 0 dB.
#
# The ratio is chosen so that converting a DT5751 count to generator volts is
# exactly 1 V / 1024 counts.  Balun/cable loss and ADC gain are not modeled.
NOMINAL_DT5751_FULL_SCALE_VPP = 1.0
NOMINAL_DT5751_CODE_COUNT = 1 << 10
NOMINAL_DT5751_VOLTS_PER_COUNT = (
    NOMINAL_DT5751_FULL_SCALE_VPP / NOMINAL_DT5751_CODE_COUNT
)
NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT = 92_700.0
NOMINAL_RFSOC_ADC_SCALE = (
    NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT
    * NOMINAL_DT5751_VOLTS_PER_COUNT
)

# 614.4 MHz / 1 GHz in lowest terms.
RESAMPLE_UP = 384
RESAMPLE_DOWN = 625

if MEASUREMENT_SAMPLES * RESAMPLE_UP // RESAMPLE_DOWN != RFSOC_WINDOW_SAMPLES:
    raise AssertionError("the 1 GS/s and RFSoC windows do not both span 10 us")


def relative_source_word_map() -> np.ndarray:
    """Return the RFDC-word index selected for each model bin in the window."""
    bins = np.arange(SOURCE_BINS, dtype=np.int64)
    return (
        ((2 * bins + 1) * SOURCE_WINDOW_WORDS) // (2 * SOURCE_BINS)
    ).astype(np.int32)


RELATIVE_SOURCE_WORD_MAP = relative_source_word_map()


def parse_trigger_phase_samples(spec: str) -> tuple[int, ...]:
    """Parse sub-word trigger phases such as ``all`` or ``0,1``.

    The current RFSoC build has two ADC samples in every RFDC word.  An
    asynchronous trigger therefore has two possible discrete alignments with
    the ADC sample stream.  Enumerating both alignments is deterministic data
    augmentation; it is not Gaussian timing smearing.
    """
    text = spec.strip().lower()
    if text == "all":
        return tuple(range(SAMPLES_PER_WORD))
    try:
        values = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(
            "trigger phases must be 'all' or comma-separated integer samples"
        ) from exc
    if not values:
        raise ValueError("at least one trigger phase is required")
    if len(set(values)) != len(values):
        raise ValueError(f"trigger phases must be unique, got {values}")
    if any(value < 0 or value >= SAMPLES_PER_WORD for value in values):
        raise ValueError(
            f"trigger phases must be in [0, {SAMPLES_PER_WORD - 1}], got {values}"
        )
    return values


def apply_trigger_phase(
    waveform: np.ndarray,
    trigger_phase_samples: int,
) -> np.ndarray:
    """Shift a synthetic ADC trace to one possible trigger-word alignment.

    A phase of ``p`` means the accepted RFDC window begins ``p`` ADC samples
    after the simulation's ideal trigger.  Samples shifted in at the far end
    are filled with the zero-centered baseline; this affects at most one sample
    for the current two-sample word.
    """
    waveform = np.asarray(waveform)
    if waveform.shape != (RFSOC_WINDOW_SAMPLES,):
        raise ValueError(
            f"waveform shape is {waveform.shape}, expected "
            f"({RFSOC_WINDOW_SAMPLES},)"
        )
    if not 0 <= trigger_phase_samples < SAMPLES_PER_WORD:
        raise ValueError(
            f"trigger_phase_samples must be in [0, {SAMPLES_PER_WORD - 1}], "
            f"got {trigger_phase_samples}"
        )
    if trigger_phase_samples == 0:
        return waveform.copy()
    shifted = np.zeros_like(waveform)
    shifted[:-trigger_phase_samples] = waveform[trigger_phase_samples:]
    return shifted


def resample_measurement_waveform(waveform: np.ndarray) -> np.ndarray:
    """Resample one 10 us waveform from 1 GS/s to 614.4 MS/s as floats."""
    waveform = np.asarray(waveform)
    if waveform.shape != (MEASUREMENT_SAMPLES,):
        raise ValueError(
            f"waveform shape is {waveform.shape}, expected ({MEASUREMENT_SAMPLES},)"
        )
    if waveform.dtype.kind not in "iuf":
        raise TypeError(f"waveform must contain numeric samples, got {waveform.dtype}")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("waveform contains NaN or infinity")

    # A polyphase anti-alias filter is needed because 1 GHz -> 614.4 MHz is a
    # true sample-rate conversion, not an integer-factor average.
    result = resample_poly(
        waveform.astype(np.float64, copy=False),
        RESAMPLE_UP,
        RESAMPLE_DOWN,
        window=("kaiser", 5.0),
        padtype="constant",
    )
    if result.shape != (RFSOC_WINDOW_SAMPLES,):
        raise AssertionError(
            f"resampler returned {result.shape}, expected ({RFSOC_WINDOW_SAMPLES},)"
        )
    return result


def quantize_rfsoc_adc(
    waveform: np.ndarray,
    *,
    adc_scale: float = NOMINAL_RFSOC_ADC_SCALE,
    adc_offset: float = 0.0,
    polarity: int = 1,
) -> np.ndarray:
    """Map a resampled DT5751 trace to signed 16-bit RFSoC ADC counts."""
    waveform = np.asarray(waveform)
    if waveform.shape != (RFSOC_WINDOW_SAMPLES,):
        raise ValueError(
            f"waveform shape is {waveform.shape}, expected "
            f"({RFSOC_WINDOW_SAMPLES},)"
        )
    if not np.isfinite(adc_scale) or adc_scale <= 0:
        raise ValueError(f"adc_scale must be finite and positive, got {adc_scale}")
    if not np.isfinite(adc_offset):
        raise ValueError(f"adc_offset must be finite, got {adc_offset}")
    if polarity not in (-1, 1):
        raise ValueError(f"polarity must be +1 or -1, got {polarity}")

    converted = polarity * float(adc_scale) * waveform + float(adc_offset)
    return np.clip(np.rint(converted), -32_768, 32_767).astype(np.int16)


def single_channel_adc_to_bdt_features(adc_samples: np.ndarray) -> np.ndarray:
    """Apply the FPGA pair-average and 1,250-bin map to one ADC channel."""
    adc_samples = np.asarray(adc_samples)
    if adc_samples.shape != (RFSOC_WINDOW_SAMPLES,):
        raise ValueError(
            f"ADC shape is {adc_samples.shape}, expected ({RFSOC_WINDOW_SAMPLES},)"
        )
    if adc_samples.dtype.kind != "i":
        raise TypeError(f"ADC samples must be signed integers, got {adc_samples.dtype}")
    minimum = int(adc_samples.min())
    maximum = int(adc_samples.max())
    if minimum < -32_768 or maximum > 32_767:
        raise ValueError(
            f"ADC values [{minimum}, {maximum}] do not fit signed 16-bit data"
        )

    word_lanes = adc_samples.reshape(SOURCE_WINDOW_WORDS, 2)
    selected = word_lanes[RELATIVE_SOURCE_WORD_MAP].astype(np.int32)
    pair_sums = selected.sum(axis=1, dtype=np.int64)
    return _divide_by_two_toward_zero(pair_sums).astype(OUTPUT_DTYPE)


def single_channel_waveform_to_bdt_features(
    waveform: np.ndarray,
    *,
    adc_scale: float = NOMINAL_RFSOC_ADC_SCALE,
    adc_offset: float = 0.0,
    polarity: int = 1,
    trigger_phase_samples: int = 0,
) -> np.ndarray:
    """Convert a 10,000-sample measured/fake trace to 1,250 BDT inputs."""
    resampled = resample_measurement_waveform(waveform)
    resampled = apply_trigger_phase(resampled, trigger_phase_samples)
    adc = quantize_rfsoc_adc(
        resampled,
        adc_scale=adc_scale,
        adc_offset=adc_offset,
        polarity=polarity,
    )
    return single_channel_adc_to_bdt_features(adc)


def embed_single_channel_capture(
    adc_samples: np.ndarray,
    *,
    channel: int = 0,
) -> np.ndarray:
    """Embed a 10 us ADC window in a native capture for equivalence testing.

    Channel 0 is ADC_D, followed by ADC_C, ADC_B, and ADC_A.  Samples outside
    the BDT window and all inactive channels are zero.
    """
    adc_samples = np.asarray(adc_samples)
    if adc_samples.shape != (RFSOC_WINDOW_SAMPLES,):
        raise ValueError(
            f"ADC shape is {adc_samples.shape}, expected ({RFSOC_WINDOW_SAMPLES},)"
        )
    if not 0 <= channel < CHANNEL_COUNT:
        raise ValueError(f"channel must be in [0, {CHANNEL_COUNT - 1}], got {channel}")

    capture = np.zeros((CAPTURE_SAMPLES, CHANNEL_COUNT), dtype=np.int16)
    start = 2 * SOURCE_START_WORD
    capture[start : start + RFSOC_WINDOW_SAMPLES, channel] = adc_samples
    return capture


def write_preprocessing_metadata(
    output_file: str | Path,
    *,
    adc_scale: float,
    adc_offset: float,
    polarity: int,
    active_channel: str,
    trigger_phase_samples: tuple[int, ...] = (0,),
    extra_metadata: dict | None = None,
) -> Path:
    """Write a JSON sidecar that makes the fake-data calibration reproducible."""
    if active_channel not in CHANNEL_NAMES:
        raise ValueError(
            f"active_channel must be one of {CHANNEL_NAMES}, got {active_channel!r}"
        )
    phases = tuple(int(value) for value in trigger_phase_samples)
    if not phases or any(value < 0 or value >= SAMPLES_PER_WORD for value in phases):
        raise ValueError(
            f"trigger_phase_samples must be within one {SAMPLES_PER_WORD}-sample word"
        )
    metadata = {
        "format": "single-channel-rfsoc4x2-bdt-features-v1",
        "output_file": str(output_file),
        "output_shape": ["N", SOURCE_BINS],
        "output_dtype": "int16",
        "active_channel": active_channel,
        "inactive_channel_assumption": "zero contribution",
        "measurement_sample_rate_hz": MEASUREMENT_SAMPLE_RATE_HZ,
        "measurement_samples": MEASUREMENT_SAMPLES,
        "rfsoc_sample_rate_hz": RFSOC_SAMPLE_RATE_HZ,
        "rfsoc_window_samples": RFSOC_WINDOW_SAMPLES,
        "rfdc_samples_per_word": SAMPLES_PER_WORD,
        "trigger_phase_samples": list(phases),
        "trigger_phase_ns": [
            value / RFSOC_SAMPLE_RATE_HZ * 1.0e9 for value in phases
        ],
        "trigger_uncertainty_model": (
            "enumerate every configured sub-word ADC-sample alignment"
        ),
        "resample_poly_up": RESAMPLE_UP,
        "resample_poly_down": RESAMPLE_DOWN,
        "resample_window": ["kaiser", 5.0],
        "resample_padtype": "constant",
        "scipy_version": scipy.__version__,
        "adc_scale_rfsoc_counts_per_dt5751_count": float(adc_scale),
        "adc_offset_rfsoc_counts": float(adc_offset),
        "polarity": int(polarity),
        "adc_rounding": "nearest integer with numpy.rint",
        "adc_clip": [-32_768, 32_767],
        "samples_per_rfdc_word": 2,
        "pair_average_rounding": "integer truncation toward zero",
        "source_window_words": SOURCE_WINDOW_WORDS,
        "model_bins": SOURCE_BINS,
        "source_word_map": "floor((2*i+1)*3072/(2*1250))",
    }
    if extra_metadata:
        metadata["waveform_generation"] = extra_metadata
    sidecar = Path(output_file).with_suffix(".json")
    with sidecar.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return sidecar
