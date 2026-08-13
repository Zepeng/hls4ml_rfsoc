#!/usr/bin/env python3
"""Build BDT training splits from native RFSoC4x2 ADC captures.

The RFSoC acquisition kernel does not evaluate the BDT on a single-channel,
10,000-sample DT5751 waveform.  For every accepted PPS capture it:

1. stores 16,384 signed samples from each of four ADC channels;
2. forms the signed four-channel sum for both samples in each 32-bit RFDC word;
3. averages those two sums with integer truncation toward zero;
4. maps a 3,072-word (10 us) window beginning at the PPS word to 1,250 model
   bins by selecting the word nearest each bin center; and
5. applies one scalar z-score before evaluating the selected BDT features.

This script reproduces steps 1--4 exactly and computes the step-5 statistics
from the training split only.  Input files should be unmodified files saved by
``receive_wave_stream.py --save-npy`` with shape ``(16384, 4)`` and channel
order ``ADC_D, ADC_C, ADC_B, ADC_A``.  Stacked ``(N, 16384, 4)`` NumPy files
and the host's four-column text files are also accepted.

Example:

    python prepare_rfsoc_ml_ready.py \
        --background /data/csi/background \
        --signal /data/csi/signal \
        --out-dir ml_ready_rfsoc
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


# These constants mirror rfsoc4x2/src/vitis_adc_platform/{
# adc_stream_config.h,dummy_kernel.cpp,bdt_feature_indices.h}.
CHANNEL_NAMES = ("ADC_D", "ADC_C", "ADC_B", "ADC_A")
CHANNEL_COUNT = 4
SAMPLES_PER_WORD = 2
CAPTURE_SAMPLES = 16_384
CAPTURE_WORDS = CAPTURE_SAMPLES // SAMPLES_PER_WORD
PRETRIGGER_WORDS = CAPTURE_WORDS // 5
SOURCE_START_WORD = PRETRIGGER_WORDS
SOURCE_WINDOW_WORDS = 3_072
SOURCE_BINS = 1_250
OUTPUT_DTYPE = np.int32


@dataclass(frozen=True)
class CaptureRef:
    path: Path
    label: int
    frame_index: int | None = None

    @property
    def identifier(self) -> str:
        if self.frame_index is None:
            return str(self.path)
        return f"{self.path}#{self.frame_index}"


def bdt_source_word_map() -> np.ndarray:
    """Return the capture-word address used for every one of 1,250 bins."""
    indices = np.arange(SOURCE_BINS, dtype=np.int64)
    words = SOURCE_START_WORD + (
        ((2 * indices + 1) * SOURCE_WINDOW_WORDS) // (2 * SOURCE_BINS)
    )
    if words[0] < SOURCE_START_WORD:
        raise AssertionError("source-word map starts before the PPS word")
    if words[-1] >= SOURCE_START_WORD + SOURCE_WINDOW_WORDS:
        raise AssertionError("source-word map extends past the 10 us window")
    return words.astype(np.int32)


SOURCE_WORD_MAP = bdt_source_word_map()


def _divide_by_two_toward_zero(values: np.ndarray) -> np.ndarray:
    """Match average_toward_zero() in the HLS acquisition kernel."""
    values = np.asarray(values, dtype=np.int64)
    return np.where(values < 0, -((-values) // 2), values // 2)


def fpga_bdt_features(capture: np.ndarray) -> np.ndarray:
    """Convert one native four-channel capture to 1,250 raw BDT features."""
    capture = np.asarray(capture)
    expected = (CAPTURE_SAMPLES, CHANNEL_COUNT)
    if capture.shape != expected:
        hint = ""
        if capture.shape == (CAPTURE_WORDS, CHANNEL_COUNT):
            hint = " (the capture appears to have been saved with --word-lane)"
        elif capture.shape == (CHANNEL_COUNT, CAPTURE_SAMPLES):
            hint = " (the capture is transposed; expected samples x channels)"
        raise ValueError(f"capture shape is {capture.shape}, expected {expected}{hint}")
    if capture.dtype.kind != "i":
        raise TypeError(
            f"capture dtype must be signed integer ADC counts, got {capture.dtype}"
        )

    minimum = int(capture.min())
    maximum = int(capture.max())
    if minimum < -32_768 or maximum > 32_767:
        raise ValueError(
            f"capture values [{minimum}, {maximum}] do not fit signed 16-bit ADC data"
        )

    # Shape: RFDC word, time lane within word, ADC channel.  The HLS accumulator
    # sums all four channels for each lane, then divides the two-lane total by 2.
    word_lanes = capture.reshape(CAPTURE_WORDS, SAMPLES_PER_WORD, CHANNEL_COUNT)
    selected = word_lanes[SOURCE_WORD_MAP]
    accumulators = selected.astype(np.int32).sum(axis=(1, 2), dtype=np.int64)
    return _divide_by_two_toward_zero(accumulators).astype(OUTPUT_DTYPE)


def _capture_refs_from_file(path: Path, label: int) -> list[CaptureRef]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [CaptureRef(path=path, label=label)]
    if suffix != ".npy":
        raise ValueError(f"unsupported capture file type: {path}")

    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim == 2:
        return [CaptureRef(path=path, label=label)]
    if array.ndim == 3:
        return [
            CaptureRef(path=path, label=label, frame_index=index)
            for index in range(array.shape[0])
        ]
    raise ValueError(
        f"{path}: expected a 2-D capture or 3-D capture stack, got shape {array.shape}"
    )


def _expand_source(source: str) -> list[Path]:
    expanded = os.path.expandvars(os.path.expanduser(source))
    path = Path(expanded)
    if path.is_dir():
        files = sorted(path.glob("wave_*.npy")) + sorted(path.glob("wave_*.txt"))
        if not files:
            files = sorted(path.glob("*.npy")) + sorted(path.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"no .npy or .txt captures found in {path}")
        return [item.resolve() for item in files]
    if path.is_file():
        return [path.resolve()]

    matches = sorted(Path(item).resolve() for item in glob.glob(expanded))
    matches = [item for item in matches if item.is_file()]
    if not matches:
        raise FileNotFoundError(f"capture source did not match any files: {source}")
    return matches


def refs_from_sources(sources: Iterable[str], label: int) -> list[CaptureRef]:
    refs: list[CaptureRef] = []
    for source in sources:
        for path in _expand_source(source):
            refs.extend(_capture_refs_from_file(path, label))
    return refs


def refs_from_manifest(path: Path) -> list[CaptureRef]:
    """Read CSV columns path,label and optional frame_index."""
    refs: list[CaptureRef] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"path", "label"}.issubset(reader.fieldnames):
            raise ValueError("manifest must contain path and label columns")
        for line_number, row in enumerate(reader, start=2):
            try:
                label = int(row["label"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"manifest line {line_number}: invalid label") from exc
            if label not in (0, 1):
                raise ValueError(
                    f"manifest line {line_number}: label must be 0 or 1, got {label}"
                )

            raw_path = Path(os.path.expandvars(os.path.expanduser(row["path"])))
            if not raw_path.is_absolute():
                raw_path = path.parent / raw_path
            raw_path = raw_path.resolve()
            if not raw_path.is_file():
                raise FileNotFoundError(
                    f"manifest line {line_number}: capture not found: {raw_path}"
                )

            raw_index = (row.get("frame_index") or "").strip()
            if raw_index:
                refs.append(
                    CaptureRef(raw_path, label, frame_index=int(raw_index))
                )
            else:
                refs.extend(_capture_refs_from_file(raw_path, label))
    return refs


def _load_capture(ref: CaptureRef) -> np.ndarray:
    if ref.path.suffix.lower() == ".txt":
        if ref.frame_index is not None:
            raise ValueError(f"text capture cannot have a frame index: {ref.identifier}")
        return np.loadtxt(ref.path, dtype=np.int64, ndmin=2)

    array = np.load(ref.path, mmap_mode="r", allow_pickle=False)
    if ref.frame_index is None:
        if array.ndim != 2:
            raise ValueError(
                f"{ref.path}: frame_index is required for stacked shape {array.shape}"
            )
        return array
    if array.ndim != 3:
        raise ValueError(f"{ref.path}: frame_index used with non-stacked shape {array.shape}")
    if not 0 <= ref.frame_index < array.shape[0]:
        raise IndexError(f"frame index out of range: {ref.identifier}")
    return array[ref.frame_index]


def _class_split_counts(count: int, val_frac: float, test_frac: float) -> tuple[int, int, int]:
    required = 1 + int(val_frac > 0) + int(test_frac > 0)
    if count < required:
        raise ValueError(
            f"each class needs at least {required} captures for these split fractions; "
            f"one class has only {count}"
        )

    n_val = max(1, int(round(count * val_frac))) if val_frac > 0 else 0
    n_test = max(1, int(round(count * test_frac))) if test_frac > 0 else 0
    while count - n_val - n_test < 1:
        if n_val >= n_test and n_val > int(val_frac > 0):
            n_val -= 1
        elif n_test > int(test_frac > 0):
            n_test -= 1
        else:
            raise ValueError(f"cannot split a class containing {count} captures")
    return count - n_val - n_test, n_val, n_test


def stratified_split(
    refs: Sequence[CaptureRef], val_frac: float, test_frac: float, seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    split_lists: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    labels = np.fromiter((ref.label for ref in refs), dtype=np.int8, count=len(refs))
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        n_train, n_val, n_test = _class_split_counts(
            len(indices), val_frac, test_frac
        )
        split_lists["train"].extend(indices[:n_train].tolist())
        split_lists["val"].extend(indices[n_train:n_train + n_val].tolist())
        split_lists["test"].extend(
            indices[n_train + n_val:n_train + n_val + n_test].tolist()
        )

    result: dict[str, np.ndarray] = {}
    for name, values in split_lists.items():
        indices = np.asarray(values, dtype=np.int64)
        rng.shuffle(indices)
        result[name] = indices
    return result


class RunningStats:
    """Stable scalar mean/variance over batches of feature values."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, values: np.ndarray) -> None:
        batch = np.asarray(values, dtype=np.float64).reshape(-1)
        batch_count = batch.size
        if batch_count == 0:
            return
        batch_mean = float(batch.mean())
        batch_m2 = float(np.square(batch - batch_mean).sum())
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.m2 += batch_m2 + delta * delta * self.count * batch_count / total
        self.mean += delta * batch_count / total
        self.count = total

    def result(self) -> tuple[float, float]:
        if self.count == 0:
            raise ValueError("cannot compute normalization from an empty training split")
        return self.mean, float(np.sqrt(self.m2 / self.count))


def _write_source_manifest(path: Path, refs: Sequence[CaptureRef], indices: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row", "label", "path", "frame_index"))
        for row_number, ref_index in enumerate(indices):
            ref = refs[int(ref_index)]
            writer.writerow(
                (
                    row_number,
                    ref.label,
                    str(ref.path),
                    "" if ref.frame_index is None else ref.frame_index,
                )
            )


def write_split(
    name: str,
    refs: Sequence[CaptureRef],
    indices: np.ndarray,
    out_dir: Path,
    stats: RunningStats | None = None,
) -> None:
    output = np.lib.format.open_memmap(
        out_dir / f"X_{name}.npy",
        mode="w+",
        dtype=OUTPUT_DTYPE,
        shape=(len(indices), SOURCE_BINS),
    )
    labels = np.empty(len(indices), dtype=np.int8)

    for row_number, ref_index in enumerate(indices):
        ref = refs[int(ref_index)]
        features = fpga_bdt_features(_load_capture(ref))
        output[row_number] = features
        labels[row_number] = ref.label
        if stats is not None:
            stats.update(features)
        if (row_number + 1) % 100 == 0 or row_number + 1 == len(indices):
            print(f"    {row_number + 1:>7,} / {len(indices):,}", end="\r", flush=True)

    output.flush()
    del output
    np.save(out_dir / f"y_{name}.npy", labels)
    _write_source_manifest(out_dir / f"sources_{name}.csv", refs, indices)
    print(
        f"    {len(indices):>7,} captures, signal={int(labels.sum()):,} "
        f"({100.0 * labels.mean():.1f}%)"
    )


def _check_duplicate_refs(refs: Sequence[CaptureRef]) -> None:
    seen: set[tuple[Path, int | None]] = set()
    for ref in refs:
        key = (ref.path, ref.frame_index)
        if key in seen:
            raise ValueError(f"capture listed more than once: {ref.identifier}")
        seen.add(key)


def _target_paths(out_dir: Path) -> list[Path]:
    names = [
        *(f"X_{name}.npy" for name in ("train", "val", "test")),
        *(f"y_{name}.npy" for name in ("train", "val", "test")),
        *(f"sources_{name}.csv" for name in ("train", "val", "test")),
        "norm_stats.npy",
        "source_word_map.npy",
        "rfsoc_preprocessing.json",
    ]
    return [out_dir / name for name in names]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FPGA-matched BDT NumPy splits from RFSoC4x2 captures"
    )
    parser.add_argument(
        "--background",
        nargs="+",
        action="extend",
        default=[],
        metavar="SOURCE",
        help="Background capture file, directory, or quoted glob; label=0",
    )
    parser.add_argument(
        "--signal",
        nargs="+",
        action="extend",
        default=[],
        metavar="SOURCE",
        help="Signal capture file, directory, or quoted glob; label=1",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional CSV with path,label and optional frame_index columns",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("ml_ready_rfsoc"))
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing generated files in --out-dir",
    )
    args = parser.parse_args()

    if not args.background and not args.signal and args.manifest is None:
        parser.error("provide --background/--signal sources or --manifest")
    if not 0.0 < args.val_frac < 1.0:
        parser.error("--val-frac must be between 0 and 1")
    if not 0.0 < args.test_frac < 1.0:
        parser.error("--test-frac must be between 0 and 1")
    if args.val_frac + args.test_frac >= 1.0:
        parser.error("--val-frac + --test-frac must be less than 1")
    return args


def main() -> int:
    args = parse_args()
    refs = refs_from_sources(args.background, label=0)
    refs.extend(refs_from_sources(args.signal, label=1))
    if args.manifest is not None:
        refs.extend(refs_from_manifest(args.manifest.resolve()))
    _check_duplicate_refs(refs)

    class_counts = {label: sum(ref.label == label for ref in refs) for label in (0, 1)}
    if not class_counts[0] or not class_counts[1]:
        raise ValueError(
            "both classes are required: provide background label 0 and signal label 1"
        )

    out_dir = args.out_dir.resolve()
    targets = _target_paths(out_dir)
    existing = [path for path in targets if path.exists()]
    if existing and not args.overwrite:
        names = ", ".join(path.name for path in existing[:5])
        raise FileExistsError(
            f"generated files already exist in {out_dir}: {names}; use --overwrite"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for path in existing:
            path.unlink()

    print("RFSoC4x2 FPGA-matched preprocessing")
    print(f"  Captures   : {len(refs):,} (background={class_counts[0]:,}, signal={class_counts[1]:,})")
    print(f"  Input      : ({CAPTURE_SAMPLES}, {CHANNEL_COUNT}) signed int16, {', '.join(CHANNEL_NAMES)}")
    print(f"  PPS word   : {SOURCE_START_WORD} (full-rate samples {2 * SOURCE_START_WORD}:{2 * SOURCE_START_WORD + 2})")
    print(f"  BDT window : {SOURCE_WINDOW_WORDS} words = {2 * SOURCE_WINDOW_WORDS} samples = 10 us")
    print(f"  Features   : {SOURCE_BINS} int32 four-channel pair averages")
    print(f"  Output     : {out_dir}")

    split_indices = stratified_split(refs, args.val_frac, args.test_frac, args.seed)
    stats = RunningStats()
    print("\nWriting train split ...")
    write_split("train", refs, split_indices["train"], out_dir, stats=stats)
    print("Writing validation split ...")
    write_split("val", refs, split_indices["val"], out_dir)
    print("Writing test split ...")
    write_split("test", refs, split_indices["test"], out_dir)

    mean, sigma = stats.result()
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"training data has invalid global sigma: {sigma}")
    np.save(out_dir / "norm_stats.npy", np.asarray([mean, sigma], dtype=np.float32))
    np.save(out_dir / "source_word_map.npy", SOURCE_WORD_MAP)

    metadata = {
        "format_version": 1,
        "input": {
            "shape": [CAPTURE_SAMPLES, CHANNEL_COUNT],
            "dtype": "signed int16",
            "channel_order": list(CHANNEL_NAMES),
            "sample_rate_hz": 614_400_000,
            "samples_per_word": SAMPLES_PER_WORD,
        },
        "preprocessing": {
            "operation": "truncate_toward_zero(mean(pair(sum(four_channels))))",
            "capture_words": CAPTURE_WORDS,
            "pps_word": SOURCE_START_WORD,
            "source_window_words": SOURCE_WINDOW_WORDS,
            "source_bins": SOURCE_BINS,
            "source_map": "center word of each model bin",
            "output_dtype": "int32",
        },
        "splits": {
            name: {
                "rows": int(len(indices)),
                "background": int(sum(refs[int(index)].label == 0 for index in indices)),
                "signal": int(sum(refs[int(index)].label == 1 for index in indices)),
            }
            for name, indices in split_indices.items()
        },
        "normalization": {
            "scope": "all scalar feature values in training split only",
            "mean": mean,
            "sigma": sigma,
        },
        "seed": args.seed,
    }
    (out_dir / "rfsoc_preprocessing.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nSaved FPGA-matched dataset to {out_dir}")
    print(f"  norm_stats.npy: mean={mean:.9g}, sigma={sigma:.9g}")
    print("  Use the same norm_stats.npy when regenerating bdt_norm_config.h.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
