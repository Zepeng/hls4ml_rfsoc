"""Prepare train/validation/test splits from precomputed BDT features.

The default inputs are the measurement-driven fake waveforms converted by
``waveforms_bkg.py`` and ``waveforms_sig.py`` to the single-channel RFSoC4x2
BDT representation.  This script only splits already-preprocessed rows and
computes training-only normalization; it does not resample waveforms itself.

Memory strategy: only index arrays and small chunks are held in RAM.
Both input files are opened as read-only memmaps; each output split is
written directly to a memmap on disk — no full array concatenation.

Inputs  : waveforms_bkg_rfsoc.npy  (N_bkg, 1250) int16, label=0
          waveforms_sig_rfsoc.npy  (N_sig, 1250) int16
          labels_sig_rfsoc.npy     (N_sig,)      int8
          groups_bkg_rfsoc.npy     source-event ID for each background row
          groups_sig_rfsoc.npy     source-event ID for each signal-file row

Outputs : ml_ready_rfsoc_fake/
            X_train.npy   (N_train, 1250) int16
            X_val.npy     (N_val,   1250) int16
            X_test.npy    (N_test,  1250) int16
            y_train.npy   (N_train,)      int8
            y_val.npy     (N_val,)        int8
            y_test.npy    (N_test,)       int8
            groups_train.npy, groups_val.npy, groups_test.npy
            norm_stats.npy (2,)           float32  [mu, sigma]
            dataset_preprocessing.json    inputs, calibration metadata, split
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────
BKG_FILE    = "waveforms_bkg_rfsoc.npy"
SIG_FILE    = "waveforms_sig_rfsoc.npy"
LABEL_FILE  = "labels_sig_rfsoc.npy"
BKG_GROUP_FILE = "groups_bkg_rfsoc.npy"
SIG_GROUP_FILE = "groups_sig_rfsoc.npy"
OUT_DIR     = "ml_ready_rfsoc_fake"
VAL_FRAC    = 0.15
TEST_FRAC   = 0.15
SEED        = 42
CHUNK       = 2_000   # rows per write chunk


def _read_feature_sidecar(feature_file):
    sidecar = Path(feature_file).with_suffix(".json")
    if not sidecar.is_file():
        return None
    with sidecar.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_preprocessing_compatibility(background, signal):
    """Reject a mixture of feature files made with different ADC/timing paths."""
    if background is None and signal is None:
        return
    if background is None or signal is None:
        raise ValueError(
            "background and signal feature sidecars must either both exist or both be absent"
        )
    keys = (
        "measurement_sample_rate_hz",
        "rfsoc_sample_rate_hz",
        "rfdc_samples_per_word",
        "resample_poly_up",
        "resample_poly_down",
        "adc_scale_rfsoc_counts_per_dt5751_count",
        "adc_offset_rfsoc_counts",
        "polarity",
        "trigger_phase_samples",
        "source_window_words",
        "model_bins",
        "source_word_map",
    )
    mismatches = [
        key for key in keys if background.get(key) != signal.get(key)
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: bkg={background.get(key)!r}, sig={signal.get(key)!r}"
            for key in mismatches
        )
        raise ValueError(f"background/signal preprocessing mismatch: {details}")


def stratified_group_split_indices(labels, groups, val_frac, test_frac, seed):
    """Split complete source-event groups independently within each class."""
    labels = np.asarray(labels, dtype=np.int8)
    groups = np.asarray(groups, dtype=np.int64)
    if labels.shape != groups.shape or labels.ndim != 1:
        raise ValueError("labels and groups must be one-dimensional with equal length")
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError("val/test fractions must be nonnegative and sum to less than 1")

    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    sorted_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1]
    group_min_labels = np.minimum.reduceat(sorted_labels, starts)
    group_max_labels = np.maximum.reduceat(sorted_labels, starts)
    mixed = np.flatnonzero(group_min_labels != group_max_labels)
    if len(mixed):
        bad_group = int(sorted_groups[starts[mixed[0]]])
        raise ValueError(f"source group {bad_group} contains multiple labels")

    rng = np.random.default_rng(seed)
    split_parts = {"train": [], "val": [], "test": []}
    for label in np.unique(labels):
        class_rows = np.flatnonzero(labels == label)
        class_groups = np.unique(groups[class_rows])

        required = 1 + int(val_frac > 0) + int(test_frac > 0)
        if len(class_groups) < required:
            raise ValueError(
                f"class {int(label)} needs at least {required} source groups; "
                f"found {len(class_groups)}"
            )
        rng.shuffle(class_groups)
        n_val = max(1, int(round(len(class_groups) * val_frac))) if val_frac else 0
        n_test = max(1, int(round(len(class_groups) * test_frac))) if test_frac else 0
        while len(class_groups) - n_val - n_test < 1:
            if n_val >= n_test and n_val > int(val_frac > 0):
                n_val -= 1
            elif n_test > int(test_frac > 0):
                n_test -= 1
            else:
                raise ValueError(f"not enough source groups for class {int(label)}")

        test_groups = class_groups[:n_test]
        val_groups = class_groups[n_test : n_test + n_val]
        train_groups = class_groups[n_test + n_val :]
        for name, selected_groups in (
            ("train", train_groups),
            ("val", val_groups),
            ("test", test_groups),
        ):
            split_parts[name].append(
                class_rows[np.isin(groups[class_rows], selected_groups)]
            )

    result = []
    for name in ("train", "val", "test"):
        indices = np.concatenate(split_parts[name]).astype(np.int64, copy=False)
        rng.shuffle(indices)
        result.append(indices)
    return tuple(result)


def write_split(X_bkg, X_sig, indices, n_bkg, out_path, chunk=CHUNK):
    """Write one split to a new memmap, reading source memmaps in chunks."""
    n      = len(indices)
    wf_len = X_bkg.shape[1]
    out    = np.lib.format.open_memmap(out_path, mode="w+",
                                       dtype=np.int16, shape=(n, wf_len))

    bkg_mask = indices < n_bkg
    bkg_orig = indices[ bkg_mask]           # indices into X_bkg
    sig_orig = indices[~bkg_mask] - n_bkg  # indices into X_sig
    bkg_dst  = np.where( bkg_mask)[0]
    sig_dst  = np.where(~bkg_mask)[0]

    for i in range(0, len(bkg_orig), chunk):
        s, d = bkg_orig[i:i+chunk], bkg_dst[i:i+chunk]
        out[d] = X_bkg[s]

    for i in range(0, len(sig_orig), chunk):
        s, d = sig_orig[i:i+chunk], sig_dst[i:i+chunk]
        out[d] = X_sig[s]

    del out


def compute_norm_stats(X_bkg, X_sig, train_indices, n_bkg, chunk=CHUNK):
    """Welford online mean/variance over training rows, reading in chunks."""
    count, mean, M2 = 0, 0.0, 0.0

    bkg_mask = train_indices < n_bkg
    bkg_orig = train_indices[ bkg_mask]
    sig_orig = train_indices[~bkg_mask] - n_bkg

    for src, mask_orig in [(X_bkg, bkg_orig), (X_sig, sig_orig)]:
        for i in range(0, len(mask_orig), chunk):
            rows = src[mask_orig[i:i+chunk]].astype(np.float64).ravel()
            for x in rows:
                count += 1
                delta  = x - mean
                mean  += delta / count
                M2    += delta * (x - mean)

    variance = M2 / count if count > 1 else 0.0
    return float(mean), float(np.sqrt(variance))


def main(
    bkg_file,
    sig_file,
    label_file,
    bkg_group_file,
    sig_group_file,
    out_dir,
    val_frac,
    test_frac,
    seed,
):
    os.makedirs(out_dir, exist_ok=True)

    # ── Open inputs as memmaps ─────────────────────────────────────────────────
    print("Opening files …")
    X_bkg = np.load(bkg_file, mmap_mode="r")
    X_sig = np.load(sig_file, mmap_mode="r")
    y_sig = np.load(label_file).astype(np.int8)
    y_bkg = np.zeros(len(X_bkg), dtype=np.int8)

    background_preprocessing = _read_feature_sidecar(bkg_file)
    signal_preprocessing = _read_feature_sidecar(sig_file)
    validate_preprocessing_compatibility(
        background_preprocessing, signal_preprocessing
    )

    if X_bkg.ndim != 2 or X_bkg.shape[1] != 1_250:
        raise ValueError(f"background features must have shape (N, 1250), got {X_bkg.shape}")
    if X_sig.ndim != 2 or X_sig.shape[1] != 1_250:
        raise ValueError(f"signal features must have shape (N, 1250), got {X_sig.shape}")
    if X_bkg.dtype.kind != "i" or X_sig.dtype.kind != "i":
        raise TypeError("feature arrays must contain signed integer ADC values")
    if y_sig.shape != (len(X_sig),):
        raise ValueError(
            f"signal labels have shape {y_sig.shape}, expected ({len(X_sig)},)"
        )
    if not np.all(np.isin(y_sig, (0, 1))):
        raise ValueError("signal labels must contain only 0 and 1")
    if len(X_bkg) == 0 or len(X_sig) == 0:
        raise ValueError("background and signal feature files must both be nonempty")

    raw_bkg_groups = np.load(bkg_group_file)
    raw_sig_groups = np.load(sig_group_file)
    if raw_bkg_groups.shape != (len(X_bkg),):
        raise ValueError(
            f"background groups have shape {raw_bkg_groups.shape}, "
            f"expected ({len(X_bkg)},)"
        )
    if raw_sig_groups.shape != (len(X_sig),):
        raise ValueError(
            f"signal groups have shape {raw_sig_groups.shape}, expected ({len(X_sig)},)"
        )

    # Remap the two source files into one collision-free group namespace.
    _, bkg_groups = np.unique(raw_bkg_groups, return_inverse=True)
    _, sig_groups = np.unique(raw_sig_groups, return_inverse=True)
    sig_groups = sig_groups + int(bkg_groups.max()) + 1
    groups_all = np.concatenate([bkg_groups, sig_groups]).astype(np.int64)

    n_bkg, n_sig = len(X_bkg), len(X_sig)
    n_total = n_bkg + n_sig
    print(f"  Background : {X_bkg.shape}  dtype={X_bkg.dtype}")
    print(f"  Signal     : {X_sig.shape}  dtype={X_sig.dtype}  "
          f"sig fraction={y_sig.mean()*100:.1f}%")
    print(f"  Combined   : {n_total:,} rows\n")

    # ── Build combined index and label arrays (small — integers only) ──────────
    y_all   = np.concatenate([y_bkg, y_sig])   # int8, fits in RAM
    if set(np.unique(y_all)) != {0, 1}:
        raise ValueError("combined dataset must contain both labels 0 and 1")

    # ── Class-stratified split by original MC event ────────────────────────────
    idx_train, idx_val, idx_test = stratified_group_split_indices(
        y_all, groups_all, val_frac, test_frac, seed
    )
    y_train, y_val, y_test = y_all[idx_train], y_all[idx_val], y_all[idx_test]

    for name, idx, yi in [("Train", idx_train, y_train),
                           ("Val",   idx_val,   y_val),
                           ("Test",  idx_test,  y_test)]:
        print(f"  {name:5s}: {len(idx):,} rows  "
              f"sig={yi.sum():,} ({yi.mean()*100:.1f}%)")

    # ── Norm stats from training set (chunked, no full array in RAM) ───────────
    print("\nComputing norm stats from training set …")
    mu, sig_val = compute_norm_stats(X_bkg, X_sig, idx_train, n_bkg)
    if not np.isfinite(sig_val) or sig_val <= 0:
        raise ValueError(f"training-set standard deviation must be positive, got {sig_val}")
    print(f"  mu={mu:.6f}  sigma={sig_val:.6f}")
    np.save(f"{out_dir}/norm_stats.npy",
            np.array([mu, sig_val], dtype=np.float32))

    dataset_metadata = {
        "format": "rfsoc4x2-fake-bdt-splits-v1",
        "background_features": str(Path(bkg_file).resolve()),
        "signal_features": str(Path(sig_file).resolve()),
        "signal_labels": str(Path(label_file).resolve()),
        "background_groups": str(Path(bkg_group_file).resolve()),
        "signal_groups": str(Path(sig_group_file).resolve()),
        "background_preprocessing": background_preprocessing,
        "signal_preprocessing": signal_preprocessing,
        "val_fraction_by_source_group": float(val_frac),
        "test_fraction_by_source_group": float(test_frac),
        "split_seed": int(seed),
        "normalization": "one global scalar mean/std computed from training rows",
        "normalization_mean": mu,
        "normalization_sigma": sig_val,
    }
    with (Path(out_dir) / "dataset_preprocessing.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(dataset_metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    # ── Write splits to disk ───────────────────────────────────────────────────
    print("\nWriting splits …")
    for name, idx, yi in [("train", idx_train, y_train),
                           ("val",   idx_val,   y_val),
                           ("test",  idx_test,  y_test)]:
        print(f"  X_{name}.npy …", end=" ", flush=True)
        write_split(X_bkg, X_sig, idx, n_bkg, f"{out_dir}/X_{name}.npy")
        np.save(f"{out_dir}/y_{name}.npy", yi)
        np.save(f"{out_dir}/groups_{name}.npy", groups_all[idx])
        print("done")

    total_mb = sum(
        os.path.getsize(f"{out_dir}/{f}.npy")
        for f in ["X_train", "X_val", "X_test",
                  "y_train", "y_val", "y_test",
                  "groups_train", "groups_val", "groups_test", "norm_stats"]
    ) / 1e6

    print(f"\nSaved to {out_dir}/  ({total_mb:.1f} MB total)")
    print(f"  X_{{train,val,test}}.npy  int16")
    print(f"  y_{{train,val,test}}.npy  int8")
    print(f"  norm_stats.npy          [mu={mu:.4f}, sigma={sig_val:.4f}]")
    print(f"\nSplit fractions: train={1-val_frac-test_frac:.2f}  "
          f"val={val_frac:.2f}  test={test_frac:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare group-safe RFSoC fake-data splits")
    parser.add_argument("--bkg-file",   default=BKG_FILE)
    parser.add_argument("--sig-file",   default=SIG_FILE)
    parser.add_argument("--label-file", default=LABEL_FILE)
    parser.add_argument("--bkg-group-file", default=BKG_GROUP_FILE)
    parser.add_argument("--sig-group-file", default=SIG_GROUP_FILE)
    parser.add_argument("--out-dir",    default=OUT_DIR)
    parser.add_argument("--val-frac",   type=float, default=VAL_FRAC)
    parser.add_argument("--test-frac",  type=float, default=TEST_FRAC)
    parser.add_argument("--seed",       type=int,   default=SEED)
    args = parser.parse_args()
    main(
        args.bkg_file,
        args.sig_file,
        args.label_file,
        args.bkg_group_file,
        args.sig_group_file,
        args.out_dir,
        args.val_frac,
        args.test_frac,
        args.seed,
    )
