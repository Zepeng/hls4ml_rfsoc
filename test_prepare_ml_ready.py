import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from prepare_ml_ready import (
    main,
    stratified_group_split_indices,
    validate_preprocessing_compatibility,
)


class PrepareMLReadyTests(unittest.TestCase):
    def test_group_split_has_no_source_event_leakage(self):
        # Class 0 has two rows per source event; class 1 has one row per event.
        labels = np.array([0] * 12 + [1] * 6, dtype=np.int8)
        groups = np.array(
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11],
            dtype=np.int64,
        )
        splits = stratified_group_split_indices(labels, groups, 0.2, 0.2, 42)

        split_groups = [set(groups[indices]) for indices in splits]
        self.assertTrue(split_groups[0].isdisjoint(split_groups[1]))
        self.assertTrue(split_groups[0].isdisjoint(split_groups[2]))
        self.assertTrue(split_groups[1].isdisjoint(split_groups[2]))
        for indices in splits:
            self.assertEqual(set(labels[indices]), {0, 1})

    def test_group_with_mixed_labels_is_rejected(self):
        labels = np.array([0, 1, 0, 0, 1, 1], dtype=np.int8)
        groups = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "multiple labels"):
            stratified_group_split_indices(labels, groups, 0.2, 0.2, 42)

    def test_preprocessing_mismatch_is_rejected(self):
        background = {
            "adc_scale_rfsoc_counts_per_dt5751_count": 90.52734375,
            "trigger_phase_samples": [0, 1],
        }
        signal = dict(background, trigger_phase_samples=[0])
        with self.assertRaisesRegex(ValueError, "trigger_phase_samples"):
            validate_preprocessing_compatibility(background, signal)

    def test_end_to_end_writes_group_safe_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(7)
            bkg = rng.integers(-20, 21, size=(12, 1_250), dtype=np.int16)
            sig = rng.integers(-20, 21, size=(6, 1_250), dtype=np.int16)
            labels = np.ones(6, dtype=np.int8)
            bkg_groups = np.repeat(np.arange(6), 2)
            sig_groups = np.arange(6)

            for name, array in (
                ("bkg.npy", bkg),
                ("sig.npy", sig),
                ("labels.npy", labels),
                ("bkg_groups.npy", bkg_groups),
                ("sig_groups.npy", sig_groups),
            ):
                np.save(root / name, array)

            preprocessing = {
                "measurement_sample_rate_hz": 1_000_000_000,
                "rfsoc_sample_rate_hz": 614_400_000,
                "rfdc_samples_per_word": 2,
                "resample_poly_up": 384,
                "resample_poly_down": 625,
                "adc_scale_rfsoc_counts_per_dt5751_count": 90.52734375,
                "adc_offset_rfsoc_counts": 0.0,
                "polarity": 1,
                "trigger_phase_samples": [0, 1],
                "source_window_words": 3_072,
                "model_bins": 1_250,
                "source_word_map": "floor((2*i+1)*3072/(2*1250))",
            }
            for name in ("bkg.json", "sig.json"):
                with (root / name).open("w", encoding="utf-8") as handle:
                    json.dump(preprocessing, handle)

            output = root / "output"
            main(
                root / "bkg.npy",
                root / "sig.npy",
                root / "labels.npy",
                root / "bkg_groups.npy",
                root / "sig_groups.npy",
                output,
                0.2,
                0.2,
                42,
            )

            groups = [
                set(np.load(output / f"groups_{split}.npy"))
                for split in ("train", "val", "test")
            ]
            self.assertTrue(groups[0].isdisjoint(groups[1]))
            self.assertTrue(groups[0].isdisjoint(groups[2]))
            self.assertTrue(groups[1].isdisjoint(groups[2]))
            self.assertEqual(np.load(output / "X_train.npy").shape[1], 1_250)
            self.assertTrue((output / "dataset_preprocessing.json").is_file())


if __name__ == "__main__":
    unittest.main()
