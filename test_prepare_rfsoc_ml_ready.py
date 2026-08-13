import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import prepare_rfsoc_ml_ready as prep


class RfsocPreprocessingTest(unittest.TestCase):
    def test_source_word_map_matches_board_formula(self):
        words = prep.bdt_source_word_map()
        self.assertEqual(words.shape, (1250,))
        self.assertEqual(int(words[0]), 1639)
        self.assertEqual(int(words[3]), 1646)
        self.assertEqual(int(words[-1]), 4708)
        self.assertTrue(np.all(np.diff(words) > 0))

    def test_four_channel_pair_average_truncates_toward_zero(self):
        capture = np.zeros((prep.CAPTURE_SAMPLES, prep.CHANNEL_COUNT), dtype=np.int16)
        first_word = int(prep.SOURCE_WORD_MAP[0])
        second_word = int(prep.SOURCE_WORD_MAP[1])

        # Pair accumulators -3 and +3 must both truncate to magnitude 1.
        capture[2 * first_word, 0] = -3
        capture[2 * second_word, 0] = 3
        features = prep.fpga_bdt_features(capture)

        self.assertEqual(int(features[0]), -1)
        self.assertEqual(int(features[1]), 1)
        self.assertEqual(features.dtype, np.dtype(np.int32))

    def test_sum_does_not_overflow_int16(self):
        capture = np.full(
            (prep.CAPTURE_SAMPLES, prep.CHANNEL_COUNT),
            np.iinfo(np.int16).max,
            dtype=np.int16,
        )
        features = prep.fpga_bdt_features(capture)
        self.assertTrue(np.all(features == 4 * np.iinfo(np.int16).max))

    def test_rejects_word_lane_capture(self):
        capture = np.zeros((prep.CAPTURE_WORDS, prep.CHANNEL_COUNT), dtype=np.int16)
        with self.assertRaisesRegex(ValueError, "--word-lane"):
            prep.fpga_bdt_features(capture)

    def test_stratified_split_keeps_both_classes(self):
        refs = [prep.CaptureRef(Path(f"bkg_{i}.npy"), 0) for i in range(10)]
        refs += [prep.CaptureRef(Path(f"sig_{i}.npy"), 1) for i in range(10)]
        splits = prep.stratified_split(refs, val_frac=0.2, test_frac=0.2, seed=42)

        self.assertEqual({name: len(rows) for name, rows in splits.items()}, {
            "train": 12,
            "val": 4,
            "test": 4,
        })
        for rows in splits.values():
            labels = {refs[int(index)].label for index in rows}
            self.assertEqual(labels, {0, 1})

    def test_end_to_end_stacked_npy_inputs(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            background = np.zeros(
                (10, prep.CAPTURE_SAMPLES, prep.CHANNEL_COUNT), dtype=np.int16
            )
            signal = np.full_like(background, 8)
            np.save(root / "background.npy", background)
            np.save(root / "signal.npy", signal)
            out_dir = root / "ml_ready_rfsoc"

            argv = [
                "prepare_rfsoc_ml_ready.py",
                "--background",
                str(root / "background.npy"),
                "--signal",
                str(root / "signal.npy"),
                "--out-dir",
                str(out_dir),
            ]
            with patch("sys.argv", argv), redirect_stdout(StringIO()):
                self.assertEqual(prep.main(), 0)

            self.assertEqual(np.load(out_dir / "X_train.npy").shape, (12, 1250))
            self.assertEqual(np.load(out_dir / "X_train.npy").dtype, np.dtype(np.int32))
            self.assertEqual(np.load(out_dir / "y_val.npy").shape, (4,))
            self.assertEqual(np.load(out_dir / "y_test.npy").shape, (4,))
            np.testing.assert_allclose(
                np.load(out_dir / "norm_stats.npy"), np.asarray([16.0, 16.0])
            )
            np.testing.assert_array_equal(
                np.load(out_dir / "source_word_map.npy"), prep.SOURCE_WORD_MAP
            )


if __name__ == "__main__":
    unittest.main()
