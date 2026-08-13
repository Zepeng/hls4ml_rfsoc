import unittest

import numpy as np

from prepare_rfsoc_ml_ready import SOURCE_BINS, fpga_bdt_features
from rfsoc_fake_preprocessing import (
    MEASUREMENT_SAMPLES,
    NOMINAL_DT5751_VOLTS_PER_COUNT,
    NOMINAL_RFSOC_ADC_SCALE,
    NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT,
    RELATIVE_SOURCE_WORD_MAP,
    RFSOC_WINDOW_SAMPLES,
    apply_trigger_phase,
    embed_single_channel_capture,
    quantize_rfsoc_adc,
    resample_measurement_waveform,
    parse_trigger_phase_samples,
    single_channel_adc_to_bdt_features,
    single_channel_waveform_to_bdt_features,
)


class RFSoCFakePreprocessingTests(unittest.TestCase):
    def test_resampling_has_exact_ten_microsecond_length(self):
        waveform = np.zeros(MEASUREMENT_SAMPLES, dtype=np.int16)
        actual = resample_measurement_waveform(waveform)
        self.assertEqual(actual.shape, (RFSOC_WINDOW_SAMPLES,))

    def test_direct_single_channel_path_matches_native_capture_path(self):
        rng = np.random.default_rng(1234)
        waveform = rng.normal(-3.5, 25.0, MEASUREMENT_SAMPLES)
        resampled = resample_measurement_waveform(waveform)
        adc = quantize_rfsoc_adc(
            resampled, adc_scale=2.25, adc_offset=17.0, polarity=-1
        )

        expected = fpga_bdt_features(embed_single_channel_capture(adc, channel=0))
        actual = single_channel_adc_to_bdt_features(adc)
        np.testing.assert_array_equal(actual, expected)

        combined = single_channel_waveform_to_bdt_features(
            waveform, adc_scale=2.25, adc_offset=17.0, polarity=-1
        )
        np.testing.assert_array_equal(combined, expected)
        self.assertEqual(combined.shape, (SOURCE_BINS,))

    def test_selected_channel_number_does_not_change_features(self):
        adc = np.arange(RFSOC_WINDOW_SAMPLES, dtype=np.int16) - 3_072
        direct = single_channel_adc_to_bdt_features(adc)
        for channel in range(4):
            with self.subTest(channel=channel):
                capture = embed_single_channel_capture(adc, channel=channel)
                np.testing.assert_array_equal(fpga_bdt_features(capture), direct)

    def test_negative_pair_average_truncates_toward_zero(self):
        adc = np.zeros(RFSOC_WINDOW_SAMPLES, dtype=np.int16)
        selected_word = int(RELATIVE_SOURCE_WORD_MAP[0])
        adc[2 * selected_word : 2 * selected_word + 2] = [-2, -1]
        actual = single_channel_adc_to_bdt_features(adc)
        self.assertEqual(actual[0], -1)

    def test_adc_conversion_rounds_and_clips(self):
        waveform = np.zeros(RFSOC_WINDOW_SAMPLES, dtype=np.float64)
        waveform[:4] = [40_000.0, -40_000.0, 0.6, -0.6]
        actual = quantize_rfsoc_adc(waveform, adc_scale=1.0)
        np.testing.assert_array_equal(
            actual[:4], np.array([32_767, -32_768, 1, -1], dtype=np.int16)
        )

    def test_nominal_scale_preserves_dt5751_voltage_mapping(self):
        self.assertAlmostEqual(
            NOMINAL_RFSOC_ADC_SCALE
            / NOMINAL_RFSOC_COUNTS_PER_GENERATOR_VOLT,
            NOMINAL_DT5751_VOLTS_PER_COUNT,
        )

    def test_trigger_phase_enumerates_current_two_sample_word(self):
        self.assertEqual(parse_trigger_phase_samples("all"), (0, 1))
        self.assertEqual(parse_trigger_phase_samples("1,0"), (1, 0))
        with self.assertRaisesRegex(ValueError, "must be in"):
            parse_trigger_phase_samples("2")

    def test_one_sample_trigger_phase_shifts_resampled_trace(self):
        waveform = np.arange(RFSOC_WINDOW_SAMPLES, dtype=np.float64)
        shifted = apply_trigger_phase(waveform, 1)
        np.testing.assert_array_equal(shifted[:-1], waveform[1:])
        self.assertEqual(shifted[-1], 0.0)

    def test_trigger_phase_is_applied_before_adc_and_fpga_preprocessing(self):
        waveform = np.zeros(MEASUREMENT_SAMPLES, dtype=np.float64)
        waveform[2_000] = -10.0
        resampled = resample_measurement_waveform(waveform)
        shifted = apply_trigger_phase(resampled, 1)
        adc = quantize_rfsoc_adc(shifted, adc_scale=2.25)
        expected = single_channel_adc_to_bdt_features(adc)
        actual = single_channel_waveform_to_bdt_features(
            waveform, adc_scale=2.25, trigger_phase_samples=1
        )
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
