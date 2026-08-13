import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from export_siglent_raw_waveform import (
    SDG2042X_TRUEARB_MAX_SAMPLE_RATE_HZ,
    apply_circular_delay,
    convert_counts_to_siglent,
    resample_for_awg,
    validate_sdg2042x_configuration,
    write_sdg2042x_usb_csv,
)
from generate_single_simulated_event import (
    PRE_SAMPLES,
    WAVEFORM_LEN,
    build_measurement_driven_waveform,
    merge_background_and_signal,
)


class SingleSimulatedEventTests(unittest.TestCase):
    def test_measured_template_produces_raw_negative_pulse(self):
        baseline = np.zeros((1, WAVEFORM_LEN), dtype=np.float32)
        pulse = np.zeros((1, 56), dtype=np.float32)
        pulse[0, PRE_SAMPLES] = -6.0
        waveform, metadata = build_measurement_driven_waveform(
            [2.0],
            [2_000],
            baseline,
            pulse,
            np.random.default_rng(42),
            pulse_scale=6.0,
            baseline_index=0,
        )
        self.assertEqual(waveform.shape, (10_000,))
        self.assertEqual(waveform.dtype, np.int16)
        self.assertEqual(waveform[2_000], -12)
        self.assertEqual(metadata["clipped_sample_count"], 0)

    def test_background_signal_merge_preserves_time_order(self):
        charges, times, widths = merge_background_and_signal(
            [1.0, 2.0],
            [100, 500],
            [5, 5],
            [3.0],
            [300],
            [5],
        )
        self.assertEqual(charges, [1.0, 3.0, 2.0])
        self.assertEqual(times, [100, 300, 500])
        self.assertEqual(widths, [5, 5, 5])

    def test_awg_resampling_preserves_ten_microsecond_period(self):
        waveform = np.zeros(10_000, dtype=np.float64)
        output, duration = resample_for_awg(
            waveform, 1.0e9, SDG2042X_TRUEARB_MAX_SAMPLE_RATE_HZ
        )
        self.assertEqual(output.shape, (750,))
        self.assertAlmostEqual(duration, 10.0e-6)

    def test_sdg2042x_rejects_one_gigasample_truearb_rate(self):
        with self.assertRaisesRegex(ValueError, "sample rate"):
            validate_sdg2042x_configuration(
                point_count=10_000,
                sample_rate_hz=1.0e9,
                channel=1,
                waveform_name="csi_event",
            )

    def test_sdg2042x_usb_csv_matches_official_header_layout(self):
        values = np.linspace(-0.01, 0.01, 750)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "csi_event.csv"
            frequency = write_sdg2042x_usb_csv(
                path,
                values,
                sample_rate_hz=75.0e6,
                amplitude_vpp=0.020,
                offset_v=0.0,
                channel=1,
            )
            rows = path.read_text(encoding="ascii").splitlines()
        self.assertEqual(frequency, 100_000.0)
        self.assertEqual(rows[0], "data length,750")
        self.assertEqual(rows[1], "frequency,100000")
        self.assertEqual(rows[2], "amp,0.02")
        self.assertEqual(rows[3], "offset,0")
        self.assertEqual(rows[4], "phase,0")
        self.assertEqual(rows[12], "xpos,value")
        self.assertEqual(len(rows), 13 + 750)

    def test_count_calibration_maps_to_dac_codes(self):
        values = np.array([-10.0, 0.0, 10.0])
        target, requested_v, actual_v, codes, clipped = convert_counts_to_siglent(
            values,
            rfsoc_adc_scale=2.0,
            rfsoc_counts_per_generator_volt=100.0,
            amplitude_vpp=1.0,
            offset_v=0.0,
            polarity=1,
        )
        np.testing.assert_allclose(target, [-20.0, 0.0, 20.0])
        np.testing.assert_allclose(requested_v, [-0.2, 0.0, 0.2])
        np.testing.assert_array_equal(codes, [-13_107, 0, 13_107])
        np.testing.assert_allclose(actual_v, [-0.2, 0.0, 0.2], atol=2e-5)
        self.assertEqual(clipped, 0)

    def test_inverting_adc_response_preserves_target_and_flips_voltage(self):
        values = np.array([-10.0, 0.0, 10.0])
        target, requested_v, actual_v, codes, clipped = convert_counts_to_siglent(
            values,
            rfsoc_adc_scale=2.0,
            rfsoc_counts_per_generator_volt=100.0,
            adc_response_polarity=-1,
            amplitude_vpp=1.0,
            offset_v=0.0,
            polarity=1,
        )
        np.testing.assert_allclose(target, [-20.0, 0.0, 20.0])
        np.testing.assert_allclose(requested_v, [0.2, 0.0, -0.2])
        np.testing.assert_array_equal(codes, [13_107, 0, -13_107])
        np.testing.assert_allclose(actual_v, [0.2, 0.0, -0.2], atol=2e-5)
        self.assertEqual(clipped, 0)

    def test_trigger_alignment_delay_is_quantized_to_truearb_samples(self):
        values = np.arange(8)
        delayed, samples, applied_us = apply_circular_delay(
            values, delay_us=0.026, sample_rate_hz=75.0e6
        )
        self.assertAlmostEqual(samples, 1.95)
        self.assertAlmostEqual(applied_us, 0.026)
        expected = np.fft.ifft(
            np.fft.fft(values)
            * np.exp(-2j * np.pi * np.fft.fftfreq(len(values)) * 1.95)
        ).real
        np.testing.assert_allclose(delayed, expected)

        integer_delayed, integer_samples, _ = apply_circular_delay(
            values, delay_us=2.0 / 75.0, sample_rate_hz=75.0e6
        )
        self.assertAlmostEqual(integer_samples, 2.0)
        np.testing.assert_allclose(
            integer_delayed, [6, 7, 0, 1, 2, 3, 4, 5], atol=1e-12
        )

    def test_count_calibration_rejects_clipping(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            convert_counts_to_siglent(
                np.array([100.0]),
                rfsoc_adc_scale=1.0,
                rfsoc_counts_per_generator_volt=100.0,
                amplitude_vpp=1.0,
                offset_v=0.0,
                polarity=1,
            )


if __name__ == "__main__":
    unittest.main()
