import unittest

import numpy as np

from compare_siglent_rfsoc_capture import (
    best_fit,
    centered_scale,
    measured_adc_gain,
)


class CompareSiglentRFSoCCaptureTests(unittest.TestCase):
    def test_signed_transfer_is_inferred_from_diagnostic_voltage(self):
        volts = np.array([0.2, 0.0, -0.2, 0.1, -0.1])
        target = -31_500.0 * volts + 7.0
        scale, correlation = centered_scale(volts, target)
        self.assertAlmostEqual(scale, -31_500.0)
        self.assertAlmostEqual(correlation, -1.0)

    def test_positive_target_fit_preserves_inverting_adc_response(self):
        rng = np.random.default_rng(42)
        target = rng.normal(size=256)
        measured = 1.060659 * np.roll(target, 45) + 17.5
        fit = best_fit(target, measured, max_lag_samples=100)
        self.assertEqual(fit.lag_samples, 45)
        self.assertAlmostEqual(fit.gain, 1.060659)
        self.assertAlmostEqual(measured_adc_gain(fit, -31_500.0), -33_410.7585)


if __name__ == "__main__":
    unittest.main()
