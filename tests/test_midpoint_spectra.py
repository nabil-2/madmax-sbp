"""Centred reflection spectra must refer to the raw-magnitude coordinate origin."""

from types import SimpleNamespace
import unittest

import numpy as np

from src.pipeline_plots import _midpoint_trace


class MidpointSpectraTests(unittest.TestCase):
    def test_interpolate_complex_reflection_at_scan_centre(self):
        position = np.array([0.10, 0.12, 0.16, 0.20])
        expected = np.array([1 + 1j, 2 - 3j])
        slope = np.array([20 - 30j, -10 + 50j])
        traces = expected + (position[:, None] - 0.15) * slope
        # The acquired scan range defines zero, regardless of calibrated length.
        line = SimpleNamespace(position_m=position, traces=traces, length_m=0.8)

        centred_position, actual = _midpoint_trace(SimpleNamespace(lines=[line]), 0)

        self.assertEqual(centred_position, 0.0)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
        self.assertGreater(np.linalg.norm(actual - traces[2]), 0.1)

    def test_average_repeated_samples_at_exact_centre(self):
        line = SimpleNamespace(
            position_m=np.array([0.2, 0.1, 0.0, 0.1]),
            traces=np.array([[4j, 7], [1j, 2], [-4j, -7], [3j, 6]]),
            length_m=0.2,
        )

        centred_position, actual = _midpoint_trace(SimpleNamespace(lines=[line]), 0)

        self.assertEqual(centred_position, 0.0)
        np.testing.assert_array_equal(actual, [2j, 4])


if __name__ == "__main__":
    unittest.main()
