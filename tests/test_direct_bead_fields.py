"""Direct per-bead z propagation checked against analytical plane waves."""

from types import SimpleNamespace
import unittest

import numpy as np

from src.exterior_field import ExteriorLineEvaluator


class DirectExteriorTests(unittest.TestCase):
    def setUp(self):
        n, spacing = 32, 0.01
        coordinate = (np.arange(n) - n // 2) * spacing
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.mode = np.exp(2j * np.pi * (i - 2 * j) / n)
        evanescent = np.exp(2j * np.pi * (16 * i + 16 * j) / n)
        frequency = np.array([20.1e9, 20.825e9])
        self.amplitude = np.array([1 + 0.2j, -0.7 + 0.5j])
        self.reflection = np.array([0.3 + 0.4j, 0.25 - 0.1j])
        front = self.amplitude[:, None, None] * self.mode + 0.35 * evanescent
        self.model = SimpleNamespace(
            x=coordinate,
            y=coordinate,
            f=frequency,
            B=self.mode.reshape((-1, 1), order="F"),
            arr={
                "kx_fft_per_m": 2 * np.pi * np.fft.fftfreq(n, spacing),
                "ky_fft_per_m": 2 * np.pi * np.fft.fftfreq(n, spacing),
            },
            scale=3.5,
        )
        self.solution = {
            "input_field": front.reshape((len(frequency), -1), order="F"),
            "reflected": self.reflection[:, None].copy(),
        }
        self.ix, self.iy = np.array([0, 5, 21, 31]), np.array([0, 17, 7, 31])
        xy = np.column_stack((coordinate[self.ix], coordinate[self.iy]))
        self.evaluator = ExteriorLineEvaluator(self.model, xy)
        # Distinct z values, including beyond the former 15 mm node interval.
        self.distances = np.array([0.00055, 0.003631, 0.011234, 0.017613])
        self.kz = np.sqrt(
            (2 * np.pi * frequency / 299792458.0) ** 2
            - 5 * (2 * np.pi / (n * spacing)) ** 2
        )

    def test_each_z_matches_analytical_waves_and_incident_evanescent_filter(self):
        phase = self.kz[:, None] * self.distances
        transverse = self.mode[self.ix, self.iy]
        expected = np.stack(
            (
                self.amplitude[:, None] * transverse * np.exp(1j * phase),
                self.reflection[:, None] * transverse * np.exp(-1j * phase),
            ),
            axis=-1,
        )
        actual = self.evaluator.waves(self.solution, self.distances, scaled=False)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            self.evaluator.waves(self.solution, self.distances),
            expected * self.model.scale,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_real_incident_profile_is_promoted_to_complex(self):
        self.solution["input_field"] = np.full_like(
            self.solution["input_field"].real, 2.0
        )
        self.solution["reflected"][:] = 0
        actual = self.evaluator.waves(self.solution, self.distances, scaled=False)
        k0 = 2 * np.pi * self.model.f / 299792458.0
        expected = 2 * np.exp(1j * k0[:, None] * self.distances)
        np.testing.assert_allclose(actual[..., 0], expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual[..., 1], 0, atol=1e-14)

    def test_reusing_the_solution_object_does_not_reuse_old_fields(self):
        first = self.evaluator.waves(self.solution, self.distances)
        self.solution["input_field"] *= 2
        self.solution["reflected"] *= 3
        second = self.evaluator.waves(self.solution, self.distances)
        np.testing.assert_allclose(second[..., 0], 2 * first[..., 0], rtol=1e-12)
        np.testing.assert_allclose(second[..., 1], 3 * first[..., 1], rtol=1e-12)

    def test_reject_invalid_z_distances(self):
        for distances in ([0.001], [np.nan] * 4, [np.inf] * 4, [-0.001] * 4):
            with self.subTest(distances=distances):
                with self.assertRaisesRegex(ValueError, "distance"):
                    self.evaluator.waves(self.solution, distances)


if __name__ == "__main__":
    unittest.main()
