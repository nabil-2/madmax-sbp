"""The two objectives differ only by the explicit scale-fit policy."""

import unittest
from unittest.mock import patch
import numpy as np

import test_native_mode_matching as native_reference
from src.analysis_3d import fit_complex_scale


class PostGeometryScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native_reference.NativeJuliaTests.setUpClass()

    def test_scale_is_unity_in_geometry_fit_and_fitted_only_afterwards(self):
        fixture = native_reference.NativeJuliaTests()
        problem, q = fixture.bead_problem()
        raw = problem.evaluate(q)
        for t, line in enumerate(problem.lines):
            signal = raw["template"][:, 7 * t : 7 * (t + 1)]
            line["yp"] = 2 * signal
            line["y"] = line["yp"] + line["background"]
        with patch(
            "src.analysis_3d.fit_complex_scale",
            side_effect=AssertionError("Scale fit inside geometry loop"),
        ):
            geometry = problem.evaluate(q)
            np.testing.assert_array_equal(
                geometry["coefficient"], np.ones(len(problem.f))
            )
            np.testing.assert_array_equal(
                geometry["interior_coefficient"], np.ones(len(problem.f))
            )
            self.assertFalse(geometry["scale_fitted"])
            self.assertAlmostEqual(problem.loss(q), 0.25, places=12)
        with patch(
            "src.analysis_3d.fit_complex_scale", wraps=fit_complex_scale
        ) as fitted:
            post = problem.evaluate(q, fit_scale=True)
            self.assertGreater(fitted.call_count, 0)
        np.testing.assert_allclose(post["coefficient"], 2, rtol=1e-13)
        self.assertTrue(post["scale_fitted"])
        self.assertLess(post["pooled"], 1e-12)
        self.assertAlmostEqual(post["geometry_pooled"], 0.5, places=12)
        np.testing.assert_allclose(
            post["beta2"], 2 * raw["solution"]["beta_received"], rtol=1e-12
        )
        np.testing.assert_array_equal(post["z_m"], raw["z_m"])
        # The alternative is explicit; a model/data amplitude mismatch is then
        # removed analytically within the diagnostic geometry objective.
        with patch(
            "src.analysis_3d.fit_complex_scale", wraps=fit_complex_scale
        ) as fitted:
            self.assertLess(problem.loss(q, scale_fit_stage="profiled"), 1e-24)
            self.assertGreater(fitted.call_count, 0)
        with self.assertRaises(ValueError):
            problem.loss(q, scale_fit_stage="ambiguous")

    def test_loss_decomposition_exposes_the_unit_scale_penalty(self):
        template = np.array([[1 + 2j, 3 - 1j, -2j], [2j, 1 - 1j, 0.5]])
        data = np.array([[2 - 1j, -1 + 2j, 0.5], [1 + 1j, 2, -3j]])
        coefficient = fit_complex_scale(template, data)
        unit = np.sum(abs(data - template) ** 2, axis=1)
        profiled = np.sum(abs(data - coefficient[:, None] * template) ** 2, axis=1)
        penalty = abs(1 - coefficient) ** 2 * np.sum(abs(template) ** 2, axis=1)
        np.testing.assert_allclose(unit, profiled + penalty, rtol=1e-14)


if __name__ == "__main__":
    unittest.main()
