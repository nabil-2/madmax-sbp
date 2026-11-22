"""Nominal-derived search is reproducible, feasible and escapes a local well."""

import unittest
import numpy as np
from scipy.optimize import LinearConstraint
from src.analysis_3d import fit_full_tilt
from src.geometry_search import (
    nominal_candidates,
    feasible_on_segment,
    fit_geometry_search,
)


class TwoWellProblem:
    eligible = np.ones(1, bool)
    missing_fit_frequencies = np.array([])
    fit_threads = (0, 1, 2, 3)

    def bounds(self):
        return [(-6.0, 6.0)] * 17

    def constraints(self):
        matrix = np.zeros((2, 17))
        matrix[0, 0] = 1
        matrix[0, 9] = 0.1
        matrix[1, 9] = 1
        matrix[1, 10] = -1
        return [LinearConstraint(matrix, [-4, -0.2], [4, 0.2])]

    def feasible(self, q):
        c = self.constraints()[0]
        v = c.A @ q
        return bool(
            np.all(abs(q) <= 6 + 1e-9)
            and np.all(v >= c.lb - 1e-9)
            and np.all(v <= c.ub + 1e-9)
        )

    def loss(self, q, *, scale_fit_stage="profiled"):
        x = q[0]
        return float((x * x - 1) ** 2 + 0.2 * x + 0.01 * np.sum(np.asarray(q)[1:] ** 2))


class NominalSearchTests(unittest.TestCase):
    def test_candidates_reproduce_and_preserve_all_constraints(self):
        p = TwoWellProblem()
        initial = np.zeros(17)
        initial[0] = 0.9
        a = nominal_candidates(p, initial, samples=8, seed=42)
        b = nominal_candidates(p, initial, samples=8, seed=42)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[0], initial)
        self.assertEqual(a.shape, (25, 17))
        self.assertTrue(all(p.feasible(q) for q in a))
        projected = feasible_on_segment(p, initial, np.arange(17.0) * 20)
        self.assertTrue(p.feasible(projected))
        self.assertGreater(np.linalg.norm(projected - initial), 0)
        with self.assertRaises(ValueError):
            nominal_candidates(p, initial, samples=-1)

    def test_search_finds_lower_loss_without_a_saved_solution(self):
        p = TwoWellProblem()
        initial = np.zeros(17)
        initial[0] = 0.1
        nominal = fit_full_tilt(p, initial, scale_fit_stage="profiled")
        result = fit_geometry_search(
            p, initial, scale_fit_stage="profiled", restarts=1, samples=16, seed=42
        )
        self.assertTrue(nominal.success and result.success)
        self.assertLess(result.fun, nominal.fun - 0.2)
        self.assertLess(result.x[0], 0)
        self.assertGreater(result.search["selected_start"], 0)
        np.testing.assert_array_equal(result.search["nominal_parameters"], initial)
        np.testing.assert_array_equal(
            result.search["starts"][0]["initial_parameters"], initial
        )
        self.assertTrue(p.feasible(result.x))

    def test_disk_fixed_search_spans_all_eight_endpoints_at_measured_tilts(self):
        problem = TwoWellProblem()
        nominal = np.zeros(17)
        nominal[3:9] = np.linspace(-.04, .06, 6)
        problem.bounds = lambda: [(v, v) for v in nominal[:9]] + [(-2., 2.)]*8
        candidates = nominal_candidates(problem, nominal)
        self.assertEqual(candidates.shape, (81, 17))
        np.testing.assert_array_equal(candidates[:, :9], np.broadcast_to(nominal[:9], (81, 9)))
        self.assertEqual(np.linalg.matrix_rank(candidates[:, 9:]), 8)
        self.assertTrue(all(problem.feasible(q) for q in candidates))

    def test_zero_restarts_retains_the_original_nominal_fit(self):
        p = TwoWellProblem()
        initial = np.zeros(17)
        initial[0] = 0.9
        a = fit_full_tilt(p, initial, scale_fit_stage="profiled")
        b = fit_geometry_search(p, initial, scale_fit_stage="profiled", restarts=0)
        np.testing.assert_allclose(a.x, b.x)
        self.assertEqual(b.search["coarse_evaluations"], 0)
        self.assertEqual(len(b.search["starts"]), 1)
        with self.assertRaises(ValueError):
            fit_geometry_search(p, initial, restarts=-1)


if __name__ == "__main__":
    unittest.main()
