"""Numerical checks for combining independently simulated thread traces."""

from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import LinearConstraint

from src.geometry_residual_solver import residual_refinement, search_coordinates
from src.geometry_search import continuation_index

from src.geometry_block_search import ThreadScores, distinct_disk_starts, feasible_polygon, nearest_point


class BlockSearchTests(unittest.TestCase):
    def test_exact_four_thread_residual_with_unequal_trace_lengths_and_frequency_mask(self):
        rng = np.random.default_rng(184)
        sizes = (2, 4, 3, 1)
        observed = rng.normal(size=(4, sum(sizes))) + 1j * rng.normal(size=(4, sum(sizes)))
        use = np.array([True, False, True, True])
        boundaries = np.cumsum([0, *sizes])
        lines = [dict(yp=observed[:, a:b]) for a, b in zip(boundaries[:-1], boundaries[1:])]
        scores = ThreadScores(SimpleNamespace(lines=lines, eligible=use, fit_threads=range(4)))
        trial = rng.normal(size=(3, *observed.shape)) + 1j * rng.normal(size=(3, *observed.shape))
        terms = [scores.terms(template) for template in trial]
        powers, overlaps = (np.stack(t) for t in zip(*terms))
        data = observed[use]
        for stage in ("after_geometry", "profiled"):
            losses = {}
            for indices in product(range(len(trial)), repeat=4):
                template = np.column_stack(
                    [
                        trial[indices[j], :, a:b][use]
                        for j, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:]))
                    ]
                )
                c = (
                    np.sum(template.conj() * data, axis=1) / np.sum(abs(template) ** 2, axis=1)
                    if stage == "profiled"
                    else np.ones(len(data))
                )
                direct = np.mean(
                    np.sum(abs(c[:, None] * template - data) ** 2, axis=1)
                    / np.sum(abs(data) ** 2, axis=1)
                )
                loss = scores.loss(
                    stage, powers[indices, range(4)].sum(axis=0), overlaps[indices, range(4)].sum(axis=0)
                )
                self.assertAlmostEqual(direct, loss)
                losses[indices] = direct
            winner = tuple(scores.best_indices(stage, powers, overlaps))
            self.assertEqual(winner, min(losses, key=losses.get))
            descent = tuple(scores.best_indices(stage, powers, overlaps, exhaustive=False))
            for j in range(4):
                for k in range(len(trial)):
                    neighbor = tuple(k if i == j else v for i, v in enumerate(descent))
                    self.assertLessEqual(losses[descent], losses[neighbor] + 1e-12)

    def test_residual_solver_uses_the_selected_policy_and_fixed_coordinates(self):
        class Geometry:
            free_indices = tuple(range(9))
            geometry_mode = "tFix"
            eligible = np.array([True, False, True])
            nominal = np.zeros(17)
            clear_meta = []
            clear_lower = np.zeros(0)
            clear_A = np.zeros((0, 17))

            def __init__(self):
                self.flags = []
                self.gap = np.eye(3, 17)
                self.gap[1, 0] = self.gap[2, 1] = -1

            def bounds(self):
                return [(-2, 2), (-4, 4), (-6, 6)] + [(-5, 5)] * 6 + [(0, 0)] * 8

            def constraints(self):
                return [LinearConstraint(self.clear_A, [], []), LinearConstraint(self.gap, -2, 2)]

            def feasible(self, q, tol=1e-8):
                limits = np.array(self.bounds())
                return (
                    np.max(abs(self.gap @ q)) <= 2 + tol
                    and np.all(q >= limits[:, 0] - tol)
                    and np.all(q <= limits[:, 1] + tol)
                )

            def evaluate(self, q, *, fit_scale):
                self.flags.append(fit_scale)
                r = np.asarray(q[:9]) - np.linspace(-0.3, 0.3, 9)
                return {"residual_vectors": np.array([r, 10 + r, 1j * r])}

            def loss(self, q, *, scale_fit_stage):
                r = self.evaluate(q, fit_scale=scale_fit_stage == "profiled")["residual_vectors"]
                return float(np.mean(np.sum(abs(r[self.eligible]) ** 2, axis=1)))

        for stage in ("after_geometry", "profiled"):
            p = Geometry()
            encode, decode, project, _, _, _ = search_coordinates(p)
            q = decode(project(np.full(9, 3.0)))
            self.assertTrue(p.feasible(q))
            np.testing.assert_allclose(decode(encode(q)), q)
            result = residual_refinement(p, p.nominal, stage, budget=150)
            self.assertLess(result["loss"], 1e-6)
            np.testing.assert_array_equal(result["parameters"][9:], np.zeros(8))
            self.assertTrue(all(flag == (stage == "profiled") for flag in p.flags))

    def test_continuation_requires_a_better_unfinished_feasible_score(self):
        self.assertEqual(continuation_index([0.6, 0.7, 0.5], [True, False, False]), 2)
        self.assertIsNone(continuation_index([0.6, 0.6 - 1e-10], [True, False]))
        self.assertEqual(continuation_index([0.8, 0.7], [False, False]), 1)

    def test_clipping_and_projection_with_zero_area_clearance(self):
        rows = np.array([[1.0, 0.0], [-1.0, 0.0]])
        polygon = feasible_polygon(rows, np.zeros(2), [(-2.0, 2.0)] * 2)
        np.testing.assert_allclose(nearest_point(np.array([1.0, 0.8]), polygon), [0, 0.8], atol=1e-12)
        self.assertEqual(len(feasible_polygon(rows, np.array([-1.0, -1.0]), [(-2.0, 2.0)] * 2)), 0)

    def test_distinct_candidates_are_selected_in_gap_coordinates(self):
        rows = [
            dict(loss=v, index=i, q=q)
            for i, (v, q) in enumerate(
                [(0.9, [0.0, 0.0, 0.0]), (0.91, [0.01, 0.02, 0.03]), (0.94, [0.10, 0.50, 0.17])]
            )
        ]
        self.assertEqual([p["index"] for p in distinct_disk_starts(rows, 2)], [0, 2])


if __name__ == "__main__":
    unittest.main()
