"""Identifiability tests with known symmetries, compensation and boost."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from src.analysis_3d import fit_complex_scale
from src.degeneracy_3d import sensitivity_spectra
from src.degeneracy_batch import remaining_plan
from src.degeneracy_profiles import (ProfileModel, bracketed_boost_geometry, continuation_geometry,
                                     geometry_inequalities, optimize_point, scale_and_derivative)


class IdentifiabilityTests(unittest.TestCase):
    def test_bracket_finds_a_boost_crossing_inside_a_feasible_same_seed_segment(self):
        with TemporaryDirectory() as folder:
            e = SimpleNamespace(out=Path(folder), signature="a", feasible=lambda q, tol: True,
                                solve=lambda q: (q, 1.+q[0]**2), scaled_boost=lambda t, b: b)
            for index, x in enumerate((-1., 1.)):
                sample = dict(signature="a", index=index, start="peer", converged=True, feasible=True,
                              geometry=[x], scaled_boost=2., job="test")
                (e.out/f"boost_{index}_peer.json").write_text(json.dumps(sample))
            prior = dict(target=1.25, start="peer", index=2)
            u, bracket = bracketed_boost_geometry(e, prior)
            self.assertAlmostEqual(e.solve(u)[1], 1.25)
            self.assertEqual(bracket["indices"], [0, 1])
            prior["target"] = .5
            self.assertEqual(bracketed_boost_geometry(e, prior), (None, None))

    def test_boost_continuation_uses_a_closer_target_from_the_same_start(self):
        with TemporaryDirectory() as folder:
            e = SimpleNamespace(out=Path(folder), signature="input", feasible=lambda u, tol: True)
            prior = dict(geometry=[1.], kind="boost", start="peer", target=100., constraint_error=.5)
            for index, seed, achieved in ((0, "peer", 80.), (1, "peer", 90.), (2, "fit", 99.)):
                sample = dict(index=index, start=seed, target=achieved, achieved=achieved,
                              geometry=[index+2.], converged=True, feasible=True, job="test", signature="input")
                (e.out/f"boost_{index}_{seed}.json").write_text(json.dumps(sample))
            u, source = continuation_geometry(e, prior, np.array([0.]))
            np.testing.assert_array_equal(u, [3.])
            self.assertEqual((source["start"], source["target"]), ("peer", 90.))
            prior.update(constraint_error=.05, stages=[dict(message="Positive directional derivative for linesearch")])
            _, source = continuation_geometry(e, prior, np.array([0.]))
            self.assertEqual(source["target"], 90.)
            prior["constraint_error"] = .001
            u, source = continuation_geometry(e, prior, np.array([0.]))
            np.testing.assert_array_equal(u, [1.])
            self.assertIsNone(source)

    def test_retry_plan_resumes_only_matching_unfinished_results(self):
        with TemporaryDirectory() as root, patch("src.degeneracy_batch.WORK", Path(root)):
            root = Path(root)
            case = "ungated_tFix_during"
            (root/case).mkdir()
            np.savez(root/case/"local_fit.npz", signature="current")
            jobs = [["profile", case, "boost", str(i), "fit"] for i in range(4)]
            (root/"plan.json").write_text(json.dumps(jobs))
            for i, sig, ok in ((0, "current", True), (1, "current", False), (3, "stale", True)):
                (root/case/f"boost_{i}_fit.json").write_text(json.dumps(
                    dict(signature=sig, converged=ok, feasible=True)))
            remaining_plan(root/"plan.json", root/"retry.json")
            self.assertEqual(json.loads((root/"retry.json").read_text()),
                             [["resume", *jobs[1][1:]], jobs[2], jobs[3]])

    def test_scale_symmetry_and_real_geometry_null_direction(self):
        # The gain/phase variable is invisible only with a free complex scale.
        # The last two variables have exactly opposite spatial effects.
        t = np.array([[1., 1j, 2.], [1j, 2., 1.]])
        shape = np.array([[1j, .3, -.2], [1., .2j, 1j]])
        dt = np.stack([t*np.array([1+2j, -1j])[:, None], shape, -shape], axis=2)
        s = sensitivity_spectra(t, dt)
        self.assertEqual(np.count_nonzero(s["free_s"] > 1e-10), 1)
        self.assertEqual(np.count_nonzero(s["unit_s"] > 1e-10), 2)
        self.assertTrue(np.all(s["free_s"] <= s["unit_s"]+1e-12))
        for i, v in enumerate(s["free_v"]):
            step = 1e-6
            trial = t+step*(dt @ v)
            aligned = fit_complex_scale(trial, t)[:, None]*trial
            measured = np.sqrt(np.mean(np.sum(abs(aligned-t)**2, axis=1)/np.sum(abs(t)**2, axis=1)))/step
            self.assertAlmostEqual(measured, s["free_s"][i], places=5)

    def test_scale_derivative_handles_complex_phase(self):
        rng = np.random.default_rng(17)
        t, y = rng.normal(size=(2, 8)) + 1j*rng.normal(size=(2, 8))
        dt = rng.normal(size=(8, 3)) + 1j*rng.normal(size=(8, 3))
        _, dc = scale_and_derivative(t, dt, y)
        for j in range(3):
            step = 1e-5*dt[:, j]
            cp, cm = [fit_complex_scale((t+d)[None], y[None])[0] for d in (step, -step)]
            self.assertAlmostEqual(abs(dc[j]-(cp-cm)/2e-5), 0, places=8)

    def test_affine_clearance_hull_preserves_chord_bounds(self):
        # A chord with a raised middle cell, a duplicate position, and a
        # redundant interior point below the upper hull.
        x = np.array([0., .25, .5, .5, .75, 1.])
        lower = np.array([0., .1, .3, .4, .05, 0.])
        rows = np.column_stack([1-x, x])
        prob = SimpleNamespace(clear_meta=[(0, 1, "below", a) for a in x], clear_lower=lower)
        e = SimpleNamespace(problem=prob, n=2, A=np.vstack([-rows, np.eye(2), -np.eye(2)]),
                            b=np.r_[-lower, [2.]*4])
        A, b = geometry_inequalities(e)
        self.assertEqual(len(b), 3)
        for u in np.random.default_rng(1).uniform(-1., 1., (200, 2)):
            self.assertEqual(np.all(rows @ u >= lower), np.all(A @ u <= b))

    def test_each_endpoint_changes_only_its_thread_at_its_fraction(self):
        weights = np.array([[1., 0.], [.7, .3], [0., 1.]])
        y = np.ones((2, 12), dtype=complex)
        # Check both arrangements: fixed disks omit the first nine coordinates.
        for disks in (0, 9):
            n = disks + 8
            def solve(u):
                z = np.concatenate([weights @ ends for ends in u[disks:].reshape(4, 2)])
                shift = u[0] if disks else 0.
                return np.exp(1j*np.array([[1.], [2.]])*z) + shift, 1.+shift
            e = SimpleNamespace(n=n, disk_count=disks, y=y, f=[1., 2.], reference=y, solve=solve,
                                bounds=np.repeat([[-2., 2.]], n, axis=0),
                                problem=SimpleNamespace(lines=[dict(weights=weights)]*4))
            anchor = dict(u=np.zeros(n), t=y, dt=np.zeros((2, 12, n), complex),
                          db=np.zeros(n), beta=1.)
            u = np.linspace(-.4, .4, n)
            for central, tolerance in ((False, 2.1e-4), (True, 2e-8)):
                model = ProfileModel(e, False, anchor)
                model.exact, model.central = True, central
                if central:
                    e.solve_many = lambda trials: [e.solve(q) for q in trials]
                dt, db = model.derivatives(u)
                for j in range(disks, n):
                    d = np.eye(n)[j]*1e-5
                    direct = (solve(u+d)[0] - solve(u-d)[0])/(2e-5)
                    np.testing.assert_allclose(dt[..., j], direct, atol=tolerance)
                np.testing.assert_array_equal(db[disks:], 0.)

    def test_finite_geometry_and_boost_refits_have_an_analytic_solution(self):
        # t = (1, 1 + x + y, 1 + y). With x fixed the best y is -x/2.
        # With boost exp(x) fixed the same constrained solution is known.
        # Seven extra coordinates have their own independently observed samples.
        n = 9
        yref = np.ones((1, 10), complex)
        dt = np.zeros((1, 10, n), complex)
        dt[0, 1, :2] = [1, 1]
        dt[0, 2, 1] = 1
        dt[0, 3:, 2:] = np.eye(7)
        class Toy:
            profiled = False
            fit = np.zeros(n)
            k = 0
            f = np.ones(1)
            y = reference = yref
            bounds = np.array([[-1., 1.]]*n)
            def solve(self, u):
                t = yref + dt @ u
                c = fit_complex_scale(t, yref)[0]
                return t, np.exp(u[0])/abs(c)
            def scaled_boost(self, t, b):
                return b*abs(fit_complex_scale(t, yref)[0])
            def feasible(self, u, tol=2e-7):
                return np.all(abs(u) <= 1+tol)
        e = Toy()
        e.n = n
        u = np.zeros(n)
        t, b = e.solve(u)
        db = np.array([(e.solve(u+v*1e-6)[1]-e.solve(u-v*1e-6)[1])/2e-6 for v in np.eye(n)])
        anchor = dict(u=u, t=t, dt=dt, beta=b, db=db)
        for kind, row, target in (("weak", np.eye(n)[0], .3), ("boost", None, np.exp(.3))):
            result = optimize_point(ProfileModel(e, kind=="boost", anchor), u, kind,
                                    row, target, np.eye(n), np.ones(n))
            self.assertTrue(result["converged"] and result["feasible"])
            np.testing.assert_allclose(result["geometry"][:2], [.3, -.15], atol=4e-5)
            self.assertAlmostEqual(result["rms"], np.sqrt(2*.15**2/10), places=6)


if __name__ == "__main__":
    unittest.main()
