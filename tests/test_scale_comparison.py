"""Keep the two-method scientific comparison matched."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from src.analysis_3d_comparison import validate_comparison
from src.analysis_3d_reports import comparison_directory, geometry_rms_grid
from src.run_3d import nominal_parameters


class MatchedComparisonTests(unittest.TestCase):
    def cases(self):
        result = dict(
            frequency_hz=np.array([20e9, 21e9]),
            observed_S22=np.ones((2, 4), complex),
            fitted_background=np.zeros((2, 4), complex),
            trace_index=np.arange(4),
            thread_index=np.arange(4),
            xy_m=np.zeros((4, 2)),
            signed_line_m=np.arange(4.0),
            eligible=np.ones(2, bool),
        )
        return {
            stage: dict(
                result=dict(copy.deepcopy(result), scale_fit_stage=stage),
                manifest=dict(
                    initial_parameters=np.zeros(17).tolist(),
                    input_fingerprints={"beam": "same", "measurement": "same"},
                ),
            )
            for stage in ("profiled", "after_geometry")
        }

    def test_reject_different_data_masks_beams_or_starts(self):
        validate_comparison(self.cases())
        for key in ("observed_S22", "fitted_background", "eligible", "xy_m"):
            with self.subTest(key=key):
                cases = self.cases()
                cases["profiled"]["result"][key].flat[0] = 0 if key == "eligible" else 5
                with self.assertRaisesRegex(ValueError, "different"):
                    validate_comparison(cases)
        for key in ("input_fingerprints", "initial_parameters"):
            with self.subTest(key=key):
                cases = self.cases()
                if key == "input_fingerprints":
                    cases["profiled"]["manifest"][key]["beam"] = "other"
                else:
                    cases["profiled"]["manifest"][key][0] = 0.1
                with self.assertRaisesRegex(ValueError, "different"):
                    validate_comparison(cases)

    def test_nominal_rms_uses_each_policy_on_the_same_selected_frequencies(self):
        configurations = [dict(scale_mode=scale, quality_threshold=q, time_gate=False, geometry_mode="var")
                          for q in (.20, .30) for scale in ("during", "after")]
        cases = {"scale_during": {"scale_fit_stage": "profiled"},
                 "scale_after": {"scale_fit_stage": "after_geometry"}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "config/analysis_3d_notebooks.json").write_text(json.dumps(
                dict(cases=cases, configurations=configurations)))
            arrays = dict(frequency_hz=[20e9, 21e9, 22e9], eligible=[True, False, True])
            for case in cases.values():
                folder = root / comparison_directory(False, .30, "var") / case["scale_fit_stage"]
                (folder / "nominal_geometry").mkdir(parents=True)
                for path, factor in ((folder / "nominal_geometry", 1.), (folder, .5)):
                    np.savez(path / "disk_tilts_threads.npz", **arrays,
                             geometry_relative_residual=factor*np.array([1., 99., 3.]),
                             relative_residual=factor*np.array([.2, 80., .6]))
            grid = geometry_rms_grid(.30, root)
            self.assertEqual(set(grid), {(False, "after", "var"), (False, "during", "var")})
            for scale, rms in (("after", np.sqrt(5)), ("during", np.sqrt(.2))):
                np.testing.assert_allclose(grid[False, scale, "var"], (2, rms, rms/2))
            expanded = geometry_rms_grid(.30, root, geometry_modes=("var",), include_postfit_scale=True)
            self.assertEqual(set(expanded) - set(grid), {(False, "after_scaled", "var")})
            np.testing.assert_allclose(expanded[False, "after_scaled", "var"], (2, np.sqrt(.2), np.sqrt(.2)/2))
            np.testing.assert_allclose(expanded[False, "after", "var"], (2, np.sqrt(5), np.sqrt(5)/2))
            self.assertEqual(geometry_rms_grid(.30, root, geometry_modes=("tFix",), include_postfit_scale=True), {})
            np.savez(folder / "disk_tilts_threads.npz", frequency_hz=arrays["frequency_hz"],
                     eligible=[True, True, False])
            with self.assertRaisesRegex(ValueError, "frequency selection"):
                geometry_rms_grid(.30, root)

    def test_reject_different_search_budget_or_candidate_pool(self):
        cases = self.cases()
        for case in cases.values():
            case["manifest"]["search"] = dict(
                seed=1,
                samples=64,
                restarts=2,
                candidate_pool_sha256="same",
                loss_tie_tolerance=1e-8,
            )
        validate_comparison(cases)
        cases["profiled"]["manifest"]["search"]["candidate_pool_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "candidate_pool"):
            validate_comparison(cases)

    def test_production_start_uses_nominal_coordinates_not_fitted_coordinates(self):
        geometry = dict(
            nominal_disk_nearface_z_mm=[7.803, 17.656, 27.511],
            nominal_disk_slopes_mrad=[[0.01, -0.02], [0.03, 0.04], [0.05, -0.06]],
            nominal_thread_z_mm=[32.011, 23.0835, 13.2295, 3.9015],
            parameters=np.full(17, 999).tolist(),
        )
        q = nominal_parameters(geometry)
        np.testing.assert_array_equal(q[:3], 0)
        np.testing.assert_array_equal(q[9:], 0)
        np.testing.assert_array_equal(
            q[3:9], np.array(geometry["nominal_disk_slopes_mrad"]).ravel()
        )

    def test_sequential_scale_policies_retain_their_own_first_stage_endpoints(self):
        cases = self.cases()
        for i, (stage, case) in enumerate(cases.items()):
            shifts = np.linspace(-1.5, 0.5, 8) + i
            start = np.r_[np.zeros(9), shifts]
            case["manifest"].update(initial_parameters=start.tolist(),
                                    thread_fit=dict(scale_fit_stage=stage, endpoint_shifts_mm=shifts.tolist()))
            case["result"].update(geometry_mode="seq", thread_positions="fixed", parameters=start.copy())
            case["result"]["parameters"][0] += 0.2
        validate_comparison(cases)
        cases["after_geometry"]["result"]["parameters"][9:] = 0
        with self.assertRaises(AssertionError):
            validate_comparison(cases)


if __name__ == "__main__":
    unittest.main()
