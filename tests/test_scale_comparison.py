"""Keep the two-method scientific comparison matched."""

import copy
import unittest
import numpy as np
from src.analysis_3d_comparison import validate_comparison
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


if __name__ == "__main__":
    unittest.main()
