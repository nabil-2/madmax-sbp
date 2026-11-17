"""Source provenance and the Python-to-Julia physics boundary."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from src.bead_response import bead_factors
from src.julia_physics import request


class JuliaSourceTests(unittest.TestCase):
    def test_selected_backend_is_reported_and_explicit_requests_are_honoured(self):
        import os
        from src.julia_physics import backend_info

        info = backend_info()
        self.assertIn(info["backend"], {"cpu", "cuda"})
        self.assertGreaterEqual(info["threads"], 1)
        self.assertTrue(info["device"])
        requested = os.environ.get("MADMAX_SBP_BACKEND", "auto")
        if requested != "auto":
            self.assertEqual(info["backend"], requested)

    def test_copied_sources_match_recorded_hashes(self):
        root = Path(__file__).resolve().parents[1] / "src/julia_physics"
        manifest = json.loads((root / "SOURCES.json").read_text())
        for name, source in manifest["files"].items():
            with self.subTest(name=name):
                self.assertEqual(
                    hashlib.sha256((root / name).read_bytes()).hexdigest(),
                    source["sha256"],
                )
        expression = next(
            line.strip()
            for line in (root / "madbead/local_response.jl").read_text().splitlines()
            if line.strip().startswith("E2_sub =")
        )
        self.assertIn(expression, (root / "madbead/field_1D_physics.jl").read_text())

    def test_mie_factors_have_static_limit_and_keep_multidimensional_shape(self):
        frequency = np.array([[1e7, 1.1e7], [1.2e7, 1.3e7]])
        de, dc = bead_factors(frequency, order=3)
        self.assertEqual(de.shape, frequency.shape)
        np.testing.assert_allclose(de, 1, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(dc, 1, rtol=1e-6, atol=1e-6)

    def test_1d_fields_and_integrals_keep_previous_coordinates_and_phase(self):
        from src.full_bead_model import evaluate_full_model

        path = Path(__file__).parent / "fixtures/madbead_1d_reference.npz"
        with np.load(path, allow_pickle=False) as reference:
            records = json.loads(reference["records"].item())
            for i, record in enumerate(records):
                with self.subTest(
                    frequency=record["frequency"], parameters=record["parameters"]
                ):
                    value = evaluate_full_model(
                        record["frequency"], reference["z"], record["parameters"]
                    )
                    np.testing.assert_allclose(
                        value.field[:, 0],
                        reference["fields"][i],
                        rtol=2e-10,
                        atol=2e-10,
                    )
                    np.testing.assert_allclose(
                        value.bead_magnitude[:, 0],
                        reference["beads"][i],
                        rtol=2e-10,
                        atol=2e-10,
                        equal_nan=True,
                    )
                    np.testing.assert_allclose(
                        value.integral[0],
                        reference["integrals"][i],
                        rtol=2e-10,
                        atol=2e-10,
                    )

    def test_julia_errors_are_visible_and_do_not_corrupt_the_next_request(self):
        with self.assertRaisesRegex(RuntimeError, "Unknown command"):
            request("deliberately_unknown")
        de, dc = bead_factors([20.825e9])
        self.assertTrue(np.isfinite(de).all() and np.isfinite(dc).all())


if __name__ == "__main__":
    unittest.main()
