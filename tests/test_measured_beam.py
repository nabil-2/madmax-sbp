"""Check raw-scan fitting, single-plane isolation and model-frequency preparation."""

import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from src.measured_beam import load_measured_beam
from src.analysis_3d_inputs import load_beam, prepare_beam


class MeasuredBeamTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.scan = root / "scan.hdf5"
        self.output = root / "beam.npz"
        # Unequal x/y lengths expose transposition; the other z planes have
        # deliberately different widths/centres so an average cannot pass.
        self.x = np.linspace(-.08, .08, 33)
        self.y = np.linspace(-.075, .075, 31)
        self.frequency = np.linspace(19.99e9, 20.03e9, 5)
        self.parameters = np.array([[.10+.01*k, .07+.005*k, -.012+.001*k, .02-.001*k]
                                    for k in range(5)])
        self.samples = np.empty((len(self.y), len(self.x), 3, 5), complex)
        xx, yy = np.meshgrid(self.x, self.y, indexing="xy")
        for iz in range(3):
            for k, p in enumerate(self.parameters):
                a, w, x0, y0 = p if iz == 2 else [.25, .04+.01*iz, .03, -.02]
                magnitude = a*np.exp(-((xx-x0)**2 + (yy-y0)**2)/w**2)
                self.samples[:, :, iz, k] = magnitude*np.exp(1j*(3*xx-2*yy+k))
        with h5py.File(self.scan, "w") as file:
            file.attrs["measurement_config"] = json.dumps({
                "frequencies": {"start": self.frequency[0], "stop": self.frequency[-1], "points": 5},
            })
            file.attrs["vna_config"] = json.dumps({"start": 18e9, "stop": 19e9, "points": 101})
            geometry = file.create_dataset("S11", shape=self.samples.shape)
            geometry.attrs["data_points"] = json.dumps({
                "x_axis": {"start": -80, "stop": 80, "stepsize": 5},
                "y_axis": {"start": -75, "stop": 75, "stepsize": 5},
                "z_axis": {"start": 0, "stop": 100, "stepsize": 50},
            })
            file["S31"] = self.samples

    def test_fit_uses_acquired_complex_samples_at_nearest_frequency(self):
        beam = load_measured_beam(self.scan, 20.015)
        self.assertEqual(beam["frequency_hz"], 20.01e9)
        self.assertEqual(beam["requested_frequency_hz"], 20.015e9)
        np.testing.assert_array_equal(beam["measured_S31"], self.samples[:, :, 2, 2].T)
        np.testing.assert_allclose(beam["x_m"], self.x, atol=1e-16)
        np.testing.assert_allclose(beam["y_m"], self.y, atol=1e-16)
        np.testing.assert_allclose(beam["fit_parameters"], self.parameters[2], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(beam["fitted_magnitude"], abs(beam["measured_S31"]), rtol=1e-9)

    def test_preparation_fits_only_one_plane_and_interpolates_only_in_frequency(self):
        frequencies = np.array([20e9, 20.005e9, 20.01e9, 20.025e9, 20.03e9])
        prepare_beam(self.scan, self.output, frequencies)
        beam = load_beam(self.output)
        np.testing.assert_array_equal(beam["measured_frequencies_hz"], self.frequency[1:])
        np.testing.assert_allclose(beam["measured_fit_parameters"], self.parameters[1:], rtol=1e-9, atol=1e-12)
        expected = np.column_stack([np.interp(frequencies, self.frequency, p) for p in self.parameters.T])
        np.testing.assert_allclose(beam["gaussian_parameters"], expected, rtol=1e-9, atol=1e-12)
        self.assertEqual(beam["scan_z_m"].item(), .1)
        self.assertNotIn("slice_parameters", beam)
        # Diagnostic and incident-field preparation must use exactly the same fit.
        diagnostic = load_measured_beam(self.scan, 20.01)
        np.testing.assert_allclose(diagnostic["fit_parameters"], beam["gaussian_parameters"][2], rtol=0, atol=0)

    def test_unacquired_plane_out_of_band_and_legacy_cache_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "z plane"):
            load_measured_beam(self.scan, 20.01, .075)
        with self.assertRaisesRegex(ValueError, "outside"):
            load_measured_beam(self.scan, 19.99)
        with self.assertRaisesRegex(ValueError, "z=100 mm"):
            prepare_beam(self.scan, self.output, [20e9], scan_z_m=.05)
        np.savez(self.output, frequencies_hz=[20e9], slice_parameters=np.zeros((1, 6, 4)))
        with self.assertRaisesRegex(ValueError, "legacy"):
            load_beam(self.output)


if __name__ == "__main__":
    unittest.main()
