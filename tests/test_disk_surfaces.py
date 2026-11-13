"""Physical face assignment and continuous clearance bounds."""

import unittest

import numpy as np

from src.disk_surfaces import DiskSurfaces, SURFACE_DIRECTORY


class MeasuredFaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surfaces = DiskSurfaces()

    def test_assignment_orientation_and_map_origin(self):
        for d, measured in enumerate((2, 3, 1)):
            for side, letter, sign in ((0, "A", -1), (1, "B", 1)):
                raw = np.loadtxt(SURFACE_DIRECTORY / f"alignedDisk{measured}_{letter}_25e-1mm_concave.txt")
                expected = sign * raw[199, 199] * 1e-3
                np.testing.assert_allclose(self.surfaces.evaluate(d, side, [[0, 0]]), expected)
                half_step = sign * (raw[199, 199] + raw[200, 199]) / 2 * 1e-3
                np.testing.assert_allclose(self.surfaces.evaluate(d, side, [[0.00125, 0]]), half_step)

    def test_positive_measured_thickness_and_rigid_motion(self):
        axis = np.linspace(-.15, .15, 121)
        X, Y = np.meshgrid(axis, axis, indexing="ij")
        use = X**2 + Y**2 <= .15**2
        reference = np.array([.008, .018, .028])
        slopes = np.array([[.003, -.002], [-.004, .001], [.005, -.005]])
        faces = self.surfaces.face_positions(reference, slopes, axis, axis)
        shapes = self.surfaces.on_grid(axis, axis)
        np.testing.assert_allclose(faces[:, 1] - faces[:, 0], .001 + shapes[:, 1] - shapes[:, 0])
        self.assertGreater(float(np.min((faces[:, 1] - faces[:, 0])[:, use])), 0)
        np.testing.assert_allclose(faces[:, 0] - shapes[:, 0], reference[:, None, None] + slopes[:, 0, None, None]*X + slopes[:, 1, None, None]*Y)
        bounds = self.surfaces.aperture_bounds(reference, slopes)
        for d in range(3):
            for side in range(2):
                self.assertGreaterEqual(float(faces[d, side][use].min()), bounds[d, side, 0])
                self.assertLessEqual(float(faces[d, side][use].max()), bounds[d, side, 1])

    def test_bernstein_bounds_cover_every_point_between_scan_samples(self):
        endpoints = np.array([[-.14, -.03], [.14, .06]])
        segments = self.surfaces.chord_segments(endpoints, [0, 1])
        for d in range(3):
            for side in range(2):
                coefficients = self.surfaces.chord_bernstein_heights(d, side, endpoints, segments)
                for v, h in zip(segments, coefficients):
                    t = np.linspace(0, 1, 11)
                    fraction = v[0] + (v[2] - v[0])*t
                    xy = endpoints[0] + fraction[:, None]*(endpoints[1]-endpoints[0])
                    actual = self.surfaces.evaluate(d, side, xy)
                    reconstructed = h[0]*(1-t)**2 + 2*h[1]*t*(1-t) + h[2]*t**2
                    np.testing.assert_allclose(actual, reconstructed, rtol=1e-12, atol=1e-15)
                    self.assertGreaterEqual(float(actual.min()), float(h.min())-1e-15)
                    self.assertLessEqual(float(actual.max()), float(h.max())+1e-15)


if __name__ == "__main__":
    unittest.main()
