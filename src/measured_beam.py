"""Fit round Gaussian magnitudes directly to the acquired S31 beam scan."""

import json

import h5py
import numpy as np
from scipy.optimize import least_squares

from .analysis_band import frequency_mask

BEAM_SCAN_Z_M = 0.10
BEAM_SOURCE = "raw_S31_single_plane_gaussian"


def _read_plane(scan_path, scan_z_m, frequency_GHz=None):
    """Read only one z plane; return complex samples ordered (frequency, x, y)."""
    with h5py.File(scan_path, "r") as scan:
        points = json.loads(scan["S11"].attrs["data_points"])
        # The acquisition metadata match S31; the separate VNA settings are stale.
        config = json.loads(scan.attrs["measurement_config"])["frequencies"]
        axes = []
        for name in ("x_axis", "y_axis", "z_axis"):
            spec = points[name]
            count = int(round((spec["stop"] - spec["start"]) / spec["stepsize"])) + 1
            axes.append(np.linspace(spec["start"], spec["stop"], count) * 1e-3)
        x, y, z = axes
        frequencies = np.linspace(config["start"], config["stop"], config["points"])
        plane = int(np.argmin(abs(z - scan_z_m)))
        if not np.isfinite(scan_z_m) or abs(z[plane] - scan_z_m) > 1e-9:
            raise ValueError("The requested z plane was not acquired in the beam scan.")
        expected = (len(y), len(x), len(z), len(frequencies))
        if scan["S31"].shape != expected:
            raise ValueError(f"Expected S31 axes (y, x, z, frequency) with shape {expected}.")
        keep = frequency_mask(frequencies)
        if frequency_GHz is None:
            indices = np.flatnonzero(keep)
        else:
            requested = float(frequency_GHz) * 1e9
            available = frequencies[keep]
            if not np.isfinite(requested) or not available[0] <= requested <= available[-1]:
                raise ValueError("The requested frequency lies outside the in-band raw beam scan.")
            indices = np.array([np.flatnonzero(keep)[np.argmin(abs(available-requested))]])
        measured = scan["S31"][:, :, plane, indices].transpose(2, 1, 0)
    return dict(frequency_hz=frequencies[indices], scan_z_m=float(z[plane]),
                x_m=x, y_m=y, measured_S31=measured)


def fit_beam_magnitude(x_m, y_m, measured_S31):
    """Unweighted least squares of |S31| = A exp(-r²/w²), with a free centre.

    Fit magnitude, rather than intensity or log magnitude. Keep the previous
    physical bounds: 30–180 mm radius, centre within ±300 mm, and 0 < A < 1.
    Phase is not fitted or supplied to the incident-field model.
    """
    x, y = np.meshgrid(x_m, y_m, indexing="ij")
    data = np.abs(measured_S31)
    if data.shape != x.shape or not np.all(np.isfinite(data)) or data.max() <= 0:
        raise ValueError("The beam fit needs finite, nonzero samples on the acquired x/y grid.")
    scale = float(data.max())
    peak = np.unravel_index(np.argmax(data), data.shape)
    initial = [min(scale, .99), .094, float(x[peak]), float(y[peak])]

    def residual(p):
        amplitude, width, x0, y0 = p
        return ((amplitude * np.exp(-((x-x0)**2 + (y-y0)**2) / width**2) - data) / scale).ravel()

    def jacobian(p):
        amplitude, width, x0, y0 = p
        dx, dy = x-x0, y-y0
        r2 = dx**2 + dy**2
        g = np.exp(-r2 / width**2)
        a = amplitude*g
        return np.column_stack([g.ravel(), (a*2*r2/width**3).ravel(),
                                (a*2*dx/width**2).ravel(), (a*2*dy/width**2).ravel()]) / scale

    fit = least_squares(residual, initial, jac=jacobian, x_scale="jac",
                        bounds=([0, .03, -.3, -.3], [1, .18, .3, .3]),
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success or np.any(fit.active_mask) or not np.all(np.isfinite(fit.x)):
        raise ValueError(f"The Gaussian beam fit failed or reached a parameter bound: {fit.message}")
    return fit.x


def fit_beam_scan(scan_path, scan_z_m=BEAM_SCAN_Z_M):
    """Fit each acquired 20–22 GHz frequency independently in one measured plane."""
    beam = _read_plane(scan_path, scan_z_m)
    beam["fit_parameters"] = np.array([
        fit_beam_magnitude(beam["x_m"], beam["y_m"], samples)
        for samples in beam["measured_S31"]
    ])
    return beam


def load_measured_beam(scan_path, frequency_GHz, scan_z_m=BEAM_SCAN_Z_M):
    """Load and fit one acquired S31 plane, with arrays ordered as (x, y).

    Select the nearest acquired in-band frequency; do not interpolate raw data.
    This is the same Gaussian fit used to prepare the incident model beam.
    """
    beam = _read_plane(scan_path, scan_z_m, frequency_GHz)
    beam["frequency_hz"] = float(beam["frequency_hz"][0])
    beam["requested_frequency_hz"] = float(frequency_GHz) * 1e9
    beam["measured_S31"] = beam["measured_S31"][0]
    parameters = fit_beam_magnitude(beam["x_m"], beam["y_m"], beam["measured_S31"])
    amplitude, width, x0, y0 = parameters
    beam["fit_parameters"] = parameters
    beam["fitted_magnitude"] = amplitude * np.exp(
        -((beam["x_m"][:, None]-x0)**2 + (beam["y_m"][None, :]-y0)**2) / width**2
    )
    return beam
