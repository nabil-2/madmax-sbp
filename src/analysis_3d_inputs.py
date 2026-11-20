"""Prepare measured complex S22 and the external measured magnitude beam.

The Gaussian line fits only select geometry-fit frequencies and provide
transverse diagnostics. They are never rotated into the 3D likelihood.
Measured S22 is retained unchanged unless optional wideband time gating is
requested. Both original and gated in-band samples are then retained.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import iv
from numpy.polynomial.legendre import leggauss
from .analysis_band import load_raw_traces, require_analysis_band, frequency_mask
from .measured_beam import BEAM_SCAN_Z_M, BEAM_SOURCE, fit_beam_scan
from .time_gating import apply_time_gate, preprocessing_metadata

EPS0 = 8.8541878128e-12
TRANSIENT_IDS = [73, 74, 192, 193, 194, 195]
# Switch for the transition-sample outliers above (a step on T0, a glitch on T2).
# False keeps every recorded sample in profile fits, backgrounds and the 3D likelihood;
# True restores the previous exclusion of TRANSIENT_IDS.
EXCLUDE_TRANSIENTS = False
BACKGROUND_METHOD = "fixed_first_last_five"
REFERENCE_POINTS_PER_END = 5


def endpoint_background(position_m, traces, points_per_end=REFERENCE_POINTS_PER_END):
    """Fit a complex line using only the first/last five valid scan points.

    Traces have axes (position, frequency). Return the interpolated background,
    reference-point mask and coefficients for [1, position/(0.1 m)].
    No illuminated data or model prediction enters this calculation.
    """
    position = np.asarray(position_m, float)
    traces = np.asarray(traces, complex)
    if len(position) < 2 * points_per_end:
        raise ValueError("Each thread needs five valid measurements at both ends.")
    order = np.argsort(position, kind="stable")
    reference = np.zeros(len(position), bool)
    reference[order[:points_per_end]] = True
    reference[order[-points_per_end:]] = True
    design = np.column_stack((np.ones(len(position)), position / 0.1))
    coefficients = np.linalg.lstsq(design[reference], traces[reference], rcond=None)[0]
    return design @ coefficients, reference, coefficients


def projection(u, y, p):
    """Original Gaussian quality diagnostic; nuisance terms are not the physical background."""
    center, width, curvature = p
    g = np.exp((-2 / width**2 + 1j * curvature) * (u - center) ** 2)
    design = np.column_stack([np.ones(len(u)), u, g])
    coeff = np.linalg.lstsq(design, y, rcond=None)[0]
    return design @ coeff, coeff


def fit_profile(u, y, start=None):
    """u=s/(0.1 m); field Gaussian 1/e radius = 0.1*width m."""
    y0 = np.mean(y)
    yy = y - y0
    scale = max(np.sqrt(np.mean(abs(yy) ** 2)), 1e-8)

    def resid(p):
        r = (projection(u, yy, p)[0] - yy) / scale
        return np.r_[r.real, r.imag]

    p0 = np.array([0.15, 0.9, 0.0]) if start is None else start
    fit = least_squares(
        resid,
        p0,
        bounds=([-1.1, 0.2, -8], [1.1, 2.2, 8]),
        max_nfev=70,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    pred, coeff = projection(u, yy, fit.x)
    # One independent default restart prevents frequency continuation trapping.
    if start is not None and np.linalg.norm(fit.fun) > 0.2:
        alt = least_squares(
            resid,
            [0.15, 0.9, 0],
            bounds=([-1.1, 0.2, -8], [1.1, 2.2, 8]),
            max_nfev=50,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
        if np.linalg.norm(alt.fun) < np.linalg.norm(fit.fun):
            fit = alt
            pred, coeff = projection(u, yy, fit.x)
    coeff[0] += y0
    pred += y0
    rms = np.sqrt(np.mean(abs(pred - y) ** 2))
    # Residual based quality measure includes model discrepancy, not just VNA noise.
    fraction = rms / max(abs(coeff[-1]), 1e-10)
    at_bound = bool(
        np.any(fit.x - [-1.1, 0.2, -8] < 1e-3)
        or np.any(np.array([1.1, 2.2, 8]) - fit.x < 1e-3)
    )
    return fit.x, coeff, rms, fraction, fit.success and not at_bound


def transverse_integral(
    amplitude, p, frequency, radius=0.15, bead_radius=0.001465, bead_epsilon=9.23
):
    """Conditional circular symmetric integral, including center offset.

    sqrt(DeltaGamma/K) gives Econv, not deconvolved E. A separate standing
    wave model using BOTH Mie coefficients is needed to recover E.
    """
    alpha = 4 * np.pi * bead_radius**3 * (bead_epsilon - 1) / (bead_epsilon + 2)
    kappa = 1j * 2 * np.pi * frequency * EPS0 * alpha / 4  # Pin=1 W
    center, width, curvature = p
    q = (1 / width**2 - 0.5j * curvature) / 0.1**2
    center *= 0.1
    nodes, weights = leggauss(64)
    r = (nodes + 1) * radius / 2
    area_integral = (
        2
        * np.pi
        * np.exp(-q * center**2)
        * np.sum(
            weights * radius / 2 * r * np.exp(-q * r**2) * iv(0, 2 * q * r * center)
        )
    )
    return np.sqrt(amplitude / kappa) * area_integral


def prepare_measurement(run_dir, output_file, exclude_transients=None, *, quality_threshold=0.20, time_gate=None):
    """Read measured S22 and calculate profile diagnostics and frequency quality.

    By default only 20–22 GHz enters preparation. With a TimeGate, filter the
    full raw complex sweep before cropping; the raw in-band values are saved
    separately. Filtering before the fixed endpoint fit is equivalent to
    filtering the baseline-subtracted response with the same linear gate.
    No additive template is subtracted
    from the measured reflection. With ``exclude_transients`` (default:
    ``EXCLUDE_TRANSIENTS``) the six recorded transition samples in
    ``TRANSIENT_IDS`` are omitted from profile fitting, backgrounds and the
    later 3D likelihood; otherwise every sample is kept. Complex affine backgrounds
    use exactly five valid points at each end and stay fixed in the geometry fit.
    The original Gaussian quality diagnostic retains its own nuisance terms;
    these never supply the physical background or background subtraction.
    """
    if not np.isfinite(quality_threshold) or quality_threshold <= 0:
        raise ValueError("The profile-quality threshold must be positive and finite.")
    run_dir = Path(run_dir)
    extra = dict(reflection_preprocessing="none", time_gate_enabled=False)
    if time_gate is None:
        frequency, raw = load_raw_traces(run_dir)
    else:
        full_frequency, full_raw = load_raw_traces(run_dir, full_band=True)
        keep = frequency_mask(full_frequency)
        extra = time_gate.metadata(full_frequency)
        extra["raw_observed_S22"] = full_raw[:, keep].copy()
        raw = apply_time_gate(full_raw, full_frequency, time_gate)[:, keep]
        frequency = full_frequency[keep]
    log = pd.read_csv(run_dir / "scan_log.csv")
    ids = np.array([json.loads(v)["trace_index"] for v in log.measurement_json])
    log = log.assign(trace_index=ids).sort_values("trace_index").reset_index(drop=True)
    np.testing.assert_array_equal(log.trace_index, np.arange(len(raw)))
    thread = log.sub_thread_index.to_numpy(dtype=int)
    xyz = log[["position_x_m", "position_y_m", "position_z_m"]].to_numpy()
    coord = log.position_m.to_numpy().copy()
    for t in range(4):
        q = np.flatnonzero(thread == t)
        coord[q] -= 0.5 * (coord[q[0]] + coord[q[-1]])
    if exclude_transients is None:
        exclude_transients = EXCLUDE_TRANSIENTS
    transient = np.isin(log.trace_index, TRANSIENT_IDS) & bool(exclude_transients)
    nf = len(frequency)
    params = np.empty((4, nf, 3))
    fits = np.empty((4, nf, 3), complex)
    quality = np.empty((nf, 4), bool)
    fit_valid = np.empty((nf, 4), bool)
    et = np.empty((nf, 4))
    background = np.empty_like(raw)
    reference_mask = np.zeros(len(raw), bool)
    background_coefficients = np.empty((4, nf, 2), complex)
    for t in range(4):
        q = np.flatnonzero((thread == t) & ~transient)
        u = coord[q] / 0.1
        baseline, reference, coefficients = endpoint_background(coord[q], raw[q])
        reference_mask[q] = reference
        all_points = thread == t
        design = np.column_stack((np.ones(all_points.sum()), coord[all_points] / 0.1))
        background[all_points] = design @ coefficients
        background_coefficients[t] = coefficients.T
        previous = None
        for k, f in enumerate(frequency):
            p, c, rms, fraction, ok = fit_profile(u, raw[q, k], previous)
            previous = p if ok else None
            params[t, k] = p
            fits[t, k] = c
            fit_valid[k, t] = ok
            quality[k, t] = ok and fraction < quality_threshold
            et[k, t] = abs(transverse_integral(c[2], p, f))
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        frequency_hz=frequency,
        ET_magnitude_Vm=et,
        profile_quality=quality,
        profile_fit_valid=fit_valid,
        profile_quality_threshold=float(quality_threshold),
        shared_fit_mask=quality[:, 1:].all(1),
        gaussian_parameters=params,
        gaussian_coefficients=fits,
        observed_S22=raw,
        **extra,
        trace_index=log.trace_index.to_numpy(),
        thread_index=thread,
        transverse_xyz_log_m=xyz,
        signed_line_m=coord,
        transient_trace_mask=transient,
        transients_excluded=bool(exclude_transients),
        fixed_background_S22=background,
        background_reference_mask=reference_mask,
        background_coefficients=background_coefficients,
        background_method=BACKGROUND_METHOD,
        reference_points_per_end=REFERENCE_POINTS_PER_END,
    )
    return output_file


def load_measurement(path):
    """Load raw or explicitly time-gated inputs, rejecting template correction."""
    with np.load(path, allow_pickle=False) as archive:
        if "observed_S22" not in archive or "reflection_preprocessing" not in archive:
            raise ValueError(
                "This 3D measurement input predates removal of the additive template "
                "correction. Regenerate it with prepare_measurement(run_dir, output_file)."
            )
        meta = preprocessing_metadata(archive)
        if meta["time_gate_enabled"] and (
            "raw_observed_S22" not in archive
            or archive["raw_observed_S22"].shape != archive["observed_S22"].shape
        ):
            raise ValueError("Time-gated inputs must retain matching original raw samples")
        if "background_method" not in archive or archive["background_method"].item() != BACKGROUND_METHOD:
            raise ValueError("Regenerate the 3D measurement input: backgrounds must use only the first and last five valid points.")
        return dict(archive)


def prepare_beam(scan_file, output_file, frequencies_hz, scan_z_m=BEAM_SCAN_Z_M):
    """Fit raw S31 magnitudes in the z=100 mm plane, then interpolate in frequency.

    Only acquired 20–22 GHz samples at this single z enter the fits. Keep the
    measured centres in the output; the receive model recentres this one
    Gaussian on the disk axis and normalizes its whole-plane power to 1 W.
    No fitted-profile CSV or multi-plane average is used.
    """
    f = np.asarray(frequencies_hz, dtype=float)
    require_analysis_band(f, "3D incident-beam frequencies")
    if np.any(np.diff(f) <= 0):
        raise ValueError("Incident-beam frequencies must be strictly increasing.")
    if not np.isclose(scan_z_m, BEAM_SCAN_Z_M, rtol=0, atol=1e-9):
        raise ValueError("The 3D incident beam uses only the z=100 mm scan plane.")
    measured = fit_beam_scan(scan_file, scan_z_m)
    acquired = measured["frequency_hz"]
    if f.min() < acquired[0] or f.max() > acquired[-1]:
        raise ValueError("Requested frequencies exceed the acquired in-band beam range.")
    parameters = measured["fit_parameters"]
    interpolated = np.column_stack([np.interp(f, acquired, p) for p in parameters.T])
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_file, frequencies_hz=f, scan_z_m=measured["scan_z_m"],
             gaussian_parameters=interpolated, beam_source=BEAM_SOURCE,
             measurement_file=str(Path(scan_file)),
             measured_frequencies_hz=acquired, measured_fit_parameters=parameters)
    return output_file


def load_beam(path):
    """Require the single-plane raw-scan product; reject legacy CSV beam caches."""
    with np.load(path, allow_pickle=False) as archive:
        if ("beam_source" not in archive or archive["beam_source"].item() != BEAM_SOURCE
                or "gaussian_parameters" not in archive):
            raise ValueError("Regenerate the incident beam from the raw S31 scan with prepare_beam; "
                             "legacy fitted-profile and multi-plane caches are not supported.")
        beam = dict(archive)
    require_analysis_band(beam["frequencies_hz"], "3D incident-beam input")
    parameters = beam["gaussian_parameters"]
    if (parameters.shape != (len(beam["frequencies_hz"]), 4)
            or not np.all(np.isfinite(parameters))
            or np.any(parameters[:, :2] <= 0)
            or not np.isclose(beam["scan_z_m"].item(), BEAM_SCAN_Z_M, rtol=0, atol=1e-9)):
        raise ValueError("Expected one finite Gaussian per frequency from the z=100 mm raw scan.")
    return beam
