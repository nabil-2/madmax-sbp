"""Fit disk shifts/tilts and straight thread endpoint heights to complex S22.

Geometry is fitted across selected frequencies. Choose a unit-scale geometry
objective (default) or analytically profile a common complex scale per frequency.
Both modes report the scale at the final fixed geometry.
Each thread's affine background is fixed from five measured points at each end,
before the model is evaluated.
No radial rotation or Gaussian field is fed to the receive-field model.
"""

from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from .geometry_modes import FREE_PARAMETERS, THREAD_POSITION_MODES, geometry_mode as resolve_geometry_mode
from .receive_field import NOM_DISKS_MM, NOM_THREADS_MM
from .tilted_disks import TiltedReceiveModel, FORWARD_MODEL
from .exterior_field import ExteriorLineEvaluator, GapLineEvaluator
from .analysis_band import require_analysis_band
from .analysis_3d_inputs import BACKGROUND_METHOD, load_measurement

NOM_Z_MM = np.r_[32.011, NOM_THREADS_MM]
APERTURE_TREATMENT = "full_grid_bead_response"
LEGACY_APERTURE_TREATMENT = "all_threads_disk_aperture"
NAMES = (
    [f"D{j}_dz_mm" for j in (1, 2, 3)]
    + [f"D{j}_slope_{a}_mrad" for j in (1, 2, 3) for a in ("x", "y")]
    + [f"T{j}_{a}_dz_mm" for j in range(4) for a in ("A", "B")]
)


SCALE_FIT_STAGES = ("after_geometry", "profiled")


def validate_thread_positions(mode):
    if mode not in THREAD_POSITION_MODES:
        raise ValueError(f"thread_positions must be one of {THREAD_POSITION_MODES}")
    return mode


def nominal_parameters(geometry=None):
    """Disk shifts, absolute slopes, and endpoint shifts for the measured nominal setup."""
    if geometry is None:
        geometry = json.loads((Path(__file__).resolve().parents[1] / "config/full_tilt_geometry.json").read_text())
    q = np.zeros(17)
    q[:3] = np.asarray(geometry["nominal_disk_nearface_z_mm"]) - NOM_DISKS_MM
    q[3:9] = np.asarray(geometry["nominal_disk_slopes_mrad"]).ravel()
    q[9:] = np.repeat(np.asarray(geometry["nominal_thread_z_mm"]) - NOM_Z_MM, 2)
    return q


def validate_scale_fit_stage(stage):
    if stage not in SCALE_FIT_STAGES:
        raise ValueError(f"scale_fit_stage must be one of {SCALE_FIT_STAGES}")
    return stage


def fit_complex_scale(template, measured):
    """Analytic complex least squares; used in-loop only in explicit profiled mode."""
    denominator = np.sum(abs(template) ** 2, axis=1)
    if np.any(denominator <= 0):
        raise ValueError("Zero post-geometry scale denominator")
    return np.sum(template.conj() * measured, axis=1) / denominator


def clipped_segment(xy, radius):
    """Fractions delimiting the entire line inside an expanded disk footprint."""
    a, b = xy
    v = b - a
    roots = np.roots([v @ v, 2 * a @ v, a @ a - radius**2])
    roots = np.sort(roots[np.isreal(roots)].real)
    if len(roots) != 2 or roots[1] < 0 or roots[0] > 1:
        return []
    return [max(0.0, roots[0]), min(1.0, roots[1])]


class EndpointFitProblem:
    def __init__(
        self,
        bank,
        measurement_path,
        beam_path,
        fit_threads=(0, 1, 2, 3),
        tilt_bound=5.0,
        endpoint_bound=2.0,
        clearance_margin_mm=0.0,
        thread_positions=None,
        geometry_mode=None,
        nominal_geometry=None,
        fixed_thread_shifts_mm=None,
    ):
        self.bank = Path(bank)
        data = load_measurement(measurement_path)
        from .time_gating import preprocessing_metadata
        self.preprocessing_metadata = preprocessing_metadata(data)
        self.profile_quality_threshold = float(data.get("profile_quality_threshold", 0.20))
        self.model = TiltedReceiveModel(bank, beam_path=beam_path)
        self.f = self.model.f
        self.fit_threads = tuple(fit_threads)
        self.tilt_bound = tilt_bound
        self.geometry_mode = resolve_geometry_mode(geometry_mode, thread_positions)
        self.thread_positions = "fixed" if self.geometry_mode in ("tFix", "seq") else "variable"
        self.free_indices = list(FREE_PARAMETERS[self.geometry_mode])
        self.nominal = nominal_parameters(nominal_geometry)
        if self.geometry_mode == "seq":
            shifts = np.asarray(fixed_thread_shifts_mm, dtype=float)
            if shifts.shape != (8,) or not np.all(np.isfinite(shifts)) or np.any(abs(shifts) > endpoint_bound + 1e-8):
                raise ValueError("seq requires eight physical thread endpoint shifts from the dFix stage")
            self.nominal[9:] = shifts
        elif fixed_thread_shifts_mm is not None:
            raise ValueError("Only seq takes endpoint shifts from a previous fit")
        self._fixed_disk_solution = None
        self.endpoint_bound = 0.0 if self.thread_positions == "fixed" else endpoint_bound
        self.clearance_margin_mm = float(clearance_margin_mm)
        require_analysis_band(data["frequency_hz"], "3D measurement input")
        ix = np.searchsorted(data["frequency_hz"], self.f)
        np.testing.assert_array_equal(data["frequency_hz"][ix], self.f)
        self.eligible = data["shared_fit_mask"][ix]
        self.missing_fit_frequencies = np.setdiff1d(
            data["frequency_hz"][data["shared_fit_mask"]], self.f
        )
        m = self.model
        self.lines = []
        for t in range(4):
            take = (data["thread_index"] == t) & ~data["transient_trace_mask"]
            xy = data["transverse_xyz_log_m"][take, :2]
            # Report which points lie over the disks; sample the entire path.
            inside_aperture = np.sum(xy**2, axis=1) <= m.radius**2
            u = data["signed_line_m"][take]
            endpoints = xy[[np.argmin(u), np.argmax(u)]]
            fraction = (u - u.min()) / (u.max() - u.min())
            weights = np.column_stack([1 - fraction, fraction])
            np.testing.assert_allclose(weights @ endpoints, xy, atol=1e-14)
            y = data["observed_S22"][take][:, ix].T
            background = data["fixed_background_S22"][take][:, ix].T
            self.lines.append(
                dict(
                    thread=t,
                    xy=xy,
                    u=u,
                    weights=weights,
                    endpoint_xy=endpoints,
                    inside_aperture=inside_aperture,
                    y=y,
                    raw_y=data.get("raw_observed_S22", data["observed_S22"])[take][:, ix].T,
                    yp=y - background,
                    background=background,
                    background_reference_mask=data["background_reference_mask"][take],
                    trace_index=data["trace_index"][take],
                )
            )
        self.alpha = 4 * np.pi * 0.001465**3 * (9.23 - 1) / (9.23 + 2)
        self.kappa = 1j * 2 * np.pi * self.f * 8.8541878128e-12 * self.alpha / 4
        self.exterior = ExteriorLineEvaluator(m, self.lines[0]["xy"])
        self.gaps = {
            t: GapLineEvaluator(m, self.lines[t]["xy"], region=7-2*t)
            for t in (1, 2, 3)
        }
        self._geometry_constraints()
        self.calls = 0

    def _geometry_constraints(self):
        rows = []
        lower = []
        meta = []
        # A bilinear map restricted to a straight chord is quadratic in each
        # map cell. Its three Bernstein coefficients bound the entire segment.
        # The fitted path and rigid tilt remain affine, so all constraints are
        # linear in the 17 geometry parameters, including between samples.
        surfaces = self.model.surfaces
        factors = surfaces.normal_factors(np.full((3, 2), self.tilt_bound * 0.001))
        required = []
        above = {1: 2, 2: 1, 3: 0}
        below = {0: 2, 1: 1, 2: 0}
        for t, line in enumerate(self.lines):
            bounds = clipped_segment(line["endpoint_xy"], 0.15 + 0.001465)
            segments = surfaces.chord_segments(line["endpoint_xy"], bounds)
            fractions = segments.ravel()
            fixed = {}
            if t in above:
                fixed[(above[t], 0)] = surfaces.chord_bernstein_heights(
                    above[t], 0, line["endpoint_xy"], segments
                ).ravel() * 1000
            if t in below:
                fixed[(below[t], 1)] = surfaces.chord_bernstein_heights(
                    below[t], 1, line["endpoint_xy"], segments
                ).ravel() * 1000
            for index, fraction in enumerate(fractions):
                weight = np.array([1 - fraction, fraction])
                x, y = weight @ line["endpoint_xy"]
                for sign, j in [(1, above[t])] if t in above else []:
                    r = np.zeros(17)
                    r[j] = sign
                    r[3 + 2 * j : 5 + 2 * j] = sign * np.array([x, y])
                    r[9 + 2 * t : 11 + 2 * t] = -sign * weight
                    rows.append(r)
                    rb = (1.465 + self.clearance_margin_mm) * factors[j, 0]
                    required.append(rb)
                    lower.append(rb - (NOM_DISKS_MM[j] - NOM_Z_MM[t]) - fixed[(j, 0)][index])
                    meta.append((t, j, "above", fraction))
                for sign, j in [(-1, below[t])] if t in below else []:
                    r = np.zeros(17)
                    r[j] = sign
                    r[3 + 2 * j : 5 + 2 * j] = sign * np.array([x, y])
                    r[9 + 2 * t : 11 + 2 * t] = -sign * weight
                    rows.append(r)
                    rb = (1.465 + self.clearance_margin_mm) * factors[j, 1]
                    required.append(rb)
                    lower.append(rb - (NOM_Z_MM[t] - NOM_DISKS_MM[j] - 1) + fixed[(j, 1)][index])
                    meta.append((t, j, "below", fraction))
        self.clear_A = np.asarray(rows)
        self.clear_lower = np.asarray(lower)
        self.clear_meta = meta
        self.clear_rb = np.asarray(required)
        self.gap_A = np.zeros((3, 17))
        self.gap_A[:, :3] = [[1, 0, 0], [-1, 1, 0], [0, -1, 1]]
        # Both directional fields propagate positive distances along z from
        # their horizontal reference planes. No z-interpolation interval is used.
        rows = []
        lo = []
        hi = []
        for t in range(4):
            for endpoint in range(2):
                if t == 0:
                    row = np.zeros(17)
                    row[2] = -1
                    row[9 + endpoint] = 1
                    nominal = NOM_Z_MM[0] - NOM_DISKS_MM[2] - 1
                    rows.append(row)
                    lo.append(0.5 - nominal)
                    hi.append(np.inf)
                else:
                    j = 3 - t
                    row = np.zeros(17)
                    row[j] = 1
                    row[9 + 2 * t + endpoint] = -1
                    nominal = NOM_DISKS_MM[j] - NOM_Z_MM[t]
                    rows.append(row)
                    lo.append(0.05 - nominal)
                    hi.append(np.inf)
                    row = np.zeros(17)
                    row[9 + 2 * t + endpoint] = 1
                    nominal = NOM_Z_MM[t]
                    if j > 0:
                        row[j - 1] = -1
                        nominal -= NOM_DISKS_MM[j - 1] + 1
                    rows.append(row)
                    lo.append(
                        (1.465 + self.clearance_margin_mm if t == 3 else 0.05) - nominal
                    )
                    hi.append(np.inf)
        self.domain_A = np.asarray(rows)
        self.domain_lo = np.asarray(lo)
        self.domain_hi = np.asarray(hi)

    def constraints(self):
        return [
            LinearConstraint(self.clear_A, self.clear_lower, np.inf),
            LinearConstraint(self.gap_A, -2.0, 2.0),
            LinearConstraint(self.domain_A, self.domain_lo, self.domain_hi),
        ]

    def bounds(self):
        bounds = (
            [(-2, 2), (-4, 4), (-6, 6)]
            + [(-self.tilt_bound, self.tilt_bound)] * 6
            + [(-self.endpoint_bound, self.endpoint_bound)] * 8
        )
        if self.geometry_mode == "dFix":
            bounds[:9] = [(value, value) for value in self.nominal[:9]]
        if self.thread_positions == "fixed":
            bounds[9:] = [(value, value) for value in self.nominal[9:]]
        return bounds

    def feasible(self, q, tol=1e-6):
        bounds = np.asarray(self.bounds())
        return bool(
            np.min(self.clear_A @ q - self.clear_lower) >= -tol
            and np.max(abs(self.gap_A @ q)) <= 2 + tol
            and np.all(self.domain_A @ q >= self.domain_lo - tol)
            and np.all(self.domain_A @ q <= self.domain_hi + tol)
            and np.all(q >= bounds[:, 0] - tol)
            and np.all(q <= bounds[:, 1] + tol)
        )

    def clearance(self, q):
        vertical = self.clear_A @ q - self.clear_lower + self.clear_rb
        slopes = q[3:9].reshape(3, 2) * 0.001
        factors = self.model.surfaces.normal_factors(slopes)
        norms = np.array([factors[j, 0 if side == "above" else 1]
                          for t, j, side, a in self.clear_meta])
        return float(min(np.min(vertical / norms), np.min(NOM_Z_MM[3] + q[15:17])))

    def evaluate(self, q, *, fit_scale=False):
        """Evaluate a geometry with either unit scale or explicit scale profiling."""
        q = np.asarray(q)
        if self.thread_positions == "fixed" and not np.array_equal(q[9:], self.nominal[9:]):
            raise ValueError("Fixed-thread geometry requires the prescribed endpoint shifts exactly")
        m = self.model
        if self.geometry_mode == "dFix" and not np.array_equal(q[:9], self.nominal[:9]):
            raise ValueError("Fixed-disk geometry requires nominal disk positions and slopes")
        sol = self._fixed_disk_solution
        if sol is None:
            sol = m.solve_tilted(NOM_DISKS_MM + q[:3], q[3:9].reshape(3, 2) * 0.001)
            if self.geometry_mode == "dFix":
                self._fixed_disk_solution = sol
        endpoints = NOM_Z_MM[:, None] + q[9:].reshape(4, 2)
        waves = []
        templates = []
        projected = []
        zs = []
        for t, line in enumerate(self.lines):
            z = (line["weights"] @ endpoints[t]) * 0.001
            zs.append(z)
            if t == 0:
                wave = self.exterior.waves(
                    sol, z - sol["disks_m"][2] - 0.001
                )
            else:
                high = 3 - t
                low = high - 1
                dr = sol["disks_m"][high] - z
                dl = z - (sol["disks_m"][low] + 0.001 if low >= 0 else 0.0)
                wave = self.gaps[t].waves(sol, dr, dl)
            _, Q, _ = m.finite_bead_field(wave)
            template = np.conj(self.kappa[:, None] * Q)
            waves.append(wave)
            templates.append(template)
            projected.append(template)
        pp = np.concatenate([projected[t] for t in self.fit_threads], axis=1)
        yp = np.concatenate([self.lines[t]["yp"] for t in self.fit_threads], axis=1)
        norm = np.linalg.norm(yp, axis=1)
        geometry_relative = np.linalg.norm(pp - yp, axis=1) / norm
        coef = fit_complex_scale(pp, yp) if fit_scale else np.ones(len(self.f), complex)
        residual = (coef[:, None] * pp - yp) / norm[:, None]
        relative = np.linalg.norm(residual, axis=1)
        all_pp = np.concatenate(projected, axis=1)
        all_yp = np.concatenate([l["yp"] for l in self.lines], axis=1)
        interior_pp = np.concatenate(projected[1:], axis=1)
        interior_yp = np.concatenate([l["yp"] for l in self.lines[1:]], axis=1)
        interior_c = (
            fit_complex_scale(interior_pp, interior_yp)
            if fit_scale else np.ones(len(self.f), complex)
        )
        interior_shared = np.linalg.norm(
            coef[:, None] * interior_pp - interior_yp, axis=1
        ) / np.linalg.norm(interior_yp, axis=1)
        interior_reprofiled = np.linalg.norm(
            interior_c[:, None] * interior_pp - interior_yp, axis=1
        ) / np.linalg.norm(interior_yp, axis=1)
        all_relative = np.linalg.norm(
            coef[:, None] * all_pp - all_yp, axis=1
        ) / np.linalg.norm(all_yp, axis=1)
        predictions = []
        backgrounds = []
        rms = []
        relative_by_thread = []
        for line, template, pt in zip(self.lines, templates, projected):
            signal = coef[:, None] * template
            background = line["background"]
            pred = signal + background
            predictions.append(pred)
            backgrounds.append(background)
            rms.append(np.sqrt(np.mean(abs(pred - line["y"]) ** 2, axis=1)))
            relative_by_thread.append(
                np.linalg.norm(coef[:, None] * pt - line["yp"], axis=1)
                / np.linalg.norm(line["yp"], axis=1)
            )
        result = dict(
            solution=sol,
            coefficient=coef,
            scale_fitted=bool(fit_scale),
            geometry_relative_residual=geometry_relative,
            geometry_pooled=float(np.sqrt(np.mean(geometry_relative[self.eligible] ** 2))),
            relative_residual=relative,
            pooled=float(np.sqrt(np.mean(relative[self.eligible] ** 2))),
            beta2=abs(coef) * sol["beta_received"],
            predicted=np.concatenate(predictions, axis=1),
            background=np.concatenate(backgrounds, axis=1),
            template=np.concatenate(templates, axis=1),
            raw_rms_by_thread=np.asarray(rms).T,
            relative_by_thread=np.asarray(relative_by_thread).T,
            residual_vectors=residual,
            all_relative=all_relative,
            interior_shared=interior_shared,
            interior_reprofiled=interior_reprofiled,
            interior_coefficient=interior_c,
            waves=np.concatenate(waves, axis=1),
            z_m=np.concatenate(zs),
        )
        self.calls += 1
        return result

    def loss(self, q, *, scale_fit_stage="after_geometry"):
        validate_scale_fit_stage(scale_fit_stage)
        try:
            profiled = scale_fit_stage == "profiled"
            result = self.evaluate(q, fit_scale=profiled)
            value = result["pooled" if profiled else "geometry_pooled"] ** 2
            return value if np.isfinite(value) else 1e3
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return 1e3


def summarize(p, q, details):
    stage = validate_scale_fit_stage(details.get("scale_fit_stage", "after_geometry"))
    profiled = stage == "profiled"
    policy = "profiled_complex" if profiled else "fixed_unity"
    r = p.evaluate(q, fit_scale=True)
    fit_rms = r["pooled"] if profiled else r["geometry_pooled"]
    objective = (
        "Minimize normalized complex residual after analytically profiling one shared complex c_nu at each trial geometry."
        if profiled else
        "Compare measured complex bead response to the absolute simulated response with c_nu=1; fit c_nu after geometry is fixed."
    )
    s = r["solution"]
    slopes = q[3:9].reshape(3, 2)
    ends = NOM_Z_MM[:, None] + q[9:].reshape(4, 2)
    energy = np.asarray([np.sum(abs(line["yp"]) ** 2, axis=1) for line in p.lines]).T
    energy_fraction = energy / energy.sum(axis=1, keepdims=True)
    local = {}
    for frequency in (20.795, 20.820, 20.825, 21.0):
        hits = np.flatnonzero(abs(p.f - frequency * 1e9) < 1)
        if not len(hits):
            continue
        k = hits[0]
        c = r["coefficient"][k]
        local[f"{frequency:.3f}"] = dict(
            frequency_hz=float(p.f[k]),
            beta2_conditional=float(r["beta2"][k]),
            relative_raw_residual=float(r["relative_residual"][k]),
            relative_residual_after_scale=float(r["relative_residual"][k]),
            relative_residual_unscaled=float(r["geometry_relative_residual"][k]),
            all_thread_residual=float(r["all_relative"][k]),
            interior_shared_scale_residual=float(r["interior_shared"][k]),
            interior_reprofiled_scale_residual=float(r["interior_reprofiled"][k]),
            relative_residual_by_thread=r["relative_by_thread"][k].tolist(),
            projected_signal_energy_fraction_by_thread=energy_fraction[k].tolist(),
            quadratic_scale_complex=[float(c.real), float(c.imag)],
            incident_power_scale=float(abs(c)),
            beta2_received_geometry_only=float(s["beta_received"][k]),
            beta2_total_geometry_only=float(s["beta_total"][k]),
        )
    pooled = lambda a: float(np.sqrt(np.mean(a[p.eligible] ** 2)))
    rec = dict(
        family="disk_tilts_threads",
        geometry_mode=p.geometry_mode,
        thread_positions=p.thread_positions,
        geometry_parameter_count=len(p.free_indices),
        fitted_parameter_order=([NAMES[i] for i in p.free_indices]
                                if details.get("geometry_refitted", False) else []),
        fitted_parameter_count=(len(p.free_indices)
                                if details.get("geometry_refitted", False) else 0),
        parameter_order=NAMES,
        parameters=q.tolist(),
        fit_observable="Measured complex S22 on each fitted physical scan chord, with pointwise z along the straight thread.",
        reflection_preprocessing=p.preprocessing_metadata["reflection_preprocessing"],
        aperture_treatment=APERTURE_TREATMENT,
        aperture_description="All retained samples use the native propagated grid fields and the same finite-bead response, inside and outside the disk radius. The finite disk aperture remains in stack propagation and source construction.",
        background_method=BACKGROUND_METHOD,
        reference_points_per_end=5,
        background_reference_trace_indices_by_thread={str(line["thread"]): line["trace_index"][line["background_reference_mask"]].tolist() for line in p.lines},
        background_description="Per thread and frequency, a complex straight line is fitted only to the first and last five valid points, then interpolated and held fixed during every profile and geometry fit.",
        geometry_refitted=bool(details.get("geometry_refitted", False)),
        fit_threads=list(p.fit_threads),
        held_out_threads=[t for t in range(4) if t not in p.fit_threads],
        geometry_frequency_count=int(sum(p.eligible)),
        profile_quality_threshold=p.profile_quality_threshold,
        disk_nearface_z_mm=(NOM_DISKS_MM + q[:3]).tolist(),
        disk_reference_nearface_z_mm=(NOM_DISKS_MM + q[:3]).tolist(),
        disk_measured_surface_order=[2, 3, 1],
        disk_surface_sha256=p.model.surfaces.fingerprint,
        disk_surface_axis_index_zero_based=p.model.surfaces.axis_index.tolist(),
        measured_disk_surfaces=True,
        disk_shifts_mm=q[:3].tolist(),
        disk_slopes_mrad=slopes.tolist(),
        disk_tilt_magnitude_mrad=(
            1000 * np.arctan(np.linalg.norm(slopes, axis=1) * 0.001)
        ).tolist(),
        gaps_mm=np.r_[
            NOM_DISKS_MM[0] + q[0], np.diff(NOM_DISKS_MM + q[:3]) - 1
        ].tolist(),
        thread_endpoint_z_mm=ends.tolist(),
        thread_endpoint_shifts_mm=q[9:].reshape(4, 2).tolist(),
        thread_endpoint_xy_m=[line["endpoint_xy"].tolist() for line in p.lines],
        thread_midpoint_z_mm=ends.mean(axis=1).tolist(),
        thread_end_to_end_delta_z_mm=np.diff(ends, axis=1).ravel().tolist(),
        thread_slope_mrad=[
            float(
                np.diff(ends[t])[0]
                / np.linalg.norm(line["endpoint_xy"][1] - line["endpoint_xy"][0])
            )
            for t, line in enumerate(p.lines)
        ],
        endpoint_definition="A=min and B=max retained signed scan coordinate; actual recorded XY endpoints, not measured mechanical supports.",
        thread_shape=("Straight thread with fixed endpoint positions during the disk fit."
                      if p.thread_positions == "fixed" else
                      "Straight linear interpolation between two independently fitted endpoint z positions; no sag or xy motion."),
        thread_endpoint_shift_bound_mm=p.endpoint_bound,
        pooled_relative_rms=fit_rms,
        unscaled_pooled_relative_rms=r["geometry_pooled"],
        geometry_fit_relative_rms=fit_rms,
        geometry_fit_scale=policy,
        scale_fit_stage=stage,
        postfit_scaled_pooled_relative_rms=r["pooled"],
        pooled_all_thread_residual=pooled(r["all_relative"]),
        pooled_interior_shared_scale_residual=pooled(r["interior_shared"]),
        pooled_interior_reprofiled_scale_residual=pooled(r["interior_reprofiled"]),
        geometry_objective=objective,
        residual_weighting="Equal weight per selected frequency after normalizing by the combined endpoint-background-subtracted measured signal norm; within each frequency raw complex samples have equal absolute weight, so strong threads dominate. Per-thread relative residuals and measured energy fractions are also provided.",
        minimum_continuous_bead_center_to_surface_distance_mm=p.clearance(q),
        minimum_continuous_bead_surface_clearance_mm=p.clearance(q) - 1.465,
        minimum_conservative_plane_clearance_margin_mm=p.clearance(q) - 1.465,
        clearance_definition="Conservative distance lower bound to measured bilinear disk faces plus fitted rigid tilts, over the full continuous chord clipped at R+bead_radius. Per-cell quadratic Bernstein bounds and face-gradient bounds guarantee bead clearance between samples. The finite rim is conservatively extended; mirror distance is exact.",
        disk_position_definition="disk_nearface_z_mm gives reference-plane positions; actual near/far faces add the signed measured departures -A/+B and the fitted rigid slopes to reference planes separated by 1 mm.",
        required_bead_surface_clearance_margin_mm=p.clearance_margin_mm,
        surface_RMS_displacement_mm=float(
            np.sqrt(np.mean(q[:3] ** 2 + 0.15**2 / 4 * np.sum(slopes**2, axis=1)))
        ),
        fit_details=details,
        local=local,
        forward_model=FORWARD_MODEL,
        interface_projection_scheme="native_julia_transfer",
        compute_backend=s["compute_backend"],
        compute_threads=s["compute_threads"],
        fixed_beam="Gaussian fitted directly to raw S31 at scan z=100 mm; centred on the disk axis (x=y=0), fitted width, flat phase; whole-plane incident power 1 W.",
        incident_beam_source=p.model.beam["beam_source"].item(),
        incident_beam_scan_z_m=float(p.model.beam["scan_z_m"]),
        incident_beam_alignment="each_gaussian_centered_on_disk_axis",
        uncertainty_scope="Conditional residual block bootstrap with geometry and beam fixed; endpoint backgrounds are re-estimated only from the same ten reference points per draw. Excludes geometry, beam, calibration and model uncertainty.",
        interior_propagation="Native Julia partial-gap grid fields recalculated at each bead's current z on every evaluation, before destination mode projection; bilinear xy sampling, no saved z-node fields or interpolation in z, and no bead-response radius cutoff.",
        exterior_propagation="Angular spectrum of the prescribed incident beam and outgoing modal field recalculated at each T0 bead's current z on every evaluation; bilinear xy sampling, no saved z-node fields or interpolation in z, and no bead-response radius cutoff. Positive z distances; incident evanescent components removed.",
        feasibility=p.feasible(q),
        source_file="src/analysis_3d.py",
    )
    arr = dict(
        frequency_hz=p.f,
        geometry_mode=p.geometry_mode,
        thread_positions=p.thread_positions,
        geometry_parameter_count=len(p.free_indices),
        fitted_parameter_count=(len(p.free_indices)
                                if details.get("geometry_refitted", False) else 0),
        reflection_preprocessing=p.preprocessing_metadata["reflection_preprocessing"],
        aperture_treatment=APERTURE_TREATMENT,
        forward_model=FORWARD_MODEL,
        compute_backend=s["compute_backend"],
        compute_threads=s["compute_threads"],
        background_method=BACKGROUND_METHOD,
        incident_beam_alignment="each_gaussian_centered_on_disk_axis",
        incident_beam_source=p.model.beam["beam_source"].item(),
        incident_beam_scan_z_m=float(p.model.beam["scan_z_m"]),
        measured_disk_surfaces=True,
        disk_surface_sha256=p.model.surfaces.fingerprint,
        disk_surface_axis_index_zero_based=p.model.surfaces.axis_index,
        profile_quality_threshold=p.profile_quality_threshold,
        geometry_refitted=bool(details.get("geometry_refitted", False)),
        eligible=p.eligible,
        parameters=q,
        observed_S22=np.concatenate([l["y"] for l in p.lines], axis=1),
        trace_index=np.concatenate([l["trace_index"] for l in p.lines]),
        thread_index=np.concatenate(
            [np.full(len(l["u"]), l["thread"]) for l in p.lines]
        ),
        signed_line_m=np.concatenate([l["u"] for l in p.lines]),
        xy_m=np.concatenate([l["xy"] for l in p.lines]),
        inside_disk_aperture=np.concatenate([l["inside_aperture"] for l in p.lines]),
        background_reference_mask=np.concatenate([l["background_reference_mask"] for l in p.lines]),
        z_m=r["z_m"],
        directional_waves_V_per_m=r["waves"],
        thread_endpoint_z_mm=ends,
        thread_endpoint_xy_m=np.asarray([l["endpoint_xy"] for l in p.lines]),
        predicted_S22=r["predicted"],
        fitted_background=r["background"],
        template_S22=r["template"],
        relative_residual=r["relative_residual"],
        quadratic_scale=r["coefficient"],
        geometry_relative_residual=r["geometry_relative_residual"],
        geometry_fit_relative_residual=(r["relative_residual"] if profiled else r["geometry_relative_residual"]),
        geometry_fit_scale=policy,
        scale_fit_stage=stage,
        amplitude=np.sqrt(abs(r["coefficient"])),
        beta2_conditional=r["beta2"],
        beta2_received_geometry_only=s["beta_received"],
        beta2_total_geometry_only=s["beta_total"],
        raw_rms_by_thread=r["raw_rms_by_thread"],
        relative_residual_by_thread=r["relative_by_thread"],
        projected_signal_energy_fraction_by_thread=energy_fraction,
        all_thread_residual=r["all_relative"],
        interior_shared_scale_residual=r["interior_shared"],
        interior_reprofiled_scale_residual=r["interior_reprofiled"],
        interior_quadratic_scale=r["interior_coefficient"],
        mirror_termination_residual=s["mirror_termination_residual"],
        reflected_power_fraction=np.einsum(
            "fi,ij,fj->f", s["reflected"].conj(), p.model.gram, s["reflected"]
        ).real,
    )
    rec.update(p.preprocessing_metadata)
    arr.update(p.preprocessing_metadata)
    if p.preprocessing_metadata["time_gate_enabled"]:
        arr["raw_observed_S22"] = np.concatenate([line["raw_y"] for line in p.lines], axis=1)
    if details.get("geometry_refitted", False):
        arr["geometry_fit_mask"] = p.eligible
        arr["geometry_fit_reflection_preprocessing"] = p.preprocessing_metadata["reflection_preprocessing"]
    return rec, arr


def fit_full_tilt(problem, initial=None, *, maxiter=180, callback=None, scale_fit_stage="after_geometry", objective=None):
    """One constrained SLSQP start; use several explicit starts for a search.

    Start from the nominal geometry. Equal bounds hold the chosen coordinates
    fixed during SLSQP. All vectors are in NAMES order, in mm and mrad.
    """
    validate_scale_fit_stage(scale_fit_stage)
    initial = problem.nominal.copy() if initial is None else np.asarray(initial, dtype=float)
    if initial.shape != (17,) or not problem.feasible(initial):
        raise ValueError("Initial geometry must be a feasible 17-vector")
    if not np.any(problem.eligible):
        raise ValueError("No eligible geometry-fit frequencies in the bank")
    if len(problem.missing_fit_frequencies):
        raise ValueError(
            "The propagation bank is missing quality-selected measurement frequencies. "
            "Rebuild it with src/build_bank.jl and the current config/3d_bank.toml."
        )
    if tuple(problem.fit_threads) != (0, 1, 2, 3):
        raise ValueError(
            "This full-tilt fitting wrapper requires T0–T3; held-out endpoints are unidentifiable"
        )
    return minimize(
        objective if objective is not None else lambda q: problem.loss(q, scale_fit_stage=scale_fit_stage),
        initial,
        method="SLSQP",
        bounds=problem.bounds(),
        constraints=problem.constraints(),
        callback=callback,
        options={"ftol": 1e-8, "maxiter": maxiter, "eps": 1e-4},
    )


def save_result(problem, parameters, output_dir, details=None):
    """Save the same JSON/NPZ quantities as the original full-tilt analysis."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record, arrays = summarize(problem, np.asarray(parameters, float), details or {})
    (output_dir / "disk_tilts_threads.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    np.savez_compressed(output_dir / "disk_tilts_threads.npz", **arrays)
    return record, arrays
