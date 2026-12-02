"""Conditional bands and model electric-field maps; no optimization."""

from pathlib import Path
import json
import numpy as np
from .analysis_3d import NOM_Z_MM, APERTURE_TREATMENT, nominal_parameters, EndpointFitProblem, save_result
from .receive_field import NOM_DISKS_MM
from .tilted_disks import FORWARD_MODEL
from .analysis_3d_inputs import BACKGROUND_METHOD, load_measurement
from .time_gating import preprocessing_metadata

Q = np.array([0.025, 0.16, 0.5, 0.84, 0.975])


def reprofile_saved_geometry(saved, measurement_path):
    """Use measured S22 with saved templates and a fixed endpoint background.

    Recompute the common complex scale and dependent arrays. The background
    comes only from the first/last five valid samples; it is not model-fitted. Geometry, directional waves and geometry-only boost stay fixed. The
    historical geometry-fit mask is kept separately from current profile quality.
    """
    measurement = load_measurement(measurement_path)
    indices = np.searchsorted(measurement["frequency_hz"], saved["frequency_hz"])
    np.testing.assert_array_equal(
        measurement["frequency_hz"][indices], saved["frequency_hz"]
    )
    rows = np.searchsorted(measurement["trace_index"], saved["trace_index"])
    np.testing.assert_array_equal(
        measurement["trace_index"][rows], saved["trace_index"]
    )
    np.testing.assert_array_equal(
        measurement["thread_index"][rows], saved["thread_index"]
    )
    np.testing.assert_allclose(
        measurement["signed_line_m"][rows], saved["signed_line_m"], atol=1e-14
    )
    np.testing.assert_allclose(
        measurement["transverse_xyz_log_m"][rows, :2], saved["xy_m"], atol=1e-14
    )
    if np.any(measurement["transient_trace_mask"][rows]):
        raise ValueError("Saved templates include excluded transition samples.")
    observed = measurement["observed_S22"][rows][:, indices].T
    background = measurement["fixed_background_S22"][rows][:, indices].T
    projected = observed - background
    templates = saved["template_S22"]
    coefficient = np.sum(templates.conj() * projected, axis=1) / np.sum(
        abs(templates) ** 2, axis=1
    )
    projected_error = coefficient[:, None] * templates - projected
    rms, relative, energy = [], [], []
    for thread in range(4):
        take = saved["thread_index"] == thread
        residual = projected_error[:, take]
        rms.append(np.sqrt(np.mean(abs(residual) ** 2, axis=1)))
        relative.append(np.linalg.norm(residual, axis=1) / np.linalg.norm(projected[:, take], axis=1))
        energy.append(np.sum(abs(projected[:, take]) ** 2, axis=1))
    interior = saved["thread_index"] != 0
    ip, iy = templates[:, interior], projected[:, interior]
    interior_coefficient = np.sum(ip.conj() * iy, axis=1) / np.sum(abs(ip) ** 2, axis=1)
    energy = np.asarray(energy).T
    relative_all = np.linalg.norm(projected_error, axis=1) / np.linalg.norm(projected, axis=1)
    result = {key: value for key, value in saved.items()
              if not key.startswith("time_gate_") and key != "raw_observed_S22"}
    result.update(
        reflection_preprocessing=str(measurement["reflection_preprocessing"]),
        geometry_refitted=False,
        geometry_fit_reflection_preprocessing=saved.get(
            "geometry_fit_reflection_preprocessing", "additive_template"
        ),
        geometry_fit_mask=saved.get("geometry_fit_mask", saved["eligible"]),
        evaluation_method="Common scale fitted to measured S22 minus fixed first/last-five background at saved geometry.",
        background_method=BACKGROUND_METHOD,
        background_reference_mask=measurement["background_reference_mask"][rows],
        eligible=measurement["shared_fit_mask"][indices],
        observed_S22=observed,
        fitted_background=background,
        predicted_S22=coefficient[:, None] * saved["template_S22"] + background,
        quadratic_scale=coefficient,
        amplitude=np.sqrt(abs(coefficient)),
        beta2_conditional=abs(coefficient) * saved["beta2_received_geometry_only"],
        relative_residual=relative_all,
        all_thread_residual=relative_all,
        raw_rms_by_thread=np.asarray(rms).T,
        relative_residual_by_thread=np.asarray(relative).T,
        projected_signal_energy_fraction_by_thread=energy
        / energy.sum(axis=1, keepdims=True),
        interior_shared_scale_residual=np.linalg.norm(
            coefficient[:, None] * ip - iy, axis=1
        )
        / np.linalg.norm(iy, axis=1),
        interior_reprofiled_scale_residual=np.linalg.norm(
            interior_coefficient[:, None] * ip - iy, axis=1
        )
        / np.linalg.norm(iy, axis=1),
        interior_quadratic_scale=interior_coefficient,
    )
    result.update(preprocessing_metadata(measurement))
    if result["time_gate_enabled"]:
        result["raw_observed_S22"] = measurement["raw_observed_S22"][rows][:, indices].T
    return result


def conditional_bands(a, fit_threads, draws=1000):
    """Residual block bootstrap with fixed geometry and endpoint-only baselines.

    Each draw re-estimates its baseline only from the same ten end samples.
    Only those reference indices enter each baseline re-estimate.
    """
    rng = np.random.default_rng(20261025)
    projections = []
    reference_operators = []
    residuals = []
    indices = []
    for t in fit_threads:
        mask = a["thread_index"] == t
        u = a["signed_line_m"][mask] / 0.1
        X = np.column_stack([np.ones(len(u)), u])
        reference = a["background_reference_mask"][mask]
        reference_operators.append((reference, X @ np.linalg.pinv(X[reference])))
        projections.append(a["template_S22"][:, mask])
        residual = a["observed_S22"][:, mask] - a["predicted_S22"][:, mask]
        residuals.append(residual - residual.mean(axis=1, keepdims=True))
        start = rng.integers(0, len(u), (draws, int(np.ceil(len(u) / 8))))
        indices.append(
            ((start[:, :, None] + np.arange(8)) % len(u)).reshape(draws, -1)[
                :, : len(u)
            ]
        )
    denominator = sum(np.sum(abs(p) ** 2, axis=1) for p in projections)
    if np.any(denominator <= 0):
        raise ValueError("Zero common-scale denominator")
    delta = np.zeros((draws, len(a["frequency_hz"])), complex)
    for f in range(len(a["frequency_hz"])):
        for t in range(len(fit_threads)):
            sampled = residuals[t][f][indices[t]]
            reference, interpolation = reference_operators[t]
            sampled = sampled - sampled[:, reference] @ interpolation.T
            delta[:, f] += sampled @ projections[t][f].conj() / denominator[f]
    beta = (
        abs(a["quadratic_scale"][None, :] + delta)
        * a["beta2_received_geometry_only"][None, :]
    )
    return np.quantile(beta, Q, axis=0).T


def nominal_midpoint_maps(
    bank, measurement_path, beam_path, geometry, folder, *, frequencies_hz,
    thread_positions=None, geometry_mode=None,
):
    """Export fields at measured nominal geometry; fit no geometry parameters.

    Keep the measured disk faces and illumination. Determine the common complex
    response scale from the endpoint-background-subtracted spider data, using
    the same analytic scale fit as the fitted-geometry calculation.
    """
    parameters = nominal_parameters(geometry)
    problem = EndpointFitProblem(bank, measurement_path, beam_path, thread_positions=thread_positions,
                                 geometry_mode=geometry_mode, nominal_geometry=geometry,
                                 fixed_thread_shifts_mm=parameters[9:] if geometry_mode == "seq" else None)
    if not problem.feasible(parameters):
        raise ValueError("Nominal geometry violates the disk/thread clearance constraints.")
    record, arrays = save_result(
        problem, parameters, folder,
        {"operation": "Fixed nominal geometry; common scale fitted after fixed first/last-five background subtraction.",
         "geometry_refitted": False},
    )
    midpoint_maps(problem, parameters, folder, frequencies_hz=frequencies_hz)
    return record, arrays


def _air_and_bead_support(faces, normal_factors, z, x, y, radius, bead_radius=.001465):
    """Physical material/clearance masks for finite disks, not a signal aperture."""
    radial2 = x**2 + y**2
    outside_disk = radial2 > radius**2
    outside_rim = radial2 > (radius + bead_radius)**2
    air = np.full(x.shape, z > 0, dtype=bool)
    bead = np.full(x.shape, z >= bead_radius, dtype=bool)
    for disk in range(3):
        near, far = faces[disk]
        air &= outside_disk | (z < near) | (z > far)
        clear = ((z <= near - bead_radius*normal_factors[disk, 0])
                 | (z >= far + bead_radius*normal_factors[disk, 1]))
        bead &= outside_rim | clear
    return air, bead


def midpoint_maps(p, q, folder, frequencies_hz=(20.795e9, 20.825e9, 21e9)):
    """Horizontal illustrative sections; likelihood uses actual pointwise z."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    r = p.evaluate(q, fit_scale=True)
    m = p.model
    s = r["solution"]
    shape = (len(m.x), len(m.y))
    frequencies = np.asarray(frequencies_hz)
    indices = np.searchsorted(m.f, frequencies)
    np.testing.assert_array_equal(m.f[indices], frequencies)
    ends = NOM_Z_MM[:, None] + q[9:].reshape(4, 2)
    midpoint = ends.mean(axis=1) * 0.001
    disks = s["disks_m"]
    slopes = q[3:9].reshape(3, 2) * 0.001
    proxy = np.zeros((len(indices), 4, *shape))
    unscaled_delta_gamma = np.empty_like(proxy)
    unperturbed = proxy.copy()
    support = np.zeros_like(proxy, bool)
    electric_field_support = np.zeros_like(proxy, bool)
    integrated = np.zeros((len(indices), 3), complex)
    valid = np.ones((len(indices), 3), bool)
    xx, yy = m.X, m.Y
    faces = m.surfaces.face_positions(disks, slopes, m.x, m.y)
    face_bounds = m.surfaces.aperture_bounds(disks, slopes, m.radius)
    factors = m.surfaces.normal_factors(slopes)
    aperture = xx**2 + yy**2 <= m.radius**2
    for j, k in enumerate(indices):
        for t, z in enumerate(midpoint):
            if t == 0:
                d = z - disks[2] - 0.001
                if d < 0:
                    raise ValueError("Exterior midpoint below horizontal front reference")
                waves = m.scale * p.exterior.fields(s, [d], [k])[0, 0]
            else:
                high = 3 - t
                low = high - 1
                dr = disks[high] - z
                dl = z - (disks[low] + 0.001 if low >= 0 else 0.0)
                region = 7 - 2*t
                vin = s["trace"][k:k+1, region, 0]
                vout = np.linalg.solve(s["P"][k:k+1, region], s["trace"][k:k+1, region, 1])
                heights = s["boundary_heights_m"]
                inward = m.propagate_air_fields(vin, [dr], heights[region], [k])[0, 0]
                outward = m.propagate_air_fields(vout, [dl], -heights[region-1], [k])[0, 0]
                waves = m.scale*np.stack((inward, outward), axis=-1)
                if z >= face_bounds[high, 0, 0] or (
                    z <= (face_bounds[low, 1, 1] if low >= 0 else 0.0)
                ):
                    valid[j, t - 1] = False
            field_ok, ok = _air_and_bead_support(faces, factors, z, xx, yy, m.radius)
            em = waves[..., 0].conj()
            ep = waves[..., 1].conj()
            quadratic = m.de[k] * (em**2 + ep**2) + 2 * m.dc[k] * em * ep
            scale = np.sqrt(abs(r["coefficient"][k]))
            unscaled_delta_gamma[j, t] = abs(p.kappa[k]) * abs(quadratic)
            proxy[j, t] = scale * np.sqrt(abs(quadratic))
            unperturbed[j, t] = scale * abs(em + ep)
            support[j, t] = ok
            electric_field_support[j, t] = field_ok
            if t > 0:
                integrated[j, t - 1] = (
                    scale * np.sum((em + ep)[aperture]) * m.area
                    if valid[j, t - 1]
                    else complex(np.nan, np.nan)
                )
    unscaled_delta_gamma[~electric_field_support] = np.nan
    delta_gamma_magnitude = abs(r["coefficient"][indices])[:, None, None, None] * unscaled_delta_gamma
    proxy[~support] = np.nan
    unperturbed[~electric_field_support] = np.nan
    t0 = (
        np.concatenate([np.full(len(line["u"]), line["thread"]) for line in p.lines])
        == 0
    )
    np.savez_compressed(
        folder / "field_maps.npz",
        frequency_hz=frequencies,
        x_m=m.x,
        y_m=m.y,
        thread_z_mm=midpoint * 1000,
        thread_midpoint_z_mm=midpoint * 1000,
        field_proxy_V_per_m=proxy,
        delta_gamma_magnitude=delta_gamma_magnitude,
        unscaled_delta_gamma_magnitude=unscaled_delta_gamma,
        unperturbed_magnitude_V_per_m=unperturbed,
        support=support,
        electric_field_support=electric_field_support,
        coherent_transverse_integral_Vm=integrated,
        coherent_integral_full_aperture_in_air=valid,
        thread_endpoint_z_mm=ends,
        thread_endpoint_xy_m=np.array([l["endpoint_xy"] for l in p.lines]),
        disk_slopes=slopes,
        disk_nearface_z_m=disks,
        measured_disk_surfaces=True,
        aperture_treatment=APERTURE_TREATMENT,
        forward_model=FORWARD_MODEL,
        disk_surface_sha256=m.surfaces.fingerprint,
        disk_face_z_m=faces,
        disk_face_z_bounds_m=face_bounds,
        thread0_signed_line_m=p.lines[0]["u"],
        thread0_xy_m=p.lines[0]["xy"],
        thread0_observed_S22=p.lines[0]["y"][indices],
        thread0_predicted_S22=r["predicted"][indices][:, t0],
        thread0_fitted_background=r["background"][indices][:, t0],
    )
    meta = {
        "scope": "Illustrative horizontal sections at each straight thread midpoint z. Sloped-thread likelihood/chord profiles use point-specific z, not these sections.",
        "support": "Full sampled grid with physical finite-disk and mirror clearance. No disk-radius signal cutoff is applied to any thread.",
        "electric_field_support": "The full sampled grid in air, excluding actual disk material inside its radius. No bead clearance or radius cutoff is applied to the unperturbed field.",
        "delta_gamma_magnitude": "Bead-response formula throughout the sampled air grid, including outside the disk radius. Where full bead clearance fails, this is a formal continuation rather than a realizable bead response.",
        "unscaled_delta_gamma_magnitude": "Finite-bead reflection magnitude on the same air grid with the common complex scale set to one.",
        "aperture_treatment": APERTURE_TREATMENT,
        "forward_model": FORWARD_MODEL,
        "coherent_integral": "Unperturbed complex transverse integral at the illustrative horizontal section; valid only when the entire disk aperture lies in air. It is not a measurement integral along a sloped path.",
        "reference_thread_z_mm_T0_T1_T2_T3": NOM_Z_MM.tolist(),
        "actual_thread_midpoint_z_mm": (midpoint * 1000).tolist(),
        "fit_threads": list(p.fit_threads),
        "fitted_common_scale_used": True,
    }
    (folder / "field_maps.json").write_text(json.dumps(meta, indent=2) + "\n")


def longitudinal_field_integrals(
    saved, bank_path, beam_path, frequency_GHz=20.825, z_m=None
):
    """Evaluate the saved 3D geometry and amplitude on horizontal air sections.

    This is a field export, not a fit. Both complex transverse integrals use the
    same 150 mm circular aperture. The finite-bead root uses the receive model's
    existing branch nearest its field without the bead. Sections intersecting a
    curved/tilted disk are omitted; the bead response requires full bead clearance.
    """
    from .tilted_disks import TiltedReceiveModel

    if str(saved.get("forward_model", "")) != FORWARD_MODEL:
        raise ValueError(
            "Saved fields/scales use the previous forward model. Rerun the native-Julia "
            "geometry fit and exports before recomputing field integrals."
        )
    model = TiltedReceiveModel(bank_path, beam_path=beam_path)
    matches = np.flatnonzero(abs(model.f - frequency_GHz * 1e9) < 1)
    if len(matches) != 1:
        raise ValueError("The selected field frequency must be present in the bank.")
    k = int(matches[0])
    sk = np.flatnonzero(abs(saved["frequency_hz"] - model.f[k]) < 1)
    if len(sk) != 1:
        raise ValueError("The field export needs a saved amplitude at this frequency.")
    amplitude = np.sqrt(abs(saved["quadratic_scale"][int(sk[0])]))
    q = saved["parameters"]

    disks = NOM_DISKS_MM + q[:3]
    slopes = q[3:9].reshape(3, 2) * 0.001
    solution = model.solve_tilted(disks, slopes)
    disks = np.asarray(disks) * 0.001
    midpoint = saved["thread_endpoint_z_mm"].mean(axis=1) * 0.001
    z = (
        np.unique(np.r_[np.linspace(0, 0.05, 1001), midpoint])
        if z_m is None
        else np.asarray(z_m, float)
    )
    if z.ndim != 1 or not np.all(np.isfinite(z)) or np.any(z < 0):
        raise ValueError("Section coordinates must be a finite vector with z >= 0.")
    integrals = np.full(len(z), complex(np.nan, np.nan))
    bead_integrals = integrals.copy()
    valid = np.zeros(len(z), bool)
    bead_valid = valid.copy()
    aperture = model.aperture.reshape((len(model.x), len(model.y)), order="F")
    faces = model.surfaces.face_positions(disks, slopes, model.x, model.y)
    bounds = model.surfaces.aperture_bounds(disks, slopes, model.radius)
    bead_clearance = 0.001465 * model.surfaces.normal_factors(slopes)
    from .exterior_field import ExteriorLineEvaluator
    exterior = ExteriorLineEvaluator(model, np.array([[model.x[0], model.y[0]]]))

    for gap in range(4):
        low = 0.0 if gap == 0 else bounds[gap - 1, 1, 1]
        high = bounds[gap, 0, 0] if gap < 3 else np.inf
        select = np.flatnonzero((z >= low) & (z <= high))
        if not len(select):
            continue
        zz = z[select]
        bead_low = 0.001465 if gap == 0 else low + bead_clearance[gap - 1, 1]
        bead_high = high - bead_clearance[gap, 0] if gap < 3 else np.inf
        valid[select] = True
        bead_valid[select] = (zz >= bead_low) & (zz <= bead_high)
        if gap < 3:
            region = 2 * gap + 1
            inward = solution["trace"][k:k+1, region, 0]
            outward = np.linalg.solve(solution["P"][k:k+1, region], solution["trace"][k:k+1, region, 1])
            heights = solution["boundary_heights_m"]
            lower_face = 0.0 if gap == 0 else disks[gap - 1] + 0.001
            inward_fields = np.asarray([
                field[0][aperture] for field in model.iter_air_fields(
                    inward, disks[gap]-zz, heights[region], [k]
                )
            ])
            outward_fields = np.asarray([
                field[0][aperture] for field in model.iter_air_fields(
                    outward, zz-lower_face, -heights[region-1], [k]
                )
            ])
        else:
            inward_fields, outward_fields = [], []
            for position in zz:
                distance = position - disks[-1] - 0.001
                fields = exterior.fields(solution, [distance], [k])[0, 0]
                inward_fields.append(fields[..., 0][aperture])
                outward_fields.append(fields[..., 1][aperture])
            inward_fields, outward_fields = np.asarray(inward_fields), np.asarray(outward_fields)
        waves = model.scale * np.stack((inward_fields, outward_fields), axis=-1)
        root, _, field = model.finite_bead_field(waves[None], frequency_index=k)
        integrals[select] = amplitude * field[0].sum(axis=-1) * model.area
        good = bead_valid[select]
        bead_integrals[select[good]] = (
            amplitude * root[0, good].sum(axis=-1) * model.area
        )
    return dict(
        frequency_hz=np.array([model.f[k]]),
        z_m=z,
        field_Vm=integrals[None],
        bead_field_Vm=bead_integrals[None],
        full_aperture_in_air=valid[None],
        full_bead_clearance=bead_valid[None],
        disk_nearface_z_m=disks,
        measured_disk_surfaces=True,
        disk_surface_sha256=model.surfaces.fingerprint,
        disk_face_z_bounds_m=bounds,
        disk_slopes=slopes,
        thread_midpoint_z_mm=midpoint * 1000,
        disk_radius_m=model.radius,
    )


def measured_transverse_integrals(run_dir, frequency_GHz=20.825, *, measurement_path=None):
    """Same raw-data radial reconstruction as 1D, for comparison diagnostics.

    The full 20–22 GHz band determines the centres and branches. This returns
    four measurement-derived values only; they never enter the 3D likelihood.
    """
    from .sbp_analysis import load_run, analyze_line

    frequencies, lines = load_run(run_dir)
    if measurement_path is not None:
        from .analysis_3d_inputs import load_measurement
        prepared = load_measurement(measurement_path)
        np.testing.assert_array_equal(prepared["frequency_hz"], frequencies)
        for thread, line in lines.items():
            rows = np.flatnonzero(prepared["thread_index"] == thread)
            rows = rows[np.argsort(prepared["signed_line_m"][rows])]
            relative = prepared["signed_line_m"][rows] - prepared["signed_line_m"][rows[0]]
            np.testing.assert_allclose(relative, line.position_m - line.position_m[0], atol=1e-12)
            line.traces = prepared["observed_S22"][rows]
    k = int(np.argmin(abs(frequencies - frequency_GHz * 1e9)))
    if abs(frequencies[k] - frequency_GHz * 1e9) > 1:
        raise ValueError("The spider comparison requires an acquired frequency.")
    return np.array(
        [
            abs(
                analyze_line(
                    line.position_m, line.traces, frequencies, line.length_m
                ).ET[k]
            )
            for _, line in sorted(lines.items())
        ]
    )


def incident_beam_profile(bank_path, beam_path, frequency_GHz=20.825):
    """Sample the actual prescribed, whole-plane 1-W input; no peak rescaling."""
    from .receive_field import ReceiveModel

    model = ReceiveModel(bank_path, beam_path=beam_path)
    matches = np.flatnonzero(abs(model.f - frequency_GHz * 1e9) < 1)
    if len(matches) != 1:
        raise ValueError("The input-beam frequency must be present in the bank.")
    k = int(matches[0])
    field = (model.scale * model.beam_field()[k]).reshape(
        (len(model.x), len(model.y)), order="F"
    )
    return dict(
        frequency_hz=model.f[[k]],
        x_m=model.x,
        y_m=model.y,
        field_V_per_m=field,
        disk_radius_m=model.radius,
        scan_z_m=float(model.beam["scan_z_m"]),
        beam_source=model.beam["beam_source"].item(),
    )
