"""Plot measured inputs and saved 3D-fit diagnostics without fitting anything."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, Normalize
from matplotlib.patches import Circle
from .analysis_3d_plots import entry, at_frequency, kappa, phase_trace, COLOR, THREAD_COLORS
from .plot_text import render_text


BEAM_CUT_COLORS = {"horizontal": "#0072B2", "vertical": "#D55E00"}
# Of the bins accepted with both gate settings, this one minimizes the mean
# unscaled T0–T3 residual across the q < 0.30 var, tFix and dFix scale-after fits.
REFLECTION_PROFILE_FREQUENCY_GHZ = 20.800


def _indices(result, thread):
    indices = np.flatnonzero(result["thread_index"] == thread)
    return indices[np.argsort(result["signed_line_m"][indices])]


def _four_panels(title):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    figure.suptitle(title)
    return figure, axes


def incident_beam_figures(
    beam,
    *,
    title="Incident beam supplied to the 3D model | {frequency_GHz:.4f} GHz",
    cuts_title="Incident-beam line cuts | {frequency_GHz:.4f} GHz",
    x_label="x [mm]",
    y_label="y [mm]",
    colorbar_label="$|E_{in}|$ [a.u.]",
    cut_x_label="Distance from beam peak [mm]",
    cut_y_label="$|E_{in}|$ [a.u.]",
    x_cut_label="x cut through peak",
    y_cut_label="y cut through peak",
):
    """Return the input-beam map and its line cuts as separate figures."""
    x, y = beam["x_m"] * 1000, beam["y_m"] * 1000
    field = abs(beam["field_V_per_m"])
    i, j = np.unravel_index(np.argmax(field), field.shape)
    context = dict(frequency_GHz=beam["frequency_hz"][0] / 1e9)
    figure, axis = plt.subplots(figsize=(5.8, 5.2), layout="constrained")
    image = axis.pcolormesh(
        x, y, field.T, shading="auto", cmap="viridis", rasterized=True
    )
    axis.add_patch(Circle((0, 0), beam["disk_radius_m"] * 1000,
                          fill=False, edgecolor="white", ls="--", lw=1))
    axis.set(xlabel=render_text(x_label), ylabel=render_text(y_label), aspect="equal",
             title=render_text(title, **context))
    colorbar_axis = axis.inset_axes([1.04, 0, 0.05, 1])
    figure.colorbar(image, cax=colorbar_axis, label=render_text(colorbar_label))
    profile = entry(
        figure, "incident_beam_profile", "Prescribed incident beam",
        beam.get("description", "Gaussian fitted directly to the raw S31 measurement at scan z=100 mm, centred on the disk axis at the model's outer reference face, normalized to 1 W over the whole plane. Phase is assumed flat; the original scan z origin is not registered to the mirror. The circle marks the 150 mm aperture, not an input-power renormalization."),
    )
    figure, axis = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    axis.plot(x - x[i], field[:, j], label=render_text(x_cut_label))
    axis.plot(y - y[j], field[i], label=render_text(y_cut_label))
    axis.set(xlabel=render_text(cut_x_label), ylabel=render_text(cut_y_label),
             ylim=(0, None), title=render_text(cuts_title, **context))
    axis.legend()
    cuts = entry(
        figure, "incident_beam_cuts", "Incident-beam line cuts",
        "Horizontal and vertical cuts through the grid maximum of the same prescribed input beam.",
    )
    return [profile, cuts]


def incident_beam_width_figure(
    beam,
    frequency_GHz=20.825,
    *,
    title="Gaussian radius fitted to raw S31 | scan z = {z_mm:.0f} mm",
    x_label="Frequency [GHz]",
    y_label="1/e field-amplitude radius [mm]",
    measured_label="Fits at acquired frequencies",
    model_label="Interpolated model input",
):
    """Show the saved input widths, including the archived six-profile model."""
    if "slice_parameters" in beam:
        figure, axis = plt.subplots(figsize=(7, 4.2), layout="constrained")
        for j, z in enumerate(beam["scan_z_m"]):
            axis.plot(beam["frequencies_hz"] / 1e9,
                      beam["slice_parameters"][:, j, 1] * 1e3,
                      label=f"Archived Gaussian at scan z = {z*1e3:g} mm")
        axis.axvline(frequency_GHz, color="0.4", ls=":", lw=1)
        axis.set(xlabel=render_text(x_label), ylabel=render_text(y_label),
                 title="Historical incident beam: six Gaussian components", xlim=(20, 22))
        axis.legend(fontsize=8)
        return entry(figure, "incident_beam_widths", "Historical incident-beam radii",
                     "The historical input was the centred, flat-phase sum of these six saved Gaussian profiles, normalized together to 1 W. These are its component radii, not a new fit to the z=100 mm scan.")
    context = dict(z_mm=float(beam["scan_z_m"]) * 1e3)
    figure, axis = plt.subplots(figsize=(7, 4.2), layout="constrained")
    axis.plot(beam["frequencies_hz"] / 1e9, beam["gaussian_parameters"][:, 1] * 1e3,
              color=BEAM_CUT_COLORS["horizontal"], label=render_text(model_label))
    axis.plot(beam["measured_frequencies_hz"] / 1e9, beam["measured_fit_parameters"][:, 1] * 1e3,
              ".", color="#222222", ms=3, label=render_text(measured_label))
    axis.axvline(frequency_GHz, color="0.4", ls=":", lw=1)
    axis.set(xlabel=render_text(x_label), ylabel=render_text(y_label),
             title=render_text(title, **context), xlim=(20, 22))
    axis.legend()
    return entry(figure, "incident_beam_widths", "Single-plane incident-beam radius",
                 "Round Gaussian fits to raw S31 magnitudes at z=100 mm, using only 20–22 GHz. "
                 "Parameters are interpolated in frequency to the model bins; no z averaging or saved beam-fit CSV is used.")


def measured_beam_figure(
    beam,
    *,
    show_cuts=True,
    title="Measured $|S_{31}|$ beam | scan z = {z_mm:.0f} mm | {frequency_GHz:.3f} GHz",
    x_label="x [mm]",
    y_label="y [mm]",
    colorbar_label="$|S_{31}|$",
    centre_label="Fitted centre ({x0_mm:.1f}, {y0_mm:.1f}) mm",
    axis_label="Scan origin",
    horizontal_cut_label="Horizontal cut (y = {cut_position_mm:.0f} mm)",
    vertical_cut_label="Vertical cut (x = {cut_position_mm:.0f} mm)",
):
    """Raw S31 magnitude; optionally omit the dashed cut-location overlays."""
    x, y = np.asarray(beam["x_m"]), np.asarray(beam["y_m"])
    field = abs(beam["measured_S31"])
    _, width, x0, y0 = beam["fit_parameters"]
    context = dict(frequency_GHz=beam["frequency_hz"] / 1e9,
                   z_mm=beam["scan_z_m"] * 1e3, z_m=beam["scan_z_m"],
                   x0_mm=x0 * 1e3, y0_mm=y0 * 1e3, width_mm=width * 1e3)
    figure, axis = plt.subplots(figsize=(5.8, 5.2), layout="constrained")
    image = axis.pcolormesh(x * 1e3, y * 1e3, field.T, shading="auto", cmap="viridis", rasterized=True)
    if show_cuts:
        horizontal_position = y[np.argmin(abs(y-y0))] * 1e3
        vertical_position = x[np.argmin(abs(x-x0))] * 1e3
        axis.axhline(horizontal_position, color=BEAM_CUT_COLORS["horizontal"], lw=1.3, ls="--",
                     label=render_text(horizontal_cut_label, cut_position_mm=horizontal_position))
        axis.axvline(vertical_position, color=BEAM_CUT_COLORS["vertical"], lw=1.3, ls="--",
                     label=render_text(vertical_cut_label, cut_position_mm=vertical_position))
    axis.plot(0, 0, "x", color="#222222", ms=8, mew=1.5, label=render_text(axis_label, **context))
    axis.plot(x0 * 1e3, y0 * 1e3, "+", color="#CC0077", ms=11, mew=2, label=render_text(centre_label, **context))
    axis.set(xlabel=render_text(x_label), ylabel=render_text(y_label), aspect="equal",
             title=render_text(title, **context))
    axis.legend(loc="lower left", fontsize=8)
    colorbar_axis = axis.inset_axes([1.04, 0, 0.05, 1])
    figure.colorbar(image, cax=colorbar_axis, label=render_text(colorbar_label))
    return [entry(
        figure, f"measured_beam_z{beam['scan_z_m'] * 1e3:.0f}mm" + ("" if show_cuts else "_no_cuts"),
        "Raw beam before recentring" + ("" if show_cuts else " without cut lines"),
        "Raw measured S31 magnitude on the acquired x/y grid at the nearest recorded frequency. "
        "No spatial or frequency interpolation, recentring or amplitude normalization is applied to the data. "
        "The plus marks the centre fitted directly to this raw plane. "
        + ("Dashed lines mark the acquired rows used for the horizontal and vertical comparisons. " if show_cuts else "")
        + "The prescribed model input recentres this plane's fitted Gaussian and normalizes its whole-plane power to 1 W.",
    )]


def measured_beam_data_figure(beam):
    """The same raw magnitude map, filling the figure without annotations."""
    x, y = np.asarray(beam["x_m"]), np.asarray(beam["y_m"])
    figure = plt.figure(figsize=(5, 5))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.pcolormesh(x * 1e3, y * 1e3, abs(beam["measured_S31"]).T,
                    shading="auto", cmap="viridis", rasterized=True)
    axis.set_aspect("equal")
    axis.set_axis_off()
    return entry(
        figure, f"measured_beam_data_only_z{beam['scan_z_m'] * 1e3:.0f}mm",
        "Measured beam, data only",
        "The same raw S31 magnitude and colour scale as the annotated beam map, "
        "without axes, overlays, title, legend or colour bar.",
    )


def measured_beam_cut_figure(
    beam,
    direction,
    *,
    title="{direction} beam cut | scan z = {z_mm:.0f} mm | {frequency_GHz:.3f} GHz\n{fixed_axis} = {cut_position_mm:.1f} mm",
    x_label="{coordinate} [mm]",
    y_label="$|S_{31}|$",
    residual_y_label=r"$\frac{\mathrm{data}-\mathrm{fit}}{\mathrm{fit}}$ [%]",
    measured_label="Measured",
    fitted_label="Gaussian fit",
):
    """One acquired row through the nearest fitted axis, with a residual panel.

    Use the 2D fit to this same acquired frequency and z plane. The residual is measured
    magnitude minus that fit, divided by the fit and expressed as a percentage.
    Neither curve is refitted.
    """
    if direction not in ("horizontal", "vertical"):
        raise ValueError("Choose horizontal or vertical for a measured-beam cut.")
    horizontal = direction == "horizontal"
    color = BEAM_CUT_COLORS[direction]
    amplitude, width, x0, y0 = beam["fit_parameters"]
    x, y = beam["x_m"], beam["y_m"]
    measured = abs(beam["measured_S31"])
    fitted = beam["fitted_magnitude"]
    if horizontal:
        index = int(np.argmin(abs(y-y0)))
        position, observed, prediction = x, measured[:, index], fitted[:, index]
        fixed, centre, other_centre = y[index], x0, y0
    else:
        index = int(np.argmin(abs(x-x0)))
        position, observed, prediction = y, measured[index, :], fitted[index, :]
        fixed, centre, other_centre = x[index], y0, x0
    dense = np.linspace(position.min(), position.max(), 501)
    curve = amplitude * np.exp(-((dense-centre)**2 + (fixed-other_centre)**2) / width**2)
    context = dict(direction=direction.capitalize(), coordinate="x" if horizontal else "y",
                   fixed_axis="y" if horizontal else "x", cut_position_mm=fixed * 1e3,
                   frequency_GHz=beam["frequency_hz"] / 1e9, z_mm=beam["scan_z_m"] * 1e3)
    figure, (axis, residual) = plt.subplots(
        2, 1, figsize=(6.5, 5.3), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}, layout="constrained",
    )
    axis.plot(position * 1e3, observed, "o", color="#222222", ms=3.8,
              label=render_text(measured_label))
    axis.plot(dense * 1e3, curve, color=color, lw=1.8,
              label=render_text(fitted_label))
    axis.set(ylabel=render_text(y_label), ylim=(0, None), title=render_text(title, **context))
    axis.legend()
    residual.axhline(0, color="#666666", lw=.8)
    percent_residual = 100 * np.divide(
        observed-prediction, prediction,
        out=np.full_like(observed, np.nan, dtype=float), where=prediction > 0,
    )
    residual.plot(position * 1e3, percent_residual, "o-", color=color, ms=3, lw=1)
    residual.set(xlabel=render_text(x_label, **context), ylabel=render_text(residual_y_label))
    for panel in (axis, residual):
        panel.grid(alpha=.15)
    result = entry(
        figure, f"measured_beam_{direction}_z{beam['scan_z_m'] * 1e3:.0f}mm",
        f"{direction.capitalize()} measured-beam comparison",
        f"Raw magnitude samples on the acquired {context['fixed_axis']} = {fixed * 1e3:.1f} mm row, nearest the fitted beam axis. "
        "The smooth curve is the Gaussian fitted directly to this raw plane, evaluated along the same row. "
        "The lower panel shows 100 times (measured magnitude minus fitted magnitude) divided by the fitted magnitude at each acquired point. "
        "Colours match the corresponding dashed map line. No refit or amplitude normalization is applied to the upper-panel data.",
    )
    result.update(cut_direction=direction, cut_position_m=float(fixed),
                  frequency_hz=beam["frequency_hz"], residual_convention="percent_of_fit",
                  cut_color=color)
    return result


def profile_quality_figure(
    profiles,
    *,
    title="Preliminary line fits and frequency selection",
    x_label="Frequency [GHz]",
    center_y_label="Gaussian centre [mm]",
    width_y_label="Field 1/e radius [mm]",
    thread_label_template="T{thread_index}",
    selection_label="Geometry bins",
    rejected_label="Rejected",
    accepted_label="Accepted",
):
    f = profiles["frequency_hz"] / 1e9
    parameters = profiles["gaussian_parameters"]
    figure, axes = plt.subplots(
        3, 1, figsize=(10, 8), sharex=True, layout="constrained"
    )
    for thread, color in enumerate(THREAD_COLORS):
        label = render_text(thread_label_template, thread_index=thread)
        axes[0].plot(f, parameters[thread, :, 0] * 100, color=color, label=label)
        axes[1].plot(f, parameters[thread, :, 1] * 100, color=color, label=label)
    quality = np.vstack((profiles["profile_quality"].T, profiles["shared_fit_mask"]))
    image = axes[2].pcolormesh(
        f,
        np.arange(5),
        quality,
        shading="nearest",
        cmap=ListedColormap(["#e4e8eb", "#228833"]),
        vmin=0,
        vmax=1,
        rasterized=True,
    )
    axes[0].set(ylabel=render_text(center_y_label))
    axes[1].set(ylabel=render_text(width_y_label))
    axes[2].set(
        xlabel=render_text(x_label),
        yticks=np.arange(5),
        yticklabels=[
            render_text(thread_label_template, thread_index=t) for t in range(4)
        ]
        + [render_text(selection_label)],
    )
    bar = figure.colorbar(image, ax=axes[2], ticks=[0, 1], pad=0.02)
    bar.ax.set_yticklabels([render_text(rejected_label), render_text(accepted_label)])
    axes[0].legend(ncol=4, reverse=True)
    axes[2].set_xlim(20, 22)
    figure.suptitle(render_text(title))
    return entry(
        figure,
        "profile_quality",
        "Frequency selection",
        "Original preliminary Gaussian line fits are quality diagnostics only; their offset/slope never supplies the fixed endpoint background. Acceptance on T1–T3 selects geometry-fit frequencies; T0 quality does not select frequencies, but T0 still enters the 3D fit at those frequencies.",
    )


def raw_fit_figure(
    result,
    frequency_GHz=20.825,
    *,
    title="Measured reflection, model and background | {frequency_GHz:.4f} GHz",
    x_label=r"$s\,[\mathrm{mm}]$",
    real_y_label=r"Re $\Gamma$",
    imaginary_y_label=r"Im $\Gamma$",
    thread_label_template="T{thread_index}",
    measured_label="Measured",
    model_label="{model_state}",
    background_label="Endpoint background",
    reference_label="Background reference",
    show_background=True,
    subtract_background=False,
    unscaled_model=False,
):
    """Plot the complex reflection, optionally using the fitted geometry's unit-scale response."""
    k = at_frequency(result, frequency_GHz)
    model_label = render_text(model_label, model_state="Unscaled model" if unscaled_model else "Fitted model")
    figure, axes = plt.subplots(
        4, 2, figsize=(11, 10), sharex=True, sharey="col", layout="constrained"
    )
    for thread in range(4):
        ids = _indices(result, thread)
        x = result["signed_line_m"][ids] * 1000
        background = result["fitted_background"][k, ids]
        offset = background if subtract_background else 0
        measured = result["observed_S22"][k, ids] - offset
        scaled_prediction = result["predicted_S22"][k, ids] - offset
        prediction = scaled_prediction
        if unscaled_model:
            prediction = result["template_S22"][k, ids]
            if not subtract_background:
                prediction = prediction + background
        for column, component in enumerate((np.real, np.imag)):
            axis = axes[thread, column]
            axis.plot(
                x,
                component(measured),
                ".",
                color="#333333",
                ms=3,
                label=render_text(measured_label),
            )
            axis.plot(
                x,
                component(prediction),
                color=COLOR,
                label=model_label,
            )
            if unscaled_model:
                # Include the scaled curve's extent so the copy cannot zoom in on a small template.
                axis.update_datalim(np.column_stack((x, component(scaled_prediction))))
            if show_background:
                axis.plot(
                    x,
                    component(background - offset),
                    "--",
                    color="#77838b",
                    label=render_text(background_label),
                )
                reference = result["background_reference_mask"][ids]
                axis.scatter(
                    x[reference], component(measured[reference]),
                    s=25, marker="s", facecolors="none", edgecolors="#228877",
                    label=render_text(reference_label), zorder=4,
                )
            axis.set(
                ylabel=render_text(real_y_label if column == 0 else imaginary_y_label),
                title=render_text(thread_label_template, thread_index=thread),
            )
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel(render_text(x_label))
    figure.suptitle(render_text(title, frequency_GHz=result["frequency_hz"][k] / 1e9))
    stem = "raw_reflection_fit" if show_background else "raw_reflection_fit_model_only"
    heading = "Background-subtracted reflection" if subtract_background else "Reflection before background subtraction"
    if unscaled_model:
        caption = ("The points show the measurement after endpoint background subtraction."
                   if subtract_background else "Both curves include the measured endpoint background.")
        return entry(figure, stem + "_unscaled", heading + " and unscaled model",
                     caption + " The model uses the fitted geometry with the complex scale set to one.")
    return entry(
        figure,
        stem,
        heading,
        ("Measured and predicted complex reflection after subtracting the same saved endpoint background from both. The background and model are not refitted; the measured-minus-model residual is unchanged."
         if subtract_background else
         "Measured complex reflection, the complete saved prediction and the fixed affine background from exactly five valid points at each end. Open squares mark those ten reference samples. Illuminated samples and the model never enter the background estimate."
         if show_background else
         "The same measured complex reflection and complete saved prediction as the background diagnostic, with only the measured points and fitted model shown. No background subtraction or additional fit is performed; endpoint samples remain ordinary measured points."),
    )


def scale_effect_figures(
    result,
    frequency_GHz=REFLECTION_PROFILE_FREQUENCY_GHZ,
    *,
    thread=3,
    unscaled_title="Unscaled model | T{thread_index} | {frequency_GHz:.3f} GHz",
    scaled_title="Scaled model | T{thread_index} | {frequency_GHz:.3f} GHz",
    x_label=r"$s\,[\mathrm{mm}]$",
    real_y_label=r"$\operatorname{Re}\Delta\Gamma$",
    imaginary_y_label=r"$\operatorname{Im}\Delta\Gamma$",
    measured_label="Measured",
    model_label="Model",
    magnitude_phase=False,
    magnitude_y_label=r"Magnitude $|\Delta\Gamma|$",
    phase_y_label=r"Phase $\arg(\Delta\Gamma)$ [°]",
):
    """Compare unscaled and scaled complex profiles on matching axes at fixed geometry."""
    k = at_frequency(result, frequency_GHz)
    scale = result["quadratic_scale"][k]
    ids = _indices(result, thread)
    s = result["signed_line_m"][ids] * 1000
    measured = result["observed_S22"][k, ids] - result["fitted_background"][k, ids]
    template = result["template_S22"][k, ids]
    signals = (measured, template, scale * template)
    context = dict(thread_index=thread, frequency_GHz=result["frequency_hz"][k] / 1e9,
                   scale_magnitude=float(abs(scale)), scale_phase_deg=float(np.angle(scale, deg=True)))
    if magnitude_phase:
        profiles = [((s, np.abs(signal)), phase_trace(s, signal)) for signal in signals]
        labels = (magnitude_y_label, phase_y_label)
    else:
        profiles = [((s, signal.real), (s, signal.imag)) for signal in signals]
        labels = (real_y_label, imaginary_y_label)
    limits = []
    for row in range(2):
        if magnitude_phase and row == 1:
            limits.append((-180, 180))
            continue
        values = np.concatenate([profile[row][1] for profile in profiles])
        values = values[np.isfinite(values)]
        if not values.size:
            limits.append(None)
            continue
        padding = 0.08 * max(np.ptp(values), 1e-12)
        lower = values.min() - padding
        limits.append((max(0, lower) if magnitude_phase else lower, values.max() + padding))
    entries = []
    for name, prediction, title in zip(
        ("unscaled", "scaled"), profiles[1:], (unscaled_title, scaled_title)
    ):
        figure, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True, layout="constrained")
        for row, (axis, label) in enumerate(zip(axes, labels)):
            axis.plot(*profiles[0][row], ".", color="#333333", ms=3.5,
                      label=render_text(measured_label))
            axis.plot(*prediction[row], color=THREAD_COLORS[thread], lw=1.7,
                      label=render_text(model_label))
            axis.set(ylabel=render_text(label), ylim=limits[row])
            axis.grid(alpha=0.15)
        if magnitude_phase:
            axes[1].set_yticks([-180, -90, 0, 90, 180])
        axes[0].legend(fontsize=8, loc="upper right")
        axes[-1].set_xlabel(render_text(x_label))
        figure.suptitle(render_text(title, **context))
        stem = f"reflection_scale_effect_{name}_T{thread}_" + f"{context['frequency_GHz']:.3f}".replace(".", "p")
        if magnitude_phase:
            stem += "_magnitude_phase"
            heading = f"{name.capitalize()} reflection magnitude and phase on T{thread}"
            caption = ("Magnitude and phase of the background-subtracted measurements and the "
                       + ("unscaled model. " if name == "unscaled" else "model multiplied by the fitted complex scale. ")
                       + "Both figures use the same measurements, geometry and axis ranges.")
        else:
            heading = f"{name.capitalize()} complex reflection on T{thread}"
            caption = ("Real and imaginary components of the same background-subtracted measurements and saved model. "
                       + ("The prediction is t before applying the common scale. " if name == "unscaled" else
                          "The prediction is c*t with the full saved complex scale, including its phase rotation. ")
                       + "Geometry and background are identical in both figures. Real panels share one y range across figures; "
                       "imaginary panels share another. No refit is performed.")
        entries.append(entry(figure, stem, heading, caption))
    return entries


def complex_plane_figure(
    result,
    frequency_GHz=20.825,
    *,
    title="Complex reflection along each chord | {frequency_GHz:.4f} GHz",
    x_label=r"Re $\Delta\Gamma$",
    y_label=r"Im $\Delta\Gamma$",
    colorbar_label=r"$s\,[\mathrm{mm}]$",
    thread_label_template="T{thread_index}",
    measured_label="Measured",
    model_label="Fitted model",
):
    k = at_frequency(result, frequency_GHz)
    figure, axes = _four_panels(
        render_text(title, frequency_GHz=result["frequency_hz"][k] / 1e9)
    )
    limit = np.max(abs(result["signed_line_m"])) * 1000
    for thread, axis in enumerate(axes.flat):
        ids = _indices(result, thread)
        observed = result["observed_S22"][k, ids] - result["fitted_background"][k, ids]
        predicted = (
            result["predicted_S22"][k, ids] - result["fitted_background"][k, ids]
        )
        points = axis.scatter(
            observed.real,
            observed.imag,
            c=result["signed_line_m"][ids] * 1000,
            cmap="viridis",
            norm=Normalize(-limit, limit),
            s=16,
            label=render_text(measured_label),
        )
        axis.plot(
            predicted.real, predicted.imag, color=COLOR, label=render_text(model_label)
        )
        axis.set(
            xlabel=render_text(x_label),
            ylabel=render_text(y_label),
            title=render_text(thread_label_template, thread_index=thread),
        )
        xvalues = np.r_[observed.real, predicted.real]
        yvalues = np.r_[observed.imag, predicted.imag]
        span = 1.12 * max(np.ptp(xvalues), np.ptp(yvalues), 1e-12)
        center_x = (xvalues.min() + xvalues.max()) / 2
        center_y = (yvalues.min() + yvalues.max()) / 2
        axis.set(
            xlim=(center_x - span / 2, center_x + span / 2),
            ylim=(center_y - span / 2, center_y + span / 2),
        )
        axis.set_aspect("equal", adjustable="box")
    axes[0, 0].legend(fontsize=8)
    figure.colorbar(points, ax=axes, label=render_text(colorbar_label), shrink=0.8)
    return entry(
        figure,
        "complex_plane_fit",
        "Complex-plane fit",
        "Data and prediction after subtracting the same saved background. Colours show bead position; the curve is the complex model trajectory in absolute reflection units.",
    )


def directional_field_figure(
    result,
    frequency_GHz=20.825,
    *,
    title="Model electric fields on the actual bead paths | {frequency_GHz:.4f} GHz",
    x_label=r"$s\,[\mathrm{mm}]$",
    y_label="$|E|$ [V/m]",
    thread_label_template="T{thread_index}",
    incoming_label="Incoming",
    outgoing_label="Outgoing",
    total_label="Coherent sum",
):
    k = at_frequency(result, frequency_GHz)
    waves = result["amplitude"][k] * result["directional_waves_V_per_m"][k]
    figure, axes = _four_panels(
        render_text(title, frequency_GHz=result["frequency_hz"][k] / 1e9)
    )
    for thread, axis in enumerate(axes.flat):
        ids = _indices(result, thread)
        x = result["signed_line_m"][ids] * 1000
        axis.plot(x, abs(waves[ids, 0]), label=render_text(incoming_label))
        axis.plot(x, abs(waves[ids, 1]), label=render_text(outgoing_label))
        axis.plot(
            x, abs(waves[ids].sum(axis=-1)), color=COLOR, label=render_text(total_label)
        )
        axis.set(
            xlabel=render_text(x_label),
            ylabel=render_text(y_label),
            ylim=(0, None),
            title=render_text(thread_label_template, thread_index=thread),
        )
    axes[0, 0].legend(fontsize=8)
    return entry(
        figure,
        "directional_fields",
        "Directional model electric fields",
        "Saved incoming and outgoing fields, multiplied once by the fitted amplitude. Their coherent sum is the model electric field without the bead at each sample's actual fitted z.",
    )


def _path_heatmap(
    result,
    values,
    *,
    title,
    stem,
    colorbar_label,
    x_label,
    y_label,
    thread_label_template,
    logarithmic=False,
):
    figure, axes = _four_panels(render_text(title))
    positive = values[np.isfinite(values) & (values > 0)]
    vmax = float(np.max(positive)) if len(positive) else 1.0
    norm = (
        LogNorm(max(float(np.percentile(positive, 2)), vmax * 1e-5), vmax)
        if logarithmic and len(positive)
        else Normalize(0, vmax)
    )
    for thread, axis in enumerate(axes.flat):
        ids = _indices(result, thread)
        image = axis.pcolormesh(
            result["frequency_hz"] / 1e9,
            result["signed_line_m"][ids] * 1000,
            values[:, ids].T,
            shading="auto",
            cmap="viridis",
            norm=norm,
            rasterized=True,
        )
        axis.set(
            xlabel=render_text(x_label),
            ylabel=render_text(y_label),
            xlim=(20, 22),
            title=render_text(thread_label_template, thread_index=thread),
        )
    figure.colorbar(image, ax=axes, label=render_text(colorbar_label), shrink=0.8)
    return entry(
        figure,
        stem,
        render_text(title),
        "The four panels share an absolute colour scale and use the actual sampled sloped paths. No shape normalization is applied.",
    )


def field_spectrum_figure(
    result,
    *,
    title="Model electric field along all four sloped paths",
    x_label="Frequency [GHz]",
    y_label=r"$s\,[\mathrm{mm}]$",
    colorbar_label="$|E|$ [V/m]",
    thread_label_template="T{thread_index}",
):
    field = result["amplitude"][:, None] * abs(
        result["directional_waves_V_per_m"].sum(axis=-1)
    )
    return _path_heatmap(
        result,
        field,
        title=title,
        stem="electric_field_spectrum",
        colorbar_label=colorbar_label,
        x_label=x_label,
        y_label=y_label,
        thread_label_template=thread_label_template,
    )


def residual_map_figure(
    result,
    *,
    title="Absolute complex-reflection residuals",
    x_label="Frequency [GHz]",
    y_label=r"$s\,[\mathrm{mm}]$",
    colorbar_label=r"$|\widehat\Gamma-\Gamma|$ | logarithmic colour scale",
    thread_label_template="T{thread_index}",
):
    residual = abs(result["predicted_S22"] - result["observed_S22"])
    return _path_heatmap(
        result,
        residual,
        title=title,
        stem="absolute_residual_maps",
        colorbar_label=colorbar_label,
        x_label=x_label,
        y_label=y_label,
        thread_label_template=thread_label_template,
        logarithmic=True,
    )


def effective_spectrum_figure(
    result,
    *,
    title="Finite-bead effective fields: measurement and model",
    x_label="Frequency [GHz]",
    y_label=r"$s\,[\mathrm{mm}]$",
    colorbar_label="Effective |E| [V/m]",
    measured_label="Measured",
    model_label="Model",
    thread_label_template="T{thread_index}",
):
    factor = abs(kappa(result["frequency_hz"]))[:, None]
    measured = np.sqrt(
        abs(result["observed_S22"] - result["fitted_background"]) / factor
    )
    fitted = np.sqrt(
        abs(result["predicted_S22"] - result["fitted_background"]) / factor
    )
    vmax = max(measured.max(), fitted.max())
    figure, axes = plt.subplots(
        4, 2, figsize=(11, 11), sharex=True, layout="constrained"
    )
    for thread in range(4):
        ids = _indices(result, thread)
        for column, (values, label) in enumerate(
            ((measured, measured_label), (fitted, model_label))
        ):
            axis = axes[thread, column]
            image = axis.pcolormesh(
                result["frequency_hz"] / 1e9,
                result["signed_line_m"][ids] * 1000,
                values[:, ids].T,
                shading="auto",
                cmap="viridis",
                vmin=0,
                vmax=vmax,
                rasterized=True,
            )
            axis.set(
                title=render_text(thread_label_template, thread_index=thread)
                + " | "
                + render_text(label),
                ylabel=render_text(y_label),
                xlim=(20, 22),
            )
    for axis in axes[-1]:
        axis.set_xlabel(render_text(x_label))
    figure.colorbar(image, ax=axes, label=render_text(colorbar_label), shrink=0.8)
    figure.suptitle(render_text(title))
    return entry(
        figure,
        "finite_bead_field_spectra",
        "Measured and model finite-bead fields",
        "Magnitude-only field estimates from the saved background-subtracted reflection and prediction, using the same bead calibration. These include finite-bead response; the separate electric-field map uses the model field without the bead.",
    )


def signal_strength_figure(
    result,
    *,
    title="Absolute signal and residual strengths",
    x_label="Frequency [GHz]",
    signal_y_label=r"RMS $|\Delta\Gamma|$",
    residual_y_label=r"RMS $|\widehat\Gamma-\Gamma|$",
    thread_label_template="T{thread_index}",
):
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, layout="constrained"
    )
    for thread, color in enumerate(THREAD_COLORS):
        ids = _indices(result, thread)
        observed = result["observed_S22"][:, ids] - result["fitted_background"][:, ids]
        residual = result["predicted_S22"][:, ids] - result["observed_S22"][:, ids]
        for axis, values in zip(axes, (observed, residual)):
            axis.semilogy(
                result["frequency_hz"] / 1e9,
                np.maximum(np.sqrt(np.mean(abs(values) ** 2, axis=1)), 1e-15),
                color=color,
                label=render_text(thread_label_template, thread_index=thread),
            )
    axes[0].set_ylabel(render_text(signal_y_label))
    axes[1].set(
        xlabel=render_text(x_label), ylabel=render_text(residual_y_label), xlim=(20, 22)
    )
    axes[0].legend(ncol=4, reverse=True)
    figure.suptitle(render_text(title))
    return entry(
        figure,
        "signal_and_residual_strength",
        "Signal and residual strengths",
        "Absolute RMS reflection signal after the fitted background and absolute RMS model error. The same units make the different thread strengths visible without normalizing their shapes.",
    )


def scale_background_figure(
    result,
    *,
    title="Fitted common scale and fixed endpoint backgrounds",
    x_label="Frequency [GHz]",
    amplitude_y_label="Field-amplitude scale",
    phase_y_label="Common scale phase [rad]",
    intercept_y_label=r"Background $|\Gamma(s=0)|$",
    slope_y_label=r"Background $|\Gamma(B)-\Gamma(A)|$",
    thread_label_template="T{thread_index}",
):
    figure, axes = plt.subplots(
        2, 2, figsize=(11, 7), sharex=True, layout="constrained"
    )
    f = result["frequency_hz"] / 1e9
    axes[0, 0].plot(f, result["amplitude"], color=COLOR)
    axes[0, 1].plot(f, np.unwrap(np.angle(result["quadratic_scale"])), color=COLOR)
    for thread, color in enumerate(THREAD_COLORS):
        ids = _indices(result, thread)
        x = result["signed_line_m"][ids]
        background = result["fitted_background"][:, ids]
        center = np.array(
            [
                np.interp(0, x, row.real) + 1j * np.interp(0, x, row.imag)
                for row in background
            ]
        )
        label = render_text(thread_label_template, thread_index=thread)
        axes[1, 0].plot(f, abs(center), color=color, label=label)
        axes[1, 1].plot(
            f, abs(background[:, -1] - background[:, 0]), color=color, label=label
        )
    for axis, label in zip(
        axes.flat, (amplitude_y_label, phase_y_label, intercept_y_label, slope_y_label)
    ):
        axis.set(xlabel=render_text(x_label), ylabel=render_text(label), xlim=(20, 22))
    axes[1, 0].legend(ncol=4, fontsize=8, reverse=True)
    figure.suptitle(render_text(title))
    return entry(
        figure,
        "scale_and_backgrounds",
        "Fitted scale and backgrounds",
        "The saved common complex coefficient supplies the field scale and phase. Lower panels show each fixed endpoint-derived background at the scan centre and its change across the retained chord; illuminated points and model predictions do not determine these backgrounds.",
    )
