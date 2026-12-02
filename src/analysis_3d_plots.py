"""The original full-tilt report figures, displayed directly in notebooks.

Numerical results are read-only; plotting performs no fit or rescaling.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from .receive_field import NOM_DISKS_MM
from .analysis_3d import NOM_Z_MM, APERTURE_TREATMENT, LEGACY_APERTURE_TREATMENT
from .analysis_3d_inputs import BACKGROUND_METHOD
from .time_gating import PREPROCESSING_MODES, preprocessing_metadata
from .disk_surfaces import DiskSurfaces
from .plot_text import render_text, display_figure, save_figure, THREAD_COLORS

TITLE = "Disk tilts + sloped threads"
CASE = "disk_tilts_threads"
FIT_THREADS = (0, 1, 2, 3)
COLOR = "#AA3377"
GREY = "#687782"
NOMINAL_RESIDUAL_STYLE = {"color": "#0072B2", "linestyle": "-."}
NOMINAL_DISKS = FIT_DISKS_MM = NOM_DISKS_MM
NOMINAL_THREADS = FIT_THREADS_MM = NOM_Z_MM
FREQUENCIES = (20.795, 20.825)
RADIUS_MM = 150.0
SCOPE = "all four complex S22 chords, T0–T3"
SCOPE_DESCRIPTION = "All four measured chords enter the common-scale fit. The horizontal sections are illustrative; the likelihood uses each point on its actual thread path."
UNCERTAINTY = "Shading is the conditional pointwise 16–84% residual-bootstrap spread, with geometry and incident beam fixed and endpoint-only backgrounds re-estimated per draw; it excludes geometry, calibration, material, beam and model uncertainties."


def load(path):
    """Load numeric NPZ arrays without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        result = dict(archive)
    if "observed_S22" in result and (
        "reflection_preprocessing" not in result
        or result["reflection_preprocessing"].item() not in PREPROCESSING_MODES
    ):
        raise ValueError(
            "Saved 3D results use the removed template correction; regenerate results from measured S22."
        )
    if "observed_S22" in result:
        preprocessing_metadata(result)
    if "template_S22" in result and (
        str(result.get("background_method", "")) != BACKGROUND_METHOD
        or str(result.get("aperture_treatment", "")) not in (APERTURE_TREATMENT, LEGACY_APERTURE_TREATMENT)
    ):
        raise ValueError("Regenerate the 3D result with fixed first/last-five backgrounds and a recognized field-readout convention.")
    if "unperturbed_magnitude_V_per_m" in result and str(result.get("aperture_treatment", "")) not in (APERTURE_TREATMENT, LEGACY_APERTURE_TREATMENT):
        raise ValueError("Regenerate the field maps with a recognized field-readout convention.")
    return result


def disk_shifts_mm(faces):
    return np.asarray(faces) - NOMINAL_DISKS


def entry(figure, stem, title, caption):
    return dict(figure=figure, stem=stem, title=title, caption=caption)


def present(entries, output_dir=None, *, captions=False):
    """Display the original figure(s), optionally save PNG/PDF and captions."""
    from IPython.display import display, Markdown

    if isinstance(entries, dict):
        entries = [entries]
    for item in entries:
        fig = item["figure"]
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            for extension in ("png", "pdf"):
                save_figure(
                    fig,
                    out / (item["stem"] + "." + extension), dpi=160, bbox_inches="tight"
                )
        display_figure(fig)
        if captions:
            display(Markdown(item["caption"]))
        plt.close(fig)


def at_frequency(a, ghz):
    hits = np.flatnonzero(abs(a["frequency_hz"] - ghz * 1e9) < 1.0)
    if len(hits) != 1:
        raise ValueError(f"Expected one saved frequency at {ghz:.3f} GHz")
    return int(hits[0])


def phase_trace(positions, values):
    """Return phase in degrees, with line breaks at wraps and undefined samples."""
    positions = np.asarray(positions, dtype=float)
    values = np.asarray(values)
    phase = np.where(np.isfinite(values) & (values != 0), np.angle(values, deg=True), np.nan)
    wraps = np.flatnonzero(np.abs(np.diff(phase)) > 180) + 1
    return np.insert(positions, wraps, np.nan), np.insert(phase, wraps, np.nan)


def kappa(frequency_hz):
    """Same 1-W, radius=1.465-mm, epsilon=9.23 calibration as fit_endpoints."""
    alpha = 4 * np.pi * 0.001465**3 * (9.23 - 1) / (9.23 + 2)
    return 1j * 2 * np.pi * np.asarray(frequency_hz) * 8.8541878128e-12 * alpha / 4


def boost_figures(
    a,
    bands,
    *,
    title_template="3D | {case_title_lower}{zoom_suffix}",
    x_label="Frequency [GHz]",
    y_label="Boost factor $\\beta^2$",
):
    """Show the saved boost curve without uncertainty bands."""
    entries = []
    f, beta = a["frequency_hz"] / 1e9, a["beta2_conditional"]
    for stem, limits, suffix in [
        ("boost", (20.0, 22.0), ""),
        ("boost_zoom", (20.7, 21.05), " | resonance"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
        ax.plot(f, beta, color=COLOR, lw=1.7)
        visible = (f >= limits[0]) & (f <= limits[1])
        ymax = 1.08 * np.max(beta[visible])
        ax.set(
            xlim=limits,
            ylim=(0, ymax),
            xlabel=x_label,
            ylabel=y_label,
            title=render_text(
                title_template,
                case_title=TITLE,
                case_title_lower=TITLE.lower(),
                zoom_suffix=suffix,
            ),
        )
        ax.grid(alpha=0.15)
        entries.append(
            entry(
                fig,
                stem,
                "Conditional boost" + suffix,
                "The saved boost curve is displayed without uncertainty bands."
                + f" One common complex scale uses {SCOPE}. "
                + f"{int(np.sum(a['eligible']))} bins pass the measurement profile-quality selection; other frequencies are diagnostics. "
                + (
                    "The saved geometry is held fixed while scale and backgrounds are refitted to measured S22."
                    if "geometry_refitted" in a and not bool(a["geometry_refitted"])
                    else ""
                ),
            )
        )
    return entries


def profile_figures(
    a,
    *,
    title_template="{case_title} | {frequency_GHz:.3f} GHz",
    real_component_label="Real ΔS22",
    imaginary_component_label="Imaginary ΔS22",
    x_label=r"$s\,[\mathrm{mm}]$",
    thread_label_template="T{thread_index}{held_out}\nz: {z_start_mm:.2f}→{z_end_mm:.2f} mm",
    measured_label="Measured",
    model_label="Fitted model",
    held_out_label=" | held out",
):
    profiles, limits = {}, np.zeros((4, 2))
    for f in FREQUENCIES:
        k = at_frequency(a, f)
        y = a["observed_S22"][k] - a["fitted_background"][k]
        p = a["predicted_S22"][k] - a["fitted_background"][k]
        profiles[f] = y, p
        for t in range(4):
            take = a["thread_index"] == t
            for c, fn in enumerate((np.real, np.imag)):
                limits[t, c] = max(
                    limits[t, c], np.max(abs(fn(y[take]))), np.max(abs(fn(p[take])))
                )
    entries = []
    for f, (y, p) in profiles.items():
        fig, axs = plt.subplots(
            4, 2, figsize=(6.5, 8.7), layout="constrained", sharex=True
        )
        for t in range(4):
            take = a["thread_index"] == t
            x = a["signed_line_m"][take] * 1000
            order = np.argsort(x)
            for c, fn in enumerate((np.real, np.imag)):
                ax = axs[t, c]
                ax.plot(
                    x[order],
                    fn(y[take])[order],
                    ".",
                    color="#222222",
                    ms=3.3,
                    label=measured_label,
                )
                ax.plot(
                    x[order],
                    fn(p[take])[order],
                    color=COLOR,
                    lw=1.45,
                    label=model_label,
                )
                ax.axhline(0, color="#888888", lw=0.5)
                ax.set_ylim(
                    -1.1 * max(limits[t, c], 1e-8), 1.1 * max(limits[t, c], 1e-8)
                )
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.grid(alpha=0.14)
                if t == 0:
                    ax.set_title((real_component_label, imaginary_component_label)[c])
                if t == 3:
                    ax.set_xlabel(x_label)
            za, zb = a["thread_endpoint_z_mm"][t]
            axs[t, 0].set_ylabel(
                render_text(
                    thread_label_template,
                    thread_index=t,
                    held_out=held_out_label if t not in FIT_THREADS else "",
                    z_start_mm=za,
                    z_end_mm=zb,
                    frequency_GHz=f,
                )
            )
        axs[0, 0].legend(fontsize=8, loc="best")
        fig.suptitle(
            render_text(title_template, case_title=TITLE, frequency_GHz=f), fontsize=11
        )
        entries.append(
            entry(
                fig,
                "raw_profiles_" + f"{f:.3f}".replace(".", "p"),
                f"Complex profiles | {f:.3f} GHz",
                "Measured S22 and the saved model after subtracting the same fitted affine background, in dimensionless complex reflection units. "
                f"{SCOPE_DESCRIPTION} Each sample is evaluated at its saved z; labels give A→B endpoint heights at minimum/maximum retained signed scan coordinate. "
                "Vertical ranges differ by component and thread but are matched between the two displayed frequencies.",
            )
        )
    return entries


def effective_field_figures(
    a,
    *,
    title_template="{case_title} | finite-bead proxy | {frequency_GHz:.3f} GHz",
    x_label=r"$s\,[\mathrm{mm}]$",
    y_label_template="T{thread_index}{held_out} | proxy [V/m]",
    measured_label="Measured finite-bead proxy",
    model_label="Fitted finite-bead proxy",
    held_out_label=" | held out",
):
    entries, profiles = [], {}
    maxima = np.zeros(4)
    for f in FREQUENCIES:
        k = at_frequency(a, f)
        denom = abs(kappa(a["frequency_hz"][k]))
        y = np.sqrt(abs(a["observed_S22"][k] - a["fitted_background"][k]) / denom)
        p = np.sqrt(abs(a["quadratic_scale"][k] * a["template_S22"][k]) / denom)
        profiles[f] = y, p
        for t in range(4):
            use = a["thread_index"] == t
            maxima[t] = max(maxima[t], np.max(y[use]), np.max(p[use]))
    for f, (y, p) in profiles.items():
        fig, axs = plt.subplots(
            4, 1, figsize=(6.5, 7.6), layout="constrained", sharex=True
        )
        for t, ax in enumerate(axs):
            use = a["thread_index"] == t
            x = a["signed_line_m"][use] * 1000
            order = np.argsort(x)
            ax.plot(
                x[order],
                y[use][order],
                ".",
                ms=3.6,
                color="#222222",
                label=measured_label,
            )
            ax.plot(
                x[order],
                p[use][order],
                lw=1.5,
                color=COLOR,
                label=model_label,
            )
            ax.set(
                ylabel=render_text(
                    y_label_template,
                    thread_index=t,
                    held_out=held_out_label if t not in FIT_THREADS else "",
                    frequency_GHz=f,
                ),
                ylim=(0, 1.09 * maxima[t]),
            )
            ax.grid(alpha=0.15)
            ax.yaxis.set_major_locator(MaxNLocator(4))
        axs[0].legend(fontsize=8, loc="best")
        axs[-1].set_xlabel(x_label)
        fig.suptitle(
            render_text(title_template, case_title=TITLE, frequency_GHz=f),
            fontsize=10.5,
        )
        entries.append(
            entry(
                fig,
                "effective_fields_" + f"{f:.3f}".replace(".", "p"),
                f"Finite-bead field proxies | {f:.3f} GHz",
                "Points are √(|S22−background|/|κ|); the curve is √(|c·template|/|κ|)=√|cQ| with the saved finite-bead response. "
                "κ uses the 1-W normalization, bead radius 1.465 mm and relative permittivity 9.23. This is a magnitude-only finite-bead proxy, not a measurement of the unperturbed vector electric field. "
                "The background and common scale are those of the complex fit; no further fit, Gaussian extraction or field deconvolution is performed. "
                + SCOPE_DESCRIPTION,
            )
        )
    return entries, profiles


def geometry_figures(
    record,
    *,
    endpoint_positions_title="Endpoint heights and central disk positions",
    endpoint_shifts_title="Changes from nominal; search ranges",
    projection_title_template="{coordinate}–z projection",
    disk_shifts_title="Shifts from nominal",
    disk_slopes_title="Rigid disk slopes",
    view_geometry="fitted",
    view_title="Fitted disk surfaces and all four straight paths",
    z_label="Distance from mirror z [mm]",
    transverse_label_template="{coordinate} [mm]",
    endpoint_shift_y_label="Endpoint Δz [mm]",
    disk_shift_x_label="Near-face Δz [mm]",
    disk_slope_y_label="Disk slope [mrad]",
    x_label="x [mm]",
    y_label="y [mm]",
    view_z_label="z from mirror [mm]",
    mirror_label="Mirror",
    disk_label_template="D{disk_index}",
    thread_label_template="T{thread_index}",
    position_annotation_template="{z_mm:.3f}",
    shift_annotation_template="{shift_mm:+.3f}",
    slope_annotation_template="{slope_mrad:+.2f}",
    nominal_disk_band_label="Nominal disk",
    fitted_disk_band_label="Fitted disk centre",
    nominal_thread_marker_label="Nominal thread",
    nominal_disk_label="Nominal disk",
    fitted_disk_label="Fitted disk",
    nominal_thread_label="Nominal thread",
    fitted_thread_label="Fitted thread",
    endpoint_a_label="Endpoint A (min signed s)",
    endpoint_b_label="Endpoint B (max signed s)",
    endpoint_shift_label_template="Endpoint {endpoint}",
    search_range_label="Search range",
    slope_x_label="dz/dx",
    slope_y_label="dz/dy",
    show_threads=True,
    show_t0=True,
    incident_beam=None,
    bead_positions=None,
    bead_marker_size=9,
):
    """Geometry figures; ``bead_positions`` (e.g. the fit result with ``xy_m`` and
    ``thread_index``) adds the measured bead points as dots on each path in the 3D view.
    ``show_t0=False`` omits T0 only from that final 3D view.
    """
    endpoint = np.asarray(record["thread_endpoint_z_mm"])
    xy = np.asarray(record["thread_endpoint_xy_m"]) * 1000
    slopes = np.asarray(record["disk_slopes_mrad"])
    faces = np.asarray(record["disk_nearface_z_mm"])
    surfaces = DiskSurfaces.for_geometry(record) if record.get("measured_disk_surfaces", False) else None
    centre_offsets = np.zeros((3, 2)) if surfaces is None else np.array([
        [surfaces.evaluate(d, side, [[0, 0]])[0] * 1000 for side in range(2)]
        for d in range(3)
    ])
    fig, axs = plt.subplots(
        2,
        1,
        figsize=(6.5, 5.8),
        layout="constrained",
        gridspec_kw={"height_ratios": [1.25, 1]},
    )
    ax = axs[0]
    for j, z in enumerate(NOMINAL_DISKS):
        ax.axvspan(
            z + centre_offsets[j, 0],
            z + 1 + centre_offsets[j, 1],
            color=GREY,
            alpha=0.2,
            label=nominal_disk_band_label if j == 0 else None,
        )
        ax.axvspan(
            faces[j] + centre_offsets[j, 0],
            faces[j] + 1 + centre_offsets[j, 1],
            color=COLOR,
            alpha=0.23,
            label=fitted_disk_band_label if j == 0 else None,
        )
        ax.text(
            faces[j] + 0.5,
            3.65,
            render_text(disk_label_template, disk_index=j + 1),
            ha="center",
            color=COLOR,
            fontsize=8,
        )
    for t in range(4):
        y = 3 - t
        ax.plot(
            NOMINAL_THREADS[t],
            y,
            "D",
            mfc="white",
            mec=GREY,
            ms=5,
            label=nominal_thread_marker_label if t == 0 else None,
        )
        ax.plot(endpoint[t], [y, y], color=THREAD_COLORS[t], lw=2)
        ax.plot(
            endpoint[t, 0],
            y,
            "<",
            color=THREAD_COLORS[t],
            ms=6,
            label=endpoint_a_label if t == 0 else None,
        )
        ax.plot(
            endpoint[t, 1],
            y,
            ">",
            color=THREAD_COLORS[t],
            ms=6,
            label=endpoint_b_label if t == 0 else None,
        )
        for col, offset in ((0, -0.15), (1, 0.15)):
            ax.annotate(
                render_text(
                    position_annotation_template,
                    z_mm=endpoint[t, col],
                    thread_index=t,
                    endpoint="AB"[col],
                ),
                (endpoint[t, col], y),
                xytext=(0, 11 if col else -15),
                textcoords="offset points",
                ha="center",
                color=THREAD_COLORS[t],
                fontsize=8,
            )
    ax.axvline(0, color="#30363B", lw=3)
    ax.set(
        xlim=(-0.5, 37),
        ylim=(-0.55, 4.1),
        yticks=np.arange(4),
        yticklabels=[
            render_text(thread_label_template, thread_index=t) for t in (3, 2, 1, 0)
        ],
        xlabel=z_label,
        title=endpoint_positions_title,
    )
    ax.legend(
        ncol=2,
        fontsize=7.6,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.33),
        frameon=False,
    )
    ax.grid(axis="x", alpha=0.12)
    shifts = endpoint - NOMINAL_THREADS[:, None]
    ax = axs[1]
    x = np.arange(4)
    for col, marker, offset, label in [(0, "<", -0.1, "A"), (1, ">", 0.1, "B")]:
        ax.plot(
            x + offset,
            shifts[:, col],
            marker,
            color=COLOR,
            ms=7,
            label=render_text(endpoint_shift_label_template, endpoint=label),
        )
        for xx, yy in zip(x + offset, shifts[:, col]):
            ax.annotate(
                render_text(shift_annotation_template, shift_mm=yy, endpoint="AB"[col]),
                (xx, yy),
                xytext=(0, 7 if col else -14),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    bound = (
        float(record.get("thread_endpoint_shift_bound_mm",
                         record["fit_details"].get("endpoint_adjustment_bound_mm", 2.0)))
        if len(FIT_THREADS) == 4
        else 0.0
    )
    ax.axhline(0, color=GREY, lw=0.7)
    lower = FIT_THREADS_MM - NOMINAL_THREADS - bound
    upper = FIT_THREADS_MM - NOMINAL_THREADS + bound
    for t in range(4):
        if record.get("geometry_mode") == "seq":
            ax.hlines(shifts[t], [t - 0.2, t], [t, t + 0.2], color=GREY, lw=0.8, ls=":",
                      label="Fixed during disk fit" if t == 0 else None)
            continue
        ax.vlines(
            t,
            lower[t],
            upper[t],
            color=GREY,
            lw=0.7,
            ls=":",
            label=search_range_label if t == 0 else None,
        )
        ax.hlines([lower[t], upper[t]], t - 0.28, t + 0.28, color=GREY, lw=0.7, ls=":")
    ax.set(
        xticks=x,
        xticklabels=[
            render_text(thread_label_template, thread_index=t) for t in range(4)
        ],
        ylim=(
            min(lower.min(), shifts.min()) - 0.7,
            max(upper.max(), shifts.max()) + 0.7,
        ),
        ylabel=endpoint_shift_y_label,
        title=endpoint_shifts_title,
    )
    ax.grid(axis="y", alpha=0.15)
    ax.legend(
        fontsize=7.8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
    )
    first = entry(
        fig,
        "endpoint_geometry",
        "Thread endpoint heights",
        "The upper panel shows endpoint z coordinates along a common mirror-distance axis; row spacing is only for readability. Disk bands show the actual two face positions on the disk axis, including measured shape offsets. "
        "A and B are the minimum and maximum retained signed scan-coordinate locations, not measured mechanical supports. They remain at their recorded x/y positions. "
        "Each straight path interpolates between its own endpoint pair. The lower panel shows shifts from the nominal and the search ranges in those coordinates. "
        + SCOPE_DESCRIPTION,
    )
    split_geometry = CASE == "disk_tilts_threads"
    projection_colors = THREAD_COLORS
    if split_geometry:
        fig, projection_axes = plt.subplots(
            1, 2, figsize=(8, 4.2), layout="constrained"
        )
    else:
        fig, axs = plt.subplots(
            2,
            2,
            figsize=(6.5, 6.4),
            layout="constrained",
            gridspec_kw={"height_ratios": [1.4, 1]},
        )
        projection_axes = axs[0]
    cross = np.linspace(-RADIUS_MM, RADIUS_MM, 121)
    for col, name in enumerate(("x", "y")):
        ax = projection_axes[col]
        for j in range(3):
            xy_cut = np.zeros((len(cross), 2))
            xy_cut[:, col] = cross / 1000
            offset = np.zeros((2, len(cross))) if surfaces is None else np.array([
                surfaces.evaluate(j, side, xy_cut) * 1000 for side in range(2)
            ])
            if split_geometry:
                nominal = NOMINAL_DISKS[j]
                nominal_pts = np.column_stack((
                    np.r_[nominal + offset[0], (nominal + 1 + offset[1])[::-1]],
                    np.r_[cross, cross[::-1]],
                ))
                ax.add_patch(
                    Polygon(
                        nominal_pts, fc="#E4E8EB", ec=GREY, lw=1.1, ls="--", zorder=1
                    )
                )
            near = faces[j] + slopes[j, col] * cross / 1000 + offset[0]
            far = faces[j] + 1 + slopes[j, col] * cross / 1000 + offset[1]
            pts = np.column_stack((np.r_[near, far[::-1]], np.r_[cross, cross[::-1]]))
            ax.add_patch(Polygon(pts, fc=COLOR, ec=COLOR, alpha=0.35))
            if split_geometry:
                ax.text(
                    NOMINAL_DISKS[j] + 0.5,
                    RADIUS_MM + 9,
                    render_text(disk_label_template, disk_index=j + 1),
                    ha="center",
                    fontsize=8,
                    color=GREY,
                )
            else:
                ax.axvline(NOMINAL_DISKS[j], color=GREY, lw=0.6, ls=":")
        for t in range(4):
            if split_geometry:
                ax.plot(
                    [NOMINAL_THREADS[t]] * 2,
                    xy[t, :, col],
                    color=projection_colors[t],
                    lw=1.3,
                    ls="--",
                    zorder=3,
                )
            ax.plot(
                endpoint[t],
                xy[t, :, col],
                color=projection_colors[t],
                lw=1.4,
                label=render_text(thread_label_template, thread_index=t),
            )
            ax.plot(
                endpoint[t, 0], xy[t, 0, col], "<", color=projection_colors[t], ms=4
            )
            ax.plot(
                endpoint[t, 1], xy[t, 1, col], ">", color=projection_colors[t], ms=4
            )
        ax.axvline(0, color="#30363B", lw=3)
        ax.annotate(render_text(mirror_label), (0, 0), xytext=(7, 0),
                    textcoords="offset points", rotation=90, ha="left", va="center",
                    color="#30363B", fontsize=9)
        ax.set(
            xlim=(-0.5, 37),
            ylim=(-215, 215),
            xlabel=z_label,
            ylabel=render_text(transverse_label_template, coordinate=name),
            title=render_text(projection_title_template, coordinate=name),
        )
        ax.grid(alpha=0.13)
    if split_geometry:
        handles = [
            Patch(fc="#E4E8EB", ec=GREY, ls="--", label=nominal_disk_label),
            Patch(fc=COLOR, ec=COLOR, alpha=0.35, label=fitted_disk_label),
            Line2D([], [], color=GREY, ls="--", lw=1.3, label=nominal_thread_label),
            Line2D([], [], color=GREY, lw=1.4, label=fitted_thread_label),
        ]
        handles += [
            Line2D(
                [],
                [],
                color=projection_colors[t],
                lw=2,
                label=render_text(thread_label_template, thread_index=t),
            )
            for t in (3, 2, 1, 0)
        ]
        # Column-wise legend filling pairs each geometric style with a thread colour.
        order = [0, 4, 1, 5, 2, 6, 3, 7]
        fig.legend(
            handles=[handles[i] for i in order],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=4,
            fontsize=8,
            frameon=False,
        )
        second = entry(
            fig,
            "disk_surfaces_and_paths",
            "Nominal and fitted disk surfaces and thread paths",
            "Grey dashed outlines show measured disk shapes at the nominal reference positions with zero fitted rigid tilt; coloured dashed lines show nominal thread heights at the recorded x/y endpoints. "
            "Filled disks and solid paths show the fitted geometry. Disk cross-sections are taken at the other transverse coordinate equal to zero; thread paths are orthogonal projections. "
            "A projected crossing does not establish physical overlap. The axial and transverse scales differ. The two measured faces set local thickness around the 1 mm reference-plane separation.",
        )
        fig, adjustment_axes = plt.subplots(
            1, 2, figsize=(7.4, 3.2), layout="constrained"
        )
    else:
        axs[0, 0].legend(ncol=2, fontsize=8, loc="upper left")
        adjustment_axes = axs[1]
    x = np.arange(3)
    # Match EndpointFitProblem.bounds; saved run settings take precedence.
    disk_bounds = np.asarray(record.get("disk_shift_bounds_mm", [(-2, 2), (-4, 4), (-6, 6)]), float)
    tilt_bound = float(record.get("fit_details", {}).get("disk_tilt_bound_mrad", 5.0))
    disks_fixed = record.get("geometry_mode") == "dFix"
    if disks_fixed:
        disk_bounds = np.column_stack([disk_shifts_mm(faces)] * 2)
        search_range_label = "Fixed at nominal"
    adjustment_axes[0].hlines(x, disk_bounds[:, 0], disk_bounds[:, 1],
                              color=GREY, lw=0.8, ls=":", label=search_range_label)
    for edge in disk_bounds.T:
        adjustment_axes[0].vlines(edge, x-0.28, x+0.28, color=GREY, lw=0.8, ls=":")
    disk_shift_values = disk_shifts_mm(faces)
    shift_bars = adjustment_axes[0].barh(x, disk_shift_values, color=COLOR, height=0.55)
    adjustment_axes[0].bar_label(
        shift_bars,
        labels=[render_text(shift_annotation_template, shift_mm=value, disk_index=j+1)
                for j, value in enumerate(disk_shift_values)],
        padding=3, fontsize=8,
    )
    adjustment_axes[0].set_xlim(min(disk_bounds[:, 0].min(), disk_shift_values.min())-0.7,
                                max(disk_bounds[:, 1].max(), disk_shift_values.max())+0.7)
    adjustment_axes[0].legend(fontsize=7.8, loc="upper center",
                              bbox_to_anchor=(0.5, -0.16), frameon=False)
    adjustment_axes[0].set(
        yticks=x,
        yticklabels=[render_text(disk_label_template, disk_index=j) for j in (1, 2, 3)],
        xlabel=disk_shift_x_label,
        title=disk_shifts_title,
    )
    adjustment_axes[0].invert_yaxis()
    for col, offset, label, color in (
        (0, -0.17, slope_x_label, COLOR),
        (1, 0.17, slope_y_label, "#DDAA33"),
    ):
        lower, upper = (slopes[:, col], slopes[:, col]) if disks_fixed else (-tilt_bound, tilt_bound)
        adjustment_axes[1].vlines(x+offset, lower, upper,
                                  color=GREY, lw=0.8, ls=":",
                                  label=search_range_label if col == 0 else None)
        adjustment_axes[1].hlines(np.broadcast_to(lower, 3), x+offset-0.13, x+offset+0.13,
                                  color=GREY, lw=0.8, ls=":")
        adjustment_axes[1].hlines(np.broadcast_to(upper, 3), x+offset-0.13, x+offset+0.13,
                                  color=GREY, lw=0.8, ls=":")
        slope_bars = adjustment_axes[1].bar(
            x + offset, slopes[:, col], width=0.32, color=color, label=label
        )
        adjustment_axes[1].bar_label(
            slope_bars,
            labels=[render_text(slope_annotation_template, slope_mrad=value, disk_index=j+1)
                    for j, value in enumerate(slopes[:, col])],
            padding=3, fontsize=8,
        )
    adjustment_axes[1].set(
        xticks=x,
        xticklabels=[render_text(disk_label_template, disk_index=j) for j in (1, 2, 3)],
        ylabel=disk_slope_y_label,
        title=disk_slopes_title,
    )
    if not disks_fixed:
        adjustment_axes[1].set_ylim(min(-tilt_bound, slopes.min())-0.7,
                                    max(tilt_bound, slopes.max())+0.7)
    else:
        adjustment_axes[1].margins(y=.25)
    adjustment_axes[1].legend(fontsize=7.8, loc="upper center",
                              bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    adjustment_axes[0].axvline(0, color=GREY, lw=0.6)
    adjustment_axes[0].grid(axis="x", alpha=0.15)
    adjustment_axes[1].axhline(0, color=GREY, lw=0.6)
    adjustment_axes[1].grid(axis="y", alpha=0.15)
    if split_geometry:
        adjustments = entry(
            fig,
            "disk_shifts_and_slopes",
            "Nominal disk shifts and surface slopes" if disks_fixed else "Fitted disk shifts and surface slopes",
            "All three disk positions and the two rigid slopes of each disk are fixed at their nominal values." if disks_fixed else
            "Left: fitted near-face reference-plane shift from the nominal position. Right: fitted rigid dz/dx and dz/dy in mrad. Dotted capped lines show coordinate search bounds, not uncertainties; gap and bead-clearance constraints further restrict their combinations. Both faces share this fitted rigid tilt, with their separate measured shapes added.",
        )
    else:
        second = entry(
            fig,
            "disk_surfaces_and_paths",
            "Disk surfaces and projected sloped paths",
            "Each top panel shows the fitted disk cross-section at the other transverse coordinate equal to zero, together with the orthogonal projection of every actual sloped chord. "
            "Projected line–disk intersections do not establish physical overlap: the chord can have a nonzero other transverse coordinate. Both axial and transverse scales are deliberately different. "
            "The saved clearance is a conservative bound to measured curved faces plus fitted rigid tilts along the continuous chord, extended at the finite rim. The nominal reference-plane separation is 1 mm; the two measured faces set local thickness.",
        )
    if view_geometry == "nominal":
        view_faces = np.asarray(record.get("nominal_disk_nearface_z_mm", NOMINAL_DISKS))
        view_slopes = np.asarray(record.get("nominal_disk_slopes_mrad", np.zeros((3, 2))))
        view_endpoints = np.repeat(
            np.asarray(record.get("nominal_thread_z_mm", NOMINAL_THREADS))[:, None], 2, axis=1
        )
    elif view_geometry == "fitted":
        view_faces, view_slopes, view_endpoints = faces, slopes, endpoint
    else:
        raise ValueError("view_geometry must be 'nominal' or 'fitted'")
    fig = plt.figure(figsize=(9.4, 5.6), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    radial = np.linspace(0, RADIUS_MM, 16)
    phi = np.linspace(0, 2 * np.pi, 65)
    xx, yy = radial[:, None] * np.cos(phi), radial[:, None] * np.sin(phi)
    ax.plot_surface(
        xx, yy, np.zeros_like(xx), color="#89949E", alpha=0.22, linewidth=0, shade=False
    )
    for j in range(3):
        zz = view_faces[j] + (view_slopes[j, 0] * xx + view_slopes[j, 1] * yy) / 1000
        xy_surface = np.stack((xx / 1000, yy / 1000), axis=-1)
        near = zz if surfaces is None else zz + 1000 * surfaces.evaluate(j, 0, xy_surface)
        far = zz + 1 if surfaces is None else zz + 1 + 1000 * surfaces.evaluate(j, 1, xy_surface)
        ax.plot_surface(xx, yy, near, color=COLOR, alpha=0.22, linewidth=0, shade=False)
        ax.plot(xx[-1], yy[-1], near[-1], color=COLOR, lw=0.8)
        ax.plot(xx[-1], yy[-1], far[-1], color=COLOR, lw=0.6, alpha=0.65)
    beam_reference_z_mm = float(view_faces[-1] + 1)
    if incident_beam is not None:
        bx, by = incident_beam["x_m"] * 1000, incident_beam["y_m"] * 1000
        magnitude = abs(incident_beam["field_V_per_m"])
        # Display the input plane within the setup view, without aperture
        # truncation or renormalization of the prescribed whole-plane field.
        ix, iy = np.flatnonzero(abs(bx) <= 190), np.flatnonzero(abs(by) <= 190)
        dx, dy = bx[1] - bx[0], by[1] - by[0]
        xe = np.r_[bx[ix] - dx / 2, bx[ix[-1]] + dx / 2]
        ye = np.r_[by[iy] - dy / 2, by[iy[-1]] + dy / 2]
        beam_x, beam_y = np.meshgrid(xe, ye, indexing="ij")
        norm = plt.Normalize(0, magnitude.max())
        cmap = plt.get_cmap("viridis")
        ax.plot_surface(
            beam_x, beam_y, np.full_like(beam_x, beam_reference_z_mm),
            facecolors=cmap(norm(magnitude[np.ix_(ix, iy)])),
            rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False,
            rasterized=True,
        )
        # Keep the outer disk rim readable through this virtual field slice.
        for rim in ax.lines[-2:]:
            rim.set_zorder(10)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                     shrink=0.55, pad=0.04, label="$|E_{in}|$ [V/m]")
    # Use the requested legend order directly, including the view without T0.
    view_threads = (3, 2, 1, 0) if show_t0 else (3, 2, 1)
    for t in (view_threads if show_threads else ()):
        ax.plot(
            xy[t, :, 0],
            xy[t, :, 1],
            view_endpoints[t],
            color=THREAD_COLORS[t],
            lw=2 if bead_positions is None else 1.2,
            alpha=1 if bead_positions is None else 0.5,
            label=render_text(thread_label_template, thread_index=t),
        )
        ax.scatter(xy[t, :, 0], xy[t, :, 1], view_endpoints[t], color=THREAD_COLORS[t], s=15)
        if bead_positions is not None:
            points = np.asarray(bead_positions["xy_m"])[np.asarray(bead_positions["thread_index"]) == t] * 1000
            # Place each point on its straight path: fractional position from endpoint A to B.
            direction = xy[t, 1] - xy[t, 0]
            v = (points - xy[t, 0]) @ direction / (direction @ direction)
            z_points = (1 - v) * view_endpoints[t][0] + v * view_endpoints[t][1]
            ax.scatter(points[:, 0], points[:, 1], z_points, color=THREAD_COLORS[t],
                       s=bead_marker_size, depthshade=False, edgecolors="white", linewidths=0.35)
    ax.set(
        xlim=(-210, 210),
        xticks=(-200, 0, 200),
        ylim=(-210, 210),
        zlim=(0, 37),
        xlabel=x_label,
        ylabel=y_label,
        zlabel=view_z_label,
        title=view_title,
    )
    # With y vertical, Matplotlib rolls this tuple to physical x/y/z = 1/1/1.65.
    ax.set_box_aspect((1.65, 1, 1), zoom=1.15)
    ax.set_proj_type("persp", focal_length=0.8)
    ax.view_init(elev=0, azim=-67, roll=0, vertical_axis="y")
    ax.yaxis.set_ticks_position("lower")
    ax.yaxis.set_label_position("lower")
    if show_threads:
        handles, labels = ax.get_legend_handles_labels()
        if bead_positions is not None:
            handles = [Line2D([], [], color=THREAD_COLORS[t], lw=1.2, marker="o", ms=3.5,
                              markeredgecolor="white", markeredgewidth=0.35) for t in view_threads]
        fig.legend(
            handles,
            labels,
            ncol=4,
            fontsize=8,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            frameon=False,
        )
    third = entry(
        fig,
        "geometry_3d" + ("_incident_beam" if incident_beam is not None else "")
        + ("" if show_t0 else "_no_T0"),
        f"Oblique view of the {view_geometry} disk surfaces and paths",
        "This perspective view keeps y upright, z running left to right and x receding into the scene. Axial distances are strongly exaggerated relative to transverse distances so disk slopes and thread heights can be seen. "
        f"Translucent surfaces show measured near faces plus {view_geometry} rigid tilts; paired rim curves show the measured far faces. The grey plane is the mirror. "
        f"Coloured straight segments connect the actual retained x/y endpoints at their {view_geometry} z coordinates. These recorded segment endpoints are not measured support anchors."
        + (" Small dots mark the bead measurement positions, placed on each path at their fractional position between the endpoints."
           if bead_positions is not None else ""),
    )
    return (
        [first, second, adjustments, third]
        if split_geometry
        else [first, second, third]
    )



def geometry_3d_without_t0_figure(record, **kwargs):
    """Copy the last geometry figure with only T1–T3, keeping its bead markers."""
    kwargs.setdefault("view_title", "Disk surfaces and paths | T1–T3")
    figures = geometry_figures(record, show_t0=False, **kwargs)
    for item in figures[:-1]:
        plt.close(item["figure"])
    result = figures[-1]
    result["caption"] += " T0 is omitted from this view only."
    return result


def fitted_yz_geometry_figure(
    record, *,
    title="Fitted geometry | y–z projection",
    z_label="Distance from mirror z [mm]",
    y_label="y [mm]",
    mirror_label="Mirror",
    disk_label_template="D{disk_index}",
    thread_label_template="T{thread_index}",
    fitted_disk_label="Fitted disk",
):
    """Copy the fitted y–z projection without nominal disk or thread overlays."""
    endpoint = np.asarray(record["thread_endpoint_z_mm"])
    xy = np.asarray(record["thread_endpoint_xy_m"]) * 1000
    slopes = np.asarray(record["disk_slopes_mrad"])
    faces = np.asarray(record["disk_nearface_z_mm"])
    surfaces = DiskSurfaces.for_geometry(record) if record.get("measured_disk_surfaces", False) else None
    cross = np.linspace(-RADIUS_MM, RADIUS_MM, 121)
    xy_cut = np.column_stack((np.zeros_like(cross), cross / 1000))
    fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    for j in range(3):
        offset = np.zeros((2, len(cross))) if surfaces is None else np.array([
            surfaces.evaluate(j, side, xy_cut) * 1000 for side in range(2)
        ])
        near = faces[j] + slopes[j, 1] * cross / 1000 + offset[0]
        far = faces[j] + 1 + slopes[j, 1] * cross / 1000 + offset[1]
        points = np.column_stack((np.r_[near, far[::-1]], np.r_[cross, cross[::-1]]))
        ax.add_patch(Polygon(points, fc=COLOR, ec=COLOR, alpha=0.35,
                             label=render_text(fitted_disk_label) if j == 0 else None))
        ax.text(faces[j] + 0.5, RADIUS_MM + 9,
                render_text(disk_label_template, disk_index=j + 1),
                ha="center", fontsize=8, color=COLOR)
    for t in (3, 2, 1, 0):
        ax.plot(endpoint[t], xy[t, :, 1], color=THREAD_COLORS[t], lw=1.4,
                label=render_text(thread_label_template, thread_index=t))
        ax.plot(endpoint[t, 0], xy[t, 0, 1], "<", color=THREAD_COLORS[t], ms=4)
        ax.plot(endpoint[t, 1], xy[t, 1, 1], ">", color=THREAD_COLORS[t], ms=4)
    ax.axvline(0, color="#30363B", lw=3)
    ax.annotate(render_text(mirror_label), (0, 0), xytext=(7, 0),
                textcoords="offset points", rotation=90, ha="left", va="center",
                color="#30363B", fontsize=9)
    ax.set(xlim=(-0.5, 37), ylim=(-215, 215), xlabel=render_text(z_label),
           ylabel=render_text(y_label), title=render_text(title))
    ax.grid(alpha=0.13)
    handles, labels = ax.get_legend_handles_labels()
    # Threads are already T3–T0; keep the disk entry last.
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
              fontsize=8, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), frameon=False)
    return entry(
        fig, "disk_surfaces_and_paths_yz_fitted", "Fitted y–z geometry",
        "Fitted measured disk cross-sections at x=0 and orthogonal y–z projections "
        "of the four fitted straight thread paths. Nominal geometry is omitted. "
        "The mirror remains at z=0. Axial and transverse scales differ; a projected "
        "crossing does not establish physical overlap.",
    )


def incident_beam_geometry_figure(
    record, beam, *, view_geometry="nominal",
    title="Nominal disks and incident beam | {frequency_GHz:.3f} GHz",
):
    """Copy the setup perspective, replacing the paths with the prescribed input.

    The input lives on the horizontal virtual outer face z_D3,near + 1 mm,
    rather than following the measured curved/tilted disk surface.
    """
    figures = geometry_figures(
        record, view_geometry=view_geometry, show_threads=False, incident_beam=beam,
        view_title=render_text(title, frequency_GHz=float(beam["frequency_hz"][0]) / 1e9),
    )
    for item in figures[:-1]:
        plt.close(item["figure"])
    result = figures[-1]
    faces = record.get("nominal_disk_nearface_z_mm", NOMINAL_DISKS) if view_geometry == "nominal" else record["disk_nearface_z_mm"]
    reference_z_mm = float(np.asarray(faces)[-1] + 1)
    result.update(
        title=f"{view_geometry.capitalize()} disk geometry with incident beam",
        incident_reference_z_mm=reference_z_mm,
        caption="The same mirror, measured disk surfaces and perspective as the setup view, with threads omitted. "
                f"Colours show the prescribed incident-field magnitude at the horizontal outer reference plane z={reference_z_mm:.3f} mm from the mirror, "
                "centred on the disk axis. The beam enters toward decreasing z. "
                "Its Gaussian is fitted to the raw z=100 mm scan plane and normalized to 1 W over the whole transverse plane; "
                "only the displayed transverse window is cropped. The input plane does not follow the disk curvature or rigid tilt.",
    )
    return result


def delta_gamma_maps(maps):
    """Bead-induced reflection magnitude, including the profiled common scale.

    The saved finite-bead effective field is sqrt(abs(c * Q)). Thus the
    fitted response abs(c * conj(kappa * Q)) equals abs(kappa) times its square.
    This uses the directional-wave bead response, not simply abs(E)**2.
    Illustrative full-air maps formally continue this formula where physical
    bead clearance is insufficient; their physical support remains separate.
    """
    if "delta_gamma_magnitude" in maps:
        return maps["delta_gamma_magnitude"]
    factor = abs(kappa(maps["frequency_hz"]))[:, None, None, None]
    return factor * maps["field_proxy_V_per_m"] ** 2


def _field_section(maps, result, observable, frequency_GHz):
    """Four horizontal planes, masked on the support of the selected observable."""
    k = at_frequency(maps, frequency_GHz)
    if observable == "electric_field":
        full_air = CASE == "disk_tilts_threads"
        values = maps["unperturbed_magnitude_V_per_m" if full_air else "field_proxy_V_per_m"][k]
    elif observable == "unscaled_delta_gamma" and "unscaled_delta_gamma_magnitude" in maps:
        values = maps["unscaled_delta_gamma_magnitude"][k]
        full_air = True
    elif observable in ("delta_gamma", "unscaled_delta_gamma"):
        values = delta_gamma_maps(maps)[k]
        full_air = "delta_gamma_magnitude" in maps
        if observable == "unscaled_delta_gamma":
            # Older exports store only |c_nu * DeltaGamma_sim| on these planes.
            if result is None:
                raise ValueError("The fitted result is required to unscale this saved reflection map.")
            scale = abs(result["quadratic_scale"][at_frequency(result, frequency_GHz)])
            if not np.isfinite(scale) or scale == 0:
                raise ValueError(f"Regenerate the field map at {frequency_GHz:g} GHz to recover "
                                 "the unscaled reflection for a zero or nonfinite fitted scale.")
            values = values / scale
    else:
        raise ValueError("Choose electric_field, delta_gamma or unscaled_delta_gamma for horizontal sections.")
    support = maps.get("electric_field_support", maps["support"]) if full_air else maps["support"]
    if values.shape != support[k].shape or values.shape[0] != 4:
        raise ValueError("Maps must contain all four thread midpoint planes")
    return np.where(support[k], values, np.nan)


def _section_vmax(maps, sections):
    window = (abs(maps["x_m"][:, None]) <= 0.205) & (abs(maps["y_m"][None, :]) <= 0.205)
    return max(float(np.nanmax(section[:, window])) for section in sections)


def field_map_vmax(maps, *, observable="electric_field", frequencies_GHz=None, result=None):
    """Largest displayed value across selected frequencies and four threads."""
    frequencies = FREQUENCIES if frequencies_GHz is None else tuple(frequencies_GHz)
    return _section_vmax(maps, (_field_section(maps, result, observable, f) for f in frequencies))


def field_map_figures(
    maps,
    a,
    record,
    *,
    title_template="{case_title} | horizontal sections | {frequency_GHz:.3f} GHz",
    panel_title_template="T{thread_index}{held_out}\nz = {z_mm:.4f} mm",
    x_label="x [mm]",
    y_label="y [mm]",
    colorbar_label=None,
    held_out_label=" | held out",
    vmax=None,
    observable="electric_field",
    cmap=None,
    frequencies_GHz=None,
    show_threads=True,
):
    """Horizontal midpoint-plane sections; ``show_threads=False`` omits the projected thread paths."""
    reflection = observable in ("delta_gamma", "unscaled_delta_gamma")
    unscaled = observable == "unscaled_delta_gamma"
    frequencies = FREQUENCIES if frequencies_GHz is None else tuple(frequencies_GHz)
    cmap = ("cividis" if reflection else "viridis") if cmap is None else cmap
    x, y = maps["x_m"] * 1000, maps["y_m"] * 1000
    z = maps.get("thread_midpoint_z_mm", maps.get("thread_z_mm"))
    np.testing.assert_allclose(
        z, np.asarray(record["thread_endpoint_z_mm"]).mean(axis=1), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        maps["thread_endpoint_z_mm"], a["thread_endpoint_z_mm"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        maps["thread_endpoint_xy_m"], a["thread_endpoint_xy_m"], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        maps["disk_slopes"] * 1000, record["disk_slopes_mrad"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        maps["disk_nearface_z_m"] * 1000,
        record["disk_nearface_z_mm"],
        atol=1e-10,
        rtol=0,
    )
    unperturbed = CASE == "disk_tilts_threads"
    sections = [_field_section(maps, a, observable, f) for f in frequencies]
    vmax = _section_vmax(maps, sections) if vmax is None else float(vmax)
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("The field colour-scale maximum must be positive and finite.")
    suffix = "" if show_threads else "_no_threads"
    entries = []
    for f, section in zip(frequencies, sections):
        fig, axs = plt.subplots(
            2, 2, figsize=(6.5, 6.4), layout="constrained", sharex=True, sharey=True
        )
        for t, ax in enumerate(axs.flat):
            display = ax.pcolormesh(
                x,
                y,
                section[t].T,
                shading="auto",
                cmap=cmap,
                vmin=0,
                vmax=vmax,
                rasterized=True,
            )
            if show_threads:
                xy = a["xy_m"][a["thread_index"] == t] * 1000
                ax.plot(xy[:, 0], xy[:, 1], color="#333333", lw=2.1, ls=":")
                ax.plot(xy[:, 0], xy[:, 1], color="white", lw=1.1, ls=":")
            ax.add_patch(
                Circle((0, 0), RADIUS_MM, fc="none", ec="white", lw=0.8, ls="--")
            )
            ax.set(
                xlim=(-205, 205),
                ylim=(-205, 205),
                aspect="equal",
                title=render_text(
                    panel_title_template,
                    thread_index=t,
                    held_out=held_out_label if t not in FIT_THREADS else "",
                    z_mm=z[t],
                    frequency_GHz=f,
                ),
            )
            if t >= 2:
                ax.set_xlabel(x_label)
            if t % 2 == 0:
                ax.set_ylabel(y_label)
        colour_label = colorbar_label
        if colour_label is None:
            colour_label = r"$|\Delta\Gamma|$" if reflection else "$|E|$ [V/m]"
        fig.colorbar(display, ax=axs, shrink=0.84, label=colour_label)
        title_values = dict(case_title=TITLE, frequency_GHz=f)
        if unscaled and "quadratic_scale" in a:
            title_values["scale_magnitude"] = abs(a["quadratic_scale"][at_frequency(a, f)])
        fig.suptitle(render_text(title_template, **title_values), fontsize=10.5)
        if reflection:
            response = ("The finite-bead response is shown with the common scale set to one. "
                        if unscaled else "The finite-bead response includes the fitted common complex scale. ")
            figure = entry(
                fig,
                ("transverse_delta_gamma_unscaled_" if unscaled else "transverse_delta_gamma_")
                + f"{f:.3f}".replace(".", "p") + suffix,
                f"{'Unscaled predicted' if unscaled else 'Predicted'} reflection-change magnitude | {f:.3f} GHz",
                "Colours show the dimensionless magnitude of the predicted bead-induced complex reflection change. "
                + response + "Both predictions exclude the fixed endpoint-derived background. "
                "All four horizontal thread-midpoint sections share one colour scale" + (", path overlays" if show_threads else "") + " and disk-radius circles. "
                "The formula is displayed throughout the sampled air region; within one bead radius of a disk it is a formal continuation rather than a realizable bead-response prediction. Physical bead-clearance constraints in the fit are unchanged.",
            )
            source = "delta_gamma_magnitude" if "delta_gamma_magnitude" in maps else "field_proxy_V_per_m"
            if unscaled and "unscaled_delta_gamma_magnitude" in maps:
                source = "unscaled_delta_gamma_magnitude"
            figure.update(
                source_array=source,
                quantity="abs(kappa) * abs(Q)" if unscaled else "abs(kappa) * abs(c * Q)",
                common_scale_applied=not unscaled,
                units="dimensionless",
                colour_limits=[0.0, float(vmax)],
                finite_bead_response_applied=True,
                affine_background_included=False,
            )
            entries.append(figure)
        elif unperturbed:
            caption = (
                "Colours show the model's electric-field magnitude without the bead: the magnitude of the summed incoming and outgoing fields, including the amplitude scale determined from the spider data at the supplied geometry. "
                "Each panel is a horizontal section at its thread's midpoint z. "
                + SCOPE_DESCRIPTION
                + " "
                + ("The black/white dotted overlay marks one projected x/y path; a sloped thread generally leaves this plane. "
                   if show_threads else "")
                + "Fields are displayed on their saved air support. New full-grid results include the diffracted field beyond the disk edge; historical exports retain their original circular support. Finite-bead clearance does not restrict the unperturbed electric field. "
                "Dashed circles mark the 150 mm disk radius. All four threads and displayed frequencies share one colour scale."
            )
            figure = entry(
                fig,
                "transverse_fields_" + f"{f:.3f}".replace(".", "p") + suffix,
                f"Electric field magnitude | {f:.3f} GHz",
                caption,
            )
            figure.update(
                source_array="unperturbed_magnitude_V_per_m",
                quantity="sqrt(abs(c)) * abs(E_in + E_out)",
                units="V/m",
                colour_limits_V_per_m=[0.0, float(vmax)],
                finite_bead_response_applied=False,
            )
            entries.append(figure)
        else:
            entries.append(
                entry(
                    fig,
                    "transverse_fields_" + f"{f:.3f}".replace(".", "p") + suffix,
                    f"Illustrative midpoint planes | {f:.3f} GHz",
                    "These are horizontal model cross-sections at each saved endpoint-pair midpoint z. "
                    + SCOPE_DESCRIPTION
                    + " "
                    + ("White dotted lines show only projected x/y footprints; most points on a sloped chord lie outside this displayed plane. "
                       if show_threads else "")
                    + "The proxy includes the saved common amplitude √|c|. Blank pixels fail the physical-air/bead-clearance support mask. Dashed circles show the 150 mm aperture. Both frequencies share one colour scale.",
                )
            )
    return entries


def reference_figure(
    a,
    bands,
    reference,
    notice,
    *,
    title="Spider and full bead pull | saved normalizations",
    x_label="Frequency [GHz]",
    y_label="Boost factor $\\beta^2$",
    full_curve_label="Full bead pull",
    spider_curve_label="Spider bead pull",
    show_full=True,
    scaled=True,
):
    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")
    f = a["frequency_hz"] / 1e9
    fr = reference["frequency_hz"] / 1e9
    yr = reference["beta2_saved"]
    spider = a["beta2_conditional"] if scaled else a["beta2_received_geometry_only"]
    if show_full:
        ax.plot(fr, yr, color="#42484D", ls="--", lw=1.6, label=full_curve_label)
    ax.plot(f, spider, color=COLOR, lw=1.8, label=spider_curve_label)
    ax.set(
        xlim=(20, 22),
        ylim=(
            0,
            1.08 * (max(np.max(yr), np.max(spider)) if show_full else np.max(spider)),
        ),
        xlabel=x_label,
        ylabel=y_label,
        title=title,
    )
    if show_full:
        ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.15)
    return entry(
        fig,
        (
            "boost_full_reference"
            if show_full
            else ("boost_spider_only" if scaled else "boost_spider_unscaled")
        ),
        "Full bead pull and spider boost" if show_full else "Spider boost",
        notice
        + " Curves are shown without uncertainty bands. "
        + (
            "Shared axes cover 20–22 GHz; the full reference has native support only from 20.5 to 21.5 GHz. No rescaling, extrapolation or fitted frequency alignment is applied."
            if show_full
            else "Only the saved spider curve is displayed."
        )
        + (
            ""
            if scaled
            else " The geometry-only receive boost is shown without the fitted |c| multiplier."
        ),
    )


def scale_factor_figure(
    a,
    *,
    title="{case_title} | fitted scale factor",
    x_label="Frequency [GHz]",
    y_label=r"Scale factor $|c_\nu|$",
    scale_label="Common scale, T0–T3",
    fit_bins_label_template=None,
    magnitude_phase=False,
    phase_y_label=r"Phase $\arg(c_\nu)$ [°]",
):
    """Plot the boost scale |c|, optionally with the phase of the same fitted c."""
    coefficient = a["quadratic_scale"]
    scale = np.abs(coefficient)
    frequency = a["frequency_hz"] / 1e9
    if magnitude_phase:
        fig, (ax, phase_ax) = plt.subplots(2, 1, figsize=(6.5, 5.4), sharex=True, layout="constrained")
        phase_ax.plot(*phase_trace(frequency, coefficient), color=COLOR, marker=".", ms=2.5)
        phase_ax.set(ylabel=render_text(phase_y_label), ylim=(-180, 180),
                     yticks=[-180, -90, 0, 90, 180])
    else:
        fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.plot(frequency, scale, color=COLOR, label=render_text(scale_label))
    selection_caption = ""
    if fit_bins_label_template:
        selected = a["eligible"].astype(bool)
        count = int(selected.sum())
        ax.plot(
            frequency[selected], scale[selected], "o", color="#E69F00", ms=5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3,
            label=render_text(fit_bins_label_template, fit_bin_count=count),
        )
        selection_caption = f"Dots mark the {count} frequencies selected for the geometry fit. "
    ax.set(xlim=(20, 22), ylim=(0, 1.18 * scale.max()),
           ylabel=render_text(y_label), title=render_text(title, case_title=TITLE))
    fig.axes[-1].set_xlabel(render_text(x_label))
    for axis in fig.axes:
        axis.grid(alpha=0.15)
    ax.legend(fontsize=7.8, ncol=2)
    if magnitude_phase:
        return entry(
            fig, "boost_scale_factor_magnitude_phase", "Scale factor magnitude and phase",
            f"{selection_caption}The magnitude multiplies the geometry-only boost. The phase rotates "
            "the predicted complex bead response and is shown in degrees with line breaks at ±180°.",
        )
    return entry(
        fig, "boost_scale_factor", "Boost scale factor",
        "Magnitude of the saved common complex reflection-response coefficient. "
        "This dimensionless factor multiplies the geometry-only boost: beta_scaled² = |c| beta_geometry². "
        "The corresponding field-amplitude multiplier is sqrt(|c|). "
        f"{selection_caption}No additional fit or normalization is applied.",
    )


def scale_factor_components_figure(
    a,
    *,
    title="{case_title} | fitted scale factor",
    x_label="Frequency [GHz]",
    real_y_label=r"Real part $\mathrm{Re}(c_\nu)$",
    imaginary_y_label=r"Imaginary part $\mathrm{Im}(c_\nu)$",
    scale_label="Common scale, T0–T3",
):
    """Show the signed components of the fitted complex scale on matching axes."""
    frequency = a["frequency_hz"] / 1e9
    coefficient = a["quadratic_scale"]
    fig, (real_ax, imaginary_ax) = plt.subplots(
        2, 1, figsize=(6.5, 5.4), sharex=True, sharey=True, layout="constrained"
    )
    for axis, values, label in ((real_ax, coefficient.real, real_y_label),
                                (imaginary_ax, coefficient.imag, imaginary_y_label)):
        axis.plot(frequency, values, color=COLOR, label=render_text(scale_label))
        axis.axhline(0, color=GREY, lw=0.7, zorder=1)
        axis.set_ylabel(render_text(label))
        axis.grid(alpha=0.15)
    limit = max(abs(bound) for bound in real_ax.get_ylim())
    real_ax.set(ylim=(-limit, limit), title=render_text(title, case_title=TITLE))
    real_ax.legend(fontsize=7.8)
    imaginary_ax.set(xlim=(20, 22), xlabel=render_text(x_label))
    return entry(
        fig, "boost_scale_factor_real_imaginary", "Scale factor real and imaginary parts",
        "Both panels use the same vertical scale. The square root of the sum of the "
        "squared components gives the magnitude applied to the boost.",
    )


def _unscaled_reflection_residual(result, positions):
    measured = result["observed_S22"][:, positions] - result["fitted_background"][:, positions]
    error = result["template_S22"][:, positions] - measured
    signal_norm = np.linalg.norm(measured, axis=1)
    return np.divide(np.linalg.norm(error, axis=1), signal_norm,
                     out=np.full_like(signal_norm, np.nan), where=signal_norm > 0)


def combined_residual_figure(
    a,
    control=None,
    *,
    stem=None,
    unscaled_model=False,
    nominal_result=None,
    unscaled_nominal=False,
    profile_frequency_GHz=None,
    title_template="{case_title} | {residual_title}",
    x_label="Frequency [GHz]",
    combined_y_label="Relative residual [%]",
    objective_label_template="Residual | T3–T0",
    objective_style=None,
    fit_bins_label_template=None,
    control_label="New fixed-thread tilts | same all-four objective",
):
    """Plot pooled residuals. Set unscaled_nominal to show the nominal model at unit scale."""
    key = "geometry_relative_residual" if unscaled_model else "relative_residual"
    combined_residual = a[key]
    mixed_scaling = nominal_result is not None and unscaled_nominal and not unscaled_model
    show_zero_model = unscaled_model or mixed_scaling
    if nominal_result is not None and not np.array_equal(nominal_result["frequency_hz"], a["frequency_hz"]):
        raise ValueError("Nominal and fitted residuals must use the same frequency grid.")
    combined_fig, combined_ax = plt.subplots(
        figsize=(6.5, 3.6), layout="constrained"
    )
    f = a["frequency_hz"] / 1e9
    if nominal_result is not None:
        nominal_key = "geometry_relative_residual" if unscaled_nominal else key
        combined_ax.plot(f, 100 * nominal_result[nominal_key],
                         label="Nominal geometry (unscaled)" if mixed_scaling else "Nominal geometry",
                         **NOMINAL_RESIDUAL_STYLE)
    combined_ax.plot(
        f,
        100 * combined_residual,
        label=render_text(objective_label_template, scope=SCOPE),
        **(objective_style or {"color": COLOR}),
    )
    if fit_bins_label_template:
        use = a["eligible"].astype(bool)
        combined_ax.plot(
            f[use], 100 * combined_residual[use], "o", color="#E69F00", ms=5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3,
            label=render_text(fit_bins_label_template, fit_bin_count=int(use.sum())),
        )
    if control is not None:
        control_residual = (_unscaled_reflection_residual(control, slice(None)) if unscaled_model
                            else control["all_thread_residual"])
        combined_ax.plot(
            control["frequency_hz"] / 1e9,
            100 * control_residual,
            color=GREY,
            ls="--",
            label=control_label,
        )
    if show_zero_model:
        combined_ax.axhline(100, color=GREY, lw=1, ls="--", zorder=1, label="Zero model (100%)")
    if profile_frequency_GHz is not None:
        i = at_frequency(a, profile_frequency_GHz)
        combined_ax.plot(f[i], 100 * combined_residual[i], marker="D", ls="none", ms=7,
                         mfc="none", mec="black", mew=1.3, zorder=4,
                         label=f"{f[i]:.3f} GHz ({100 * combined_residual[i]:.1f}%)")
    combined_ax.set(
        xlim=(20, 22),
        ylim=(0, None if show_zero_model else 105),
        title=render_text(title_template, case_title=TITLE,
                          residual_title="residual before scaling" if unscaled_model else "fit quality"),
        ylabel=combined_y_label,
        xlabel=x_label,
    )
    combined_ax.grid(alpha=0.15)
    combined_ax.legend(fontsize=7.8, ncol=3 if nominal_result is not None else 2)
    if mixed_scaling:
        return entry(combined_fig, stem or "unscaled_nominal_and_scaled_fitted_residual",
                     "Combined residual at unscaled nominal and scaled fitted geometry",
                     "The nominal model uses unit scale. The fitted model uses its fitted complex scale "
                     "at each frequency. Both curves use the same background-subtracted measurements.")
    if unscaled_model:
        return entry(combined_fig, stem or "objective_before_scaling", "Residual before scaling",
                     f"The unscaled model and the background-subtracted data use {SCOPE}. "
                     "The dashed line is the residual for a model that predicts zero bead response.")
    return entry(
        combined_fig,
        stem or "objective_comparison",
        "Relative residual",
        "The normalized fit residual is displayed as a percentage; it is not a response scale factor. "
        f"The curve uses {SCOPE}. "
        + (
            "T0 is a held-out prediction and does not determine the common coefficient. "
            if len(FIT_THREADS) == 3
            else (
                "The dashed control uses the new fixed-thread tilt geometry, with its common coefficient reprofiled on the same four chords; geometry is not refitted for this diagnostic. "
                if control is not None
                else ""
            )
        )
        + "Equal sample weights within a frequency give stronger signals more influence. A small pooled residual does not imply agreement on each weak thread.",
    )


def residual_figures(
    a,
    control=None,
    *,
    unscaled_model=False,
    profile_frequency_GHz=None,
    title_template="{case_title} | {residual_title}",
    individual_title_template="{case_title} | individual-thread residuals{scaling_suffix}",
    x_label="Frequency [GHz]",
    combined_y_label="Relative residual [%]",
    individual_y_label="Individual residual [%]",
    objective_label_template="Residual | T3–T0",
    fit_bins_label_template=None,
    control_label="New fixed-thread tilts | same all-four objective",
    thread_label_template="T{thread_index}{held_out}",
    held_out_label=" | held out",
):
    """Plot the normalized complex residual at the saved geometry, pooled and per thread."""
    combined = combined_residual_figure(
        a, control, unscaled_model=unscaled_model, profile_frequency_GHz=profile_frequency_GHz,
        title_template=title_template, x_label=x_label, combined_y_label=combined_y_label,
        objective_label_template=objective_label_template, fit_bins_label_template=fit_bins_label_template,
        control_label=control_label,
    )
    if unscaled_model:
        individual_residuals = np.column_stack([
            _unscaled_reflection_residual(a, a["thread_index"] == thread) for thread in range(4)
        ])
    else:
        individual_residuals = a["relative_residual_by_thread"]
    individual_fig, individual_ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    f = a["frequency_hz"] / 1e9
    for t in range(4):
        individual_ax.plot(
            f, 100 * individual_residuals[:, t], lw=1.2, color=THREAD_COLORS[t],
            label=render_text(thread_label_template, thread_index=t,
                              held_out=held_out_label if t not in FIT_THREADS else ""),
        )
    if unscaled_model:
        individual_ax.axhline(100, color=GREY, lw=1, ls="--", zorder=1, label="Zero model (100%)")
    individual_ax.set(
        xlim=(20, 22), yscale="log",
        title=render_text(individual_title_template, case_title=TITLE,
                          scaling_suffix=" before scaling" if unscaled_model else ""),
        ylabel=individual_y_label, xlabel=x_label,
    )
    if not unscaled_model:
        individual_ax.set_ylim(1, 1e4)
    individual_ax.grid(alpha=0.15)
    individual_ax.legend(fontsize=7.8, ncol=3 if unscaled_model else 4, reverse=True)
    if unscaled_model:
        individual = entry(individual_fig, "individual_thread_residuals_before_scaling",
                           "Individual-thread residuals before scaling",
                           "Each thread's complex model error is normalized by its own measured bead response, "
                           "with the scale fixed to one. The dashed line marks the zero-model residual.")
        return [combined, individual]
    individual = entry(
        individual_fig,
        "individual_thread_residuals",
        "Individual-thread residuals",
        "Each thread's normalized residual is displayed as a percentage on a logarithmic vertical scale. "
        "All threads use the same fitted common coefficient. "
        + (
            "T0 is a held-out prediction and does not determine the common coefficient."
            if len(FIT_THREADS) == 3
            else "All four threads enter the common-scale fit."
        ),
    )
    return [combined, individual]


def reference_field_figure(
    sections,
    reference,
    *,
    spider_estimates=None,
    frequency_GHz=20.825,
    title_template="Full versus spider bead pull | {frequency_GHz:.4f} GHz",
    x_label="Distance outward from each fitted mirror [mm]",
    y_label="$|E_T|$ [V m]",
    effective_field_title="Finite-bead effective field",
    deconvolved_field_title="Deconvolved field",
    full_bead_label="Full | bead model at mean parameters",
    spider_bead_label="Spider | 3D bead model",
    full_measured_label="Full | measured integrals",
    spider_measured_label="Spider | radial line reconstruction",
    full_curve_label="Full | model at mean parameters",
    spider_curve_label="Spider | 3D horizontal sections",
    thread_label_template="T{thread_index}",
):
    """Absolute field integrals with the same two panels as the 1D comparison.

    Spider measurement-derived points are optional rotational line reconstructions,
    not the complex-reflection samples fitted by the 3D model.
    """
    k = at_frequency(sections, frequency_GHz)
    kr = at_frequency(reference, frequency_GHz)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True, layout="constrained")
    z = sections["z_m"]
    context = dict(frequency_GHz=frequency_GHz)
    for axis, reference_key, spider_key, full_label, spider_label in (
        (axes[0], "bead_field_Vm", "bead_field_Vm", full_bead_label, spider_bead_label),
        (axes[1], "field_Vm", "field_Vm", full_curve_label, spider_curve_label),
    ):
        axis.plot(
            reference["z_m"] * 1000,
            abs(reference[reference_key][kr]),
            "--" if axis is axes[0] else "-",
            color="#42484D",
            lw=1.6,
            label=render_text(full_label, **context),
        )
        axis.plot(
            z * 1000,
            abs(sections[spider_key][k]),
            "--" if axis is axes[0] else "-",
            color=COLOR,
            lw=1.7,
            label=render_text(spider_label, **context),
        )
    axes[0].scatter(
        reference["measured_z_m"] * 1000,
        abs(reference["measured_field_Vm"]),
        facecolors="white",
        edgecolors="#42484D",
        s=23,
        zorder=5,
        label=render_text(full_measured_label, **context),
    )
    midpoint = sections["thread_midpoint_z_mm"]
    if spider_estimates is not None:
        axes[0].scatter(
            midpoint,
            abs(spider_estimates),
            color="#e88a45",
            edgecolors="white",
            s=48,
            zorder=6,
            label=render_text(spider_measured_label, **context),
        )
        for thread, position, value in zip(range(4), midpoint, abs(spider_estimates)):
            axes[0].annotate(
                render_text(thread_label_template, thread_index=thread),
                (position, value),
                xytext=(5, 6),
                textcoords="offset points",
                color=THREAD_COLORS[thread],
                fontsize=8.5,
            )
    indices = np.array([np.argmin(abs(z - position * 0.001)) for position in midpoint])
    for thread, position, i in zip(range(4), midpoint, indices):
        if (
            i < len(z)
            and abs(z[i] - position * 0.001) < 1e-12
            and np.isfinite(sections["field_Vm"][k, i])
        ):
            value = abs(sections["field_Vm"][k, i])
            axes[1].plot(position, value, "o", ms=4, color=COLOR)
            axes[1].annotate(
                render_text(thread_label_template, thread_index=thread),
                (position, value),
                xytext=(5, 6),
                textcoords="offset points",
                color=THREAD_COLORS[thread],
                fontsize=8.5,
            )
    extent = sections["disk_radius_m"] * np.linalg.norm(sections["disk_slopes"], axis=1)
    bounds = sections.get("disk_face_z_bounds_m")
    disk_intervals = (
        [(min(face[:, 0]), max(face[:, 1])) for face in bounds]
        if bounds is not None else
        [(near - half_range, near + 0.001 + half_range)
         for near, half_range in zip(sections["disk_nearface_z_m"], extent)]
    )
    for axis in axes:
        for low, high in reference["disk_edges_m"]:
            axis.axvspan(low * 1000, high * 1000, color="0.5", alpha=0.13, zorder=0)
        for low, high in disk_intervals:
            axis.axvspan(
                low * 1000,
                high * 1000,
                facecolor=COLOR,
                alpha=0.06,
                edgecolor=COLOR,
                ls=":",
                lw=1,
                zorder=0,
            )
        axis.set(xlim=(0, z[-1] * 1000), ylim=(0, None), ylabel=render_text(y_label))
        axis.grid(alpha=0.15)
        axis.legend(fontsize=8)
    axes[0].set_title(render_text(effective_field_title))
    axes[1].set_title(render_text(deconvolved_field_title))
    axes[1].set_xlabel(render_text(x_label))
    fig.suptitle(render_text(title_template, **context))
    return entry(
        fig,
        "fields_full_reference_" + f"{frequency_GHz:.3f}".replace(".", "p"),
        "Full-reference and spider field integrals",
        "Top: full-scan measured integrals, its saved finite-bead model, the 3D finite-bead integral, and the same rotational line reconstructions as the 1D workflow for T0–T3. These spider estimates are diagnostics, not 3D fit inputs, and are placed at the fitted thread midpoints. Bottom: model field integrals without the bead. The 3D curves integrate horizontal 150 mm-radius sections; missing sections intersect curved/tilted disks or lack full bead clearance. Grey bands mark full-reference disks; pale magenta bands cover the measured curved and tilted spider disks. Geometry and fitted scale are unchanged.",
    )
