"""Matched comparisons of the two complex-scale geometry objectives."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

from .geometry_modes import GEOMETRY_MODES, saved_geometry_mode
from .analysis_3d_plots import load, entry
from .analysis_3d_reports import geometry_rms_grid
from .time_gating import preprocessing_metadata

STYLES = {
    "profiled": ("Scale fitted during geometry", "#0072B2"),
    "after_geometry": ("Scale fitted after geometry", "#D55E00"),
}


def nominal_residual_spectrum_figure(report, *, title="Bead-response residual at nominal geometry"):
    """Compare the unscaled and scaled nominal model at each selected frequency."""
    nominal = report.nominal_result
    quality = float(report.result["profile_quality_threshold"])
    gate = preprocessing_metadata(report.result)["time_gate_enabled"]
    fig, ax = plt.subplots(figsize=(9.4, 4.2), layout="constrained")
    use = nominal["eligible"].astype(bool)
    frequencies = nominal["frequency_hz"][use] / 1e9
    for key, stage, marker, label in (
        ("geometry_relative_residual", "after_geometry", "o", "Scale factor fixed at one"),
        ("relative_residual", "profiled", "s", "Scale factor fitted at each frequency"),
    ):
        values = 100 * nominal[key][use]
        rms = np.sqrt(np.mean(values**2))
        ax.scatter(frequencies, values, s=26, marker=marker, color=STYLES[stage][1],
                   label=f"{label} | RMS {rms:.1f}%", zorder=3)
    ax.axhline(100, ls="--", lw=1, color="0.45", label="Zero predicted bead response (100%)")
    gate_label = "With time gating" if gate else "Without time gating"
    ax.set(title=f"{gate_label} | {use.sum()} selected frequencies | q < {quality:.2f}",
           xlabel="Frequency [GHz]", ylabel="Relative bead-response residual [%]", ylim=(0, None))
    ax.legend()
    fig.suptitle(title)
    return entry(fig, "nominal_geometry_residual_by_frequency", title,
                 "Each point compares the nominal model with the complex bead response on T0–T3 "
                 "at one selected frequency. The legend gives the RMS across those frequencies.")


def nominal_geometry_rms_figure(
    report, root=".", *, title="RMS residual",
    geometry_labels=None,
    scale_labels=("Scale factor during fit", "Scale factor after fit"),
    gate_labels=("Without time gating", "With time gating"),
    include_postfit_scale=False,
):
    """Compare nominal and fitted RMS for the geometry modes listed in geometry_labels."""
    if geometry_labels is None:
        geometry_labels = {
            "var": "Disks and thread endpoints fitted",
            "tFix": "Disks fitted, thread endpoints fixed",
            "dFix": "Disks fixed, thread endpoints fitted",
            "seq": "Thread endpoints fitted first, then disks",
        }
    quality = float(report.result["profile_quality_threshold"])
    grid = geometry_rms_grid(quality, root, geometry_modes=geometry_labels,
                             include_postfit_scale=include_postfit_scale)
    during_label, after_label = scale_labels
    groups = [("during", during_label), ("after", after_label)]
    if include_postfit_scale:
        groups = [("after", "no scaling"), ("after_scaled", after_label), ("during", during_label)]
    labels, rows, headings = [], [], []
    for policy, label in groups:
        headings.append(len(labels))
        labels.append(label)
        for mode in GEOMETRY_MODES:
            if any((gate, policy, mode) in grid for gate in (False, True)):
                rows.append((len(labels), policy, mode))
                labels.append(geometry_labels[mode])

    height = 7.2 if include_postfit_scale else 6.3
    fig, axes = plt.subplots(1, 2, figsize=(13.2, height), sharex=True, sharey=True,
                             layout="constrained")
    largest_rms = max(max(nom, fit) for _, nom, fit in grid.values())
    xmax = 1.15 * 100 * max(1, largest_rms)
    for gate, gate_label, ax in zip((False, True), gate_labels, axes):
        data = [(y, *grid[gate, policy, mode]) for y, policy, mode in rows
                if (gate, policy, mode) in grid]
        y, counts, nominal, fitted = np.asarray(data).T
        nominal, fitted = 100 * nominal, 100 * fitted
        ax.hlines(y, fitted, nominal, color="#91a2ad", lw=1.7)
        nominal_line = ax.vlines(nominal, y - 0.5, y + 0.5, color="#354d5d",
                                 linestyles="--", lw=1.1, zorder=1)
        nominal_points = ax.scatter(nominal, y, marker="o", s=67, facecolor="white",
                                    edgecolor="#354d5d", linewidth=1.5, zorder=3, label="Nominal geometry")
        fitted_points = ax.scatter(fitted, y, marker="s", s=46, color="#0072B2",
                                   zorder=4, label="Fitted geometry")
        for row, nom, fit in zip(y, nominal, fitted):
            side = 1 if nom >= fit else -1
            for value, direction in ((nom, side), (fit, -side)):
                ax.annotate(f"{value:.1f}", (value, row), (7 * direction, 0), textcoords="offset points",
                            ha="left" if direction > 0 else "right", va="center", fontsize=11)
        count_label = (f"{int(counts[0])} selected frequencies" if np.all(counts == counts[0])
                       else "Frequencies selected separately for each fit")
        ax.set_title(f"{gate_label}\n{count_label}", fontsize=13, pad=8)
        ax.set(xlim=(0, xmax), ylim=(len(labels) - .36, -.55))
        ax.set_xlabel("Relative RMS residual [%]", fontsize=12)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", labelsize=11)
        ax.grid(visible=False, axis="y")
    axes[0].set_yticks(range(len(labels)), labels, fontsize=11)
    for index in headings:
        axes[0].get_yticklabels()[index].set_fontweight("bold")
    fig.suptitle(title, fontsize=16)
    fig.legend([(nominal_line, nominal_points), fitted_points],
               [nominal_points.get_label(), fitted_points.get_label()],
               loc="outside lower center", ncol=2, frameon=False, fontsize=11)
    caption = ("Each row compares the same selected frequencies before and after fitting the geometry. "
               "The dashed line marks the nominal RMS for that row. ")
    if include_postfit_scale:
        return entry(fig, "nominal_geometry_rms_scaled_and_unscaled", title, caption +
                     "The unscaled section shows the scale-after geometries at unit scale. In both scaled "
                     "sections, each geometry uses its own complex scale fitted at each frequency.")
    return entry(fig, "nominal_geometry_rms", title, caption +
                 "When the scale is fitted during geometry optimization, both RMS values include it. "
                 "When the scale is fitted afterwards, both values use a scale factor of one.")


def validate_comparison(cases):
    """Reject comparisons that change the measured samples or frequency mask."""
    reference = cases["after_geometry"]["result"]
    other = cases["profiled"]["result"]
    mode = saved_geometry_mode(reference)
    if mode != saved_geometry_mode(other):
        raise ValueError("Scale-fit comparison has different geometry modes")
    for key in (
        "frequency_hz",
        "observed_S22",
        "fitted_background",
        "trace_index",
        "thread_index",
        "xy_m",
        "signed_line_m",
        "eligible",
    ):
        if not np.array_equal(reference[key], other[key]):
            raise ValueError(f"Scale-fit comparison has different {key}")
    for stage in STYLES:
        if str(cases[stage]["result"]["scale_fit_stage"]) != stage:
            raise ValueError(f"Wrong scale-fit stage in {stage} result")
    fingerprints = [cases[stage]["manifest"]["input_fingerprints"] for stage in STYLES]
    if fingerprints[0] != fingerprints[1]:
        raise ValueError("Scale-fit comparison has different input fingerprints")
    searches = [cases[stage]["manifest"].get("search") for stage in STYLES]
    if (searches[0] is None) != (searches[1] is None):
        raise ValueError("Scale-fit comparison uses different geometry search policies")
    if searches[0] is not None:
        keys = ["seed", "samples", "loss_tie_tolerance"]
        if mode != "seq":
            keys.extend(("restarts", "candidate_pool_sha256"))
        for key in keys:
            if searches[0].get(key) != searches[1].get(key):
                raise ValueError(f"Scale-fit comparison has different search {key}")
    starts = [cases[stage]["manifest"]["initial_parameters"] for stage in STYLES]
    if mode == "seq":
        np.testing.assert_array_equal(starts[0][:9], starts[1][:9])
        for stage, initial in zip(STYLES, starts):
            parent = cases[stage]["manifest"]["thread_fit"]
            if parent["scale_fit_stage"] != stage:
                raise ValueError("The sequential thread fit uses a different scale policy")
            np.testing.assert_array_equal(initial[9:], parent["endpoint_shifts_mm"])
            np.testing.assert_array_equal(cases[stage]["result"]["parameters"][9:], initial[9:])
    elif not np.array_equal(*starts):
        raise ValueError("Scale-fit comparison has different nominal starts")
    if saved_geometry_mode(reference) == "dFix":
        for stage, initial in zip(STYLES, starts):
            np.testing.assert_array_equal(cases[stage]["result"]["parameters"][:9], initial[:9])
        np.testing.assert_allclose(reference["beta2_received_geometry_only"], other["beta2_received_geometry_only"], rtol=1e-8)
    return cases


def load_comparison(root="data/3d/scale_comparison"):
    root = Path(root)
    cases = {}
    for stage in STYLES:
        folder = root / stage
        cases[stage] = dict(
            result=load(folder / "disk_tilts_threads.npz"),
            bands=load(folder / "conditional_bands.npz"),
            geometry=json.loads((folder / "disk_tilts_threads.json").read_text()),
            manifest=json.loads((folder / "run_manifest.json").read_text()),
        )
    return validate_comparison(cases)


def search_history_figure(cases, nominal_only, historical):
    """Distinguish search changes from changes to the forward calculation."""
    current = cases["profiled"]["result"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for a, label, color, style in (
        (historical, "Historical: best of 3 starts, 35 bins", "#777777", "--"),
        (nominal_only, "Current: nominal start only, 23 bins", "#CC79A7", ":"),
        (current, "Current: nominal + 2 restarts, 23 bins", "#0072B2", "-"),
    ):
        ax.plot(a["frequency_hz"] / 1e9, a["beta2_conditional"],
                label=label, color=color, ls=style)
    ax.set(xlabel="Frequency [GHz]", ylabel=r"Scaled boost factor $\beta^2$",
           title="Scale fitted during geometry: effect of geometry search",
           xlim=(20.65, 21.10), ylim=(0, None))
    ax.legend()
    fig.tight_layout()
    return entry(
        fig, "geometry_search_history", "Geometry search and historical boost",
        "The two current curves share physics, raw samples and selected frequencies; "
        "only the search differs. Historical inputs used 324 samples and 35 selected "
        "frequencies. All candidate selection minimizes the response residual, not boost.",
    )


def summary_markdown(cases):
    validate_comparison(cases)
    metrics = {}
    for stage, case in cases.items():
        a, g, m = case["result"], case["geometry"], case["manifest"]
        use = a["eligible"]
        peak = int(np.argmax(a["beta2_conditional"]))
        k = int(np.flatnonzero(a["frequency_hz"] == 20.825e9)[0])
        clearance = g["minimum_continuous_bead_surface_clearance_mm"]
        if abs(clearance) < 0.00005:
            clearance = 0.0  # Avoid displaying signed round-off as -0.0000.
        metrics[stage] = [
            f"{np.sqrt(np.mean(a['geometry_relative_residual'][use]**2))*100:.2f}%",
            f"{np.sqrt(np.mean(a['relative_residual'][use]**2))*100:.2f}%",
            f"{a['beta2_conditional'][peak]:.2f}",
            f"{a['frequency_hz'][peak]/1e9:.3f} GHz",
            f"{a['beta2_conditional'][k]:.2f}",
            f"{a['beta2_received_geometry_only'][k]:.2f}",
            f"{np.median(abs(a['quadratic_scale'][use])):.2f}",
            str(m.get("starts", 1)),
            str(m["iterations"]),
            f"{clearance:.4f} mm",
        ]
    labels = [
        "Unscaled complex RMS, selected bins",
        "Post-scale complex RMS, selected bins",
        "Peak scaled boost",
        "Frequency of peak scaled boost",
        "Scaled boost at 20.825 GHz",
        "Unscaled boost at 20.825 GHz",
        "Median magnitude of cν, selected bins",
        "Local optimizer runs",
        "Iterations over all runs",
        "Minimum conservative bead clearance",
    ]
    lines = [
        "| Quantity | Scale during geometry | Scale after geometry |",
        "|---|---:|---:|",
    ]
    lines += [
        f'| {label} | {metrics["profiled"][i]} | {metrics["after_geometry"][i]} |'
        for i, label in enumerate(labels)
    ]
    return "\n".join(lines)


def post_scale_residual_figure(
    cases, *,
    title="Complex residual after applying cν at fixed geometry",
    x_label="Frequency [GHz]",
    y_label="Post-scale residual [%]",
    scale_during_label="Scale fitted during geometry",
    scale_after_label="Scale fitted after geometry",
):
    """Standalone copy of the lower panel of the complex-residual comparison."""
    validate_comparison(cases)
    figure, axis = plt.subplots(figsize=(10, 4.2))
    for stage, (_, color) in STYLES.items():
        result = cases[stage]["result"]
        frequency = result["frequency_hz"] / 1e9
        residual = 100 * result["relative_residual"]
        label = scale_during_label if stage == "profiled" else scale_after_label
        axis.plot(frequency, residual, color=color, label=label)
    axis.set(xlabel=x_label, ylabel=y_label, title=title, ylim=(0, 105), xlim=(20, 22))
    axis.legend()
    figure.tight_layout()
    return entry(
        figure, "post_scale_residuals", "Post-scale residual comparison",
        "Both fitted geometries are compared using the same post-scale complex residual. "
        "These curves also appear in the lower panel of the two-panel residual comparison.",
    )


def comparison_figures(cases, *, legacy=None, frequency_GHz=20.825):
    validate_comparison(cases)
    entries = []
    f = cases["after_geometry"]["result"]["frequency_hz"] / 1e9
    for zoom in (False, True):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for stage, (label, color) in STYLES.items():
            a, b = cases[stage]["result"], cases[stage]["bands"]
            ax.plot(f, a["beta2_conditional"], color=color, label=label)
            ax.fill_between(
                f,
                b["quantiles"][:, 1],
                b["quantiles"][:, 3],
                color=color,
                alpha=0.14,
                lw=0,
            )
        if legacy is not None:
            ax.plot(
                legacy["frequency_hz"] / 1e9,
                legacy["beta2_conditional"],
                color="#777777",
                ls="--",
                lw=1.1,
                label="Historical: best of 3 starts (35 bins)",
            )
        ax.set(
            xlabel="Frequency [GHz]",
            ylabel=r"Scaled boost factor $\beta^2$",
            title="Scale-fit policy comparison" + (" | resonance" if zoom else ""),
            xlim=(20.65, 21.10) if zoom else (20, 22),
            ylim=(0, None),
        )
        ax.legend()
        fig.tight_layout()
        entries.append(
            entry(
                fig,
                "scaled_boost" + ("_zoom" if zoom else ""),
                "Scaled boost comparison",
                "Both fits use the same measured inputs and search design. Shading covers the 16th to 84th percentiles of the fitted-scale bootstrap at fixed geometry. The historical fit used three starts and a different selection of samples and frequencies.",
            )
        )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for stage, (label, color) in STYLES.items():
        ax.plot(
            f,
            cases[stage]["result"]["beta2_received_geometry_only"],
            color=color,
            label=label,
        )
    ax.set(
        xlabel="Frequency [GHz]",
        ylabel=r"Unscaled boost factor $\beta^2$",
        title="Geometry-only boost, before applying cν",
        xlim=(20, 22),
        ylim=(0, None),
    )
    ax.legend()
    fig.tight_layout()
    entries.append(
        entry(
            fig,
            "unscaled_boost",
            "Unscaled boost comparison",
            "Receive-coupled model boost at each fitted geometry, before the common scale is applied.",
        )
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for stage, (label, color) in STYLES.items():
        a = cases[stage]["result"]
        for ax, key in zip(axes, ("geometry_relative_residual", "relative_residual")):
            ax.plot(f, 100 * a[key], color=color, label=label)
    axes[0].set(
        yscale="log",
        ylabel="Unscaled residual [%]",
        title="Complex residual with cν = 1",
    )
    axes[1].set(
        xlabel="Frequency [GHz]",
        ylabel="Post-scale residual [%]",
        title="Complex residual after applying cν at fixed geometry",
        ylim=(0, 105),
        xlim=(20, 22),
    )
    axes[0].legend()
    fig.tight_layout()
    entries.append(
        entry(
            fig,
            "complex_residuals",
            "Unscaled and post-scale residuals",
            "Both residual definitions are evaluated for both geometries. The upper panel uses a logarithmic y axis. The two optimizers minimize different objectives.",
        )
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    selected = cases["after_geometry"]["result"]["eligible"]
    for stage, (label, color) in STYLES.items():
        c = cases[stage]["result"]["quadratic_scale"]
        axes[0].plot(f, abs(c), color=color, label=label)
        axes[1].plot(f, np.rad2deg(np.angle(c)), color=color, lw=0.9)
        axes[0].scatter(
            f[selected],
            abs(c[selected]),
            color=color,
            s=16,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
    axes[0].set(
        yscale="log",
        ylabel=r"$|c_\nu|$",
        title="Common complex scale at the final geometry",
    )
    axes[0].axhline(1, color="#777777", ls=":", lw=1)
    axes[0].legend()
    axes[1].set(
        xlabel="Frequency [GHz]",
        ylabel=r"$\arg(c_\nu)$ [degrees]",
        ylim=(-185, 185),
        xlim=(20, 22),
    )
    fig.tight_layout()
    entries.append(
        entry(
            fig,
            "complex_scales",
            "Final complex scales",
            "The same analytic scale estimate is evaluated at each final geometry. Scale magnitude is the boost multiplier; phase is shown on its principal branch.",
        )
    )
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    for stage, (label, color) in STYLES.items():
        g = cases[stage]["geometry"]
        dx = -0.08 if stage == "profiled" else 0.08
        axes[0].plot(np.arange(3) + dx, g["gaps_mm"], "o-", color=color, label=label)
        axes[1].plot(
            np.arange(6) + dx,
            np.array(g["disk_slopes_mrad"]).ravel(),
            "o-",
            color=color,
        )
        axes[2].plot(
            np.arange(8) + dx,
            np.array(g["thread_endpoint_shifts_mm"]).ravel(),
            "o-",
            color=color,
        )
    axes[0].set(
        ylabel="Reference gap [mm]",
        xticks=np.arange(3),
        xticklabels=["Mirror–D1", "D1–D2", "D2–D3"],
        title="Geometry selected by each objective",
    )
    axes[0].legend()
    axes[1].set(
        ylabel="Disk slope [mrad]",
        xticks=np.arange(6),
        xticklabels=[f"D{d} {v}" for d in (1, 2, 3) for v in ("x", "y")],
    )
    axes[2].set(
        ylabel="Endpoint z shift [mm]",
        xticks=np.arange(8),
        xticklabels=[f"T{t} {v}" for t in range(4) for v in ("A", "B")],
    )
    for ax in axes[1:]:
        ax.axhline(0, color="#777777", lw=0.7)
    fig.tight_layout()
    entries.append(
        entry(
            fig,
            "geometry_comparison",
            "Geometry comparison",
            "Both fits start from the same nominal geometry and use identical bounds and continuous bead-clearance constraints.",
        )
    )
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex="col")
    a = cases["after_geometry"]["result"]
    k = int(np.flatnonzero(abs(a["frequency_hz"] - frequency_GHz * 1e9) < 1)[0])
    for t in range(4):
        take = a["thread_index"] == t
        s = a["signed_line_m"][take] * 1000
        data = a["observed_S22"][k, take] - a["fitted_background"][k, take]
        for row, component in enumerate((np.real, np.imag)):
            ax = axes[row, t]
            ax.plot(s, component(data), ".", color="#222222", ms=3, label="Measured ΔΓ")
            for stage, (label, color) in STYLES.items():
                b = cases[stage]["result"]
                pred = b["predicted_S22"][k, take] - b["fitted_background"][k, take]
                ax.plot(s, component(pred), color=color, label=label, lw=1.3)
            if row == 0:
                ax.set_title(f"T{t}")
            if row == 1:
                ax.set_xlabel(r"$s\,[\mathrm{mm}]$")
            if t == 0:
                ax.set_ylabel(("Re" if row == 0 else "Im") + " ΔΓ")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(f"Post-scale complex bead response | {frequency_GHz:.3f} GHz", y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    entries.append(
        entry(
            fig,
            "reflection_comparison",
            "Complex bead-response comparison",
            "Measured data minus the same endpoint-only background, compared with both final post-scale predictions at the same frequency.",
        )
    )
    return entries


def fixed_geometry_figure(historical, current):
    """Compare the whole resonance curve without changing geometry."""
    np.testing.assert_array_equal(historical["frequency_hz"], current["frequency_hz"])
    np.testing.assert_array_equal(historical["parameters"], current["parameters"])
    f = current["frequency_hz"] / 1e9
    old, new = historical["beta2_conditional"], current["beta2_conditional"]
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 6.3), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    axes[0].plot(
        f,
        new,
        color="#009E73",
        lw=2,
        label="Historical geometry, all current physics and inputs",
    )
    axes[0].plot(
        f, old, color="#333333", ls="--", lw=1.3, label="Historical saved pipeline"
    )
    axes[0].set(
        ylabel=r"Scaled boost factor $\beta^2$",
        title="Fixed-geometry test: the resonance boost is preserved",
        ylim=(0, None),
    )
    axes[0].legend(fontsize=9)
    use = old > 5
    difference = np.full(len(old), np.nan)
    difference[use] = 100 * (new[use] / old[use] - 1)
    axes[1].plot(f, difference, color="#009E73")
    axes[1].axhline(0, color="#777777", lw=0.7)
    axes[1].set(xlabel="Frequency [GHz]", ylabel="Difference [%]", xlim=(20.65, 21.10))
    visible = use & (f >= 20.65) & (f <= 21.1)
    if np.any(visible):
        limit = max(0.1, 1.1 * float(np.max(abs(difference[visible]))))
        axes[1].set_ylim(-limit, limit)
    fig.tight_layout()
    return entry(
        fig,
        "fixed_geometry_boost",
        "Fixed-geometry forward-calculation comparison",
        "The geometry is identical. The current evaluation uses the raw single-plane beam fit, native Julia propagation, direct full-grid bead fields and all 330 samples. Both determine the final common scale at that fixed geometry. The lower panel shows the relative difference where the historical boost exceeds 5, to avoid division by small off-resonance values.",
    )
