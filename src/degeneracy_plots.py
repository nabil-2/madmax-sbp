"""Read the saved, independently replayed geometry diagnostics for the notebooks."""
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np

from .analysis_3d_plots import entry
from .degeneracy_results import load_result

UNIT, FREE, OTHER, INK = "#0072B2", "#CC5500", "#009E73", "#222831"


def sensitivity_figure(record):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True, layout="constrained")
    initial_title = "After the thread fit" if record.get("alternate_start") == "dFix" else "Nominal geometry"
    for ax, ref, title in zip(axes, ("nominal", "fit"), (initial_title, "Fitted geometry")):
        data = record["local"][ref]
        rank = np.arange(len(data["unit_s"]))+1
        ax.semilogy(rank, 100*np.array(data["unit_s"]), "o-", color=UNIT, ms=3.8, label=r"Fixed $c_\nu=1$")
        ax.semilogy(rank, 100*np.array(data["free_s"]), "s-", color=FREE, ms=3.4, label=r"Free complex $c_\nu$")
        ax.set(xlabel="Parameter combination rank", title=title)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Relative trace change [% RMS per mm]")
    axes[0].legend(frameon=False)
    return entry(fig, "degeneracy_sensitivity", "Local sensitivity of complex bead traces",
                 "Each point is a singular value. The two sets of combinations are ranked independently. "
                 "The right end shows which local changes are hardest to see. One millimetre means a unit "
                 "length in the combined coordinates, with each tilt expressed as displacement at the disk rim.")


def direction_figure(record):
    ref = record["local"]["fit"]
    free = record["case"].endswith("_during")
    spectrum = np.asarray(ref["free_s" if free else "unit_s"])
    vectors = np.asarray(ref["free_v" if free else "unit_v"])[-3:][::-1]
    labels = [n.replace("_slope_", " tilt ").replace("_dz_mm", " z").replace("_mrad", "").replace("_", " ")
              for n in record["parameter_names"]]
    fig, ax = plt.subplots(figsize=(max(6, .46*len(labels)+2.2), 3.05), layout="constrained")
    image = ax.imshow(vectors, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1))
    ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(3), [f"{name}\n{100*strength:.2g} %/mm" for name, strength in
                             zip(("Weakest", "Second", "Third"), spectrum[-3:][::-1])])
    for j in ((1.5, 3.5, 5.5) if "thread" in record["profiles"] else (2.5, 8.5)):
        if j < len(labels)-1:
            ax.axvline(j, color="0.45", lw=.7)
    fig.colorbar(image, ax=ax, shrink=.86, label="Signed coefficient")
    return entry(fig, "degeneracy_directions", "Which geometry parameters move together",
                 "Each row is a unit displacement combination for this configuration's scale policy at its "
                 "fitted geometry. Red and blue coefficients move in opposite directions. The displacement "
                 "scan below follows the first row while allowing the other combinations to refit.")


def _best(record, kind):
    pts = record["profiles"][kind]["points"]
    return pts, np.array([p["x"] for p in pts]), 100*np.array([p["rms"] for p in pts])


def _starts(ax, points, record, offset=0., transform_x=lambda x: x):
    unfinished = []
    alternate = "Start at dFix geometry" if record.get("alternate_start") == "dFix" else "Start at other scale-policy fit"
    for seed, label, marker, color in (("fit", "Start at this fit", "o", UNIT),
                                       ("peer", alternate, "^", OTHER)):
        xx, yy = [], []
        for point in points:
            for run in point["starts"]:
                if run["start"] == seed and run["feasible"]:
                    x, y = transform_x(point["x"]), 100*run["rms"]-offset
                    if run["converged"]:
                        xx.append(x)
                        yy.append(y)
                    else:
                        unfinished.append((x, y))
        ax.scatter(xx, yy, s=39, marker=marker, facecolor="none", edgecolor=color,
                   linewidths=1.2, label=label, zorder=3)
    if unfinished:
        ax.scatter(*zip(*unfinished), marker="x", color="0.45", s=36,
                   label="Feasible, optimizer stopped early", zorder=3)


def displacement_figure(record, kind):
    if kind == "coordinate":
        kind = "thread" if "thread" in record["profiles"] else "disk"
    if kind not in ("disk", "thread", "weak"):
        raise ValueError("Choose the disk or weakest-combination displacement")
    points, x, y = _best(record, kind)
    if kind == "thread":
        cx, xlabel, title = record["thread2_z_mm"], "T2 midpoint z [mm]", "Thread T2 midpoint profile"
    elif kind == "disk":
        cx, xlabel, title = record["disk2_z_mm"], "Disk 2 reference face z [mm]", "Disk 2 profile"
    else:
        cx, xlabel, title = 0., "Displacement along weakest combination [mm]", "Weakest-direction profile"
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    ax.axhline(5, color="0.55", ls=":", label="5% example tolerance")
    ax.plot(x+cx, y, ".-", lw=1.6, ms=6, color=INK, label="Lowest feasible RMS found")
    _starts(ax, points, record, transform_x=lambda v: v+cx)
    ax.axvline(cx, color="0.5", lw=.8, ls="--")
    lo, hi = record["profiles"][kind]["feasible_limits"]
    margin = .025*max(np.ptp(x), .1)
    for lim in (lo, hi):
        if min(x)-margin <= lim <= max(x)+margin:
            ax.axvline(cx+lim, color=FREE, lw=2., alpha=.65)
    ax.set_yscale("symlog", linthresh=1.)
    top = max(5.1, ax.get_ylim()[1])
    ticks = [v for v in (0, .5, 1, 2, 5, 10, 20, 50, 100, 200) if v < top]
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_ylim(-.04, top)
    ax.set(xlabel=xlabel,
           ylabel="Difference from reference traces [% RMS]")
    ax.grid(alpha=.18)
    ax.legend(frameon=False, fontsize=8, loc="best")
    return entry(fig, "degeneracy_"+kind, title,
                 f"The dashed vertical line marks the fitted reference geometry. At each x value the other "
                 f"coordinates refit the simulated reference traces on T0–T3. The full linear constraints permit "
                 f"x from {cx+lo:.3f} to {cx+hi:.3f} mm. Orange vertical markers denote a sampled physical limit. "
                 "Lines connect sampled targets. The 5% tolerance illustrates the size of a trace difference.")


def boost_figure(record):
    points, x, y = _best(record, "boost")
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(7.1, 6.0), sharex=True,
                                   gridspec_kw={"height_ratios":[1.3, 1]}, layout="constrained")
    best = min(y.min(), 100*record["saved_rms"])
    for panel in (ax, zoom):
        panel.plot(x, y, ".-", lw=1.6, ms=5, color=INK, label="Lowest feasible RMS found")
        _starts(panel, points, record)
        panel.scatter(record["fit_boost"], 100*record["saved_rms"], s=85,
                      marker="*", color=FREE, label="Saved geometry", zorder=4)
        panel.axhline(best+1, color=".48", ls=":", lw=1.2, label="Lowest RMS + 1 percentage point")
        panel.grid(alpha=.17)
        panel.ticklabel_format(style="plain", axis="y", useOffset=False)
    if x.max()/x.min() > 6:
        ax.set_xscale("log")
    ax.set_ylabel("Measured-trace residual [% RMS]")
    zoom.set_ylabel("Detail near lowest RMS [%]")
    detail = np.clip(1.1*np.ptp(y), .008, 2.)
    zoom.set_ylim(best-.08*detail, best+detail)
    zoom.set_xlabel(r"Trial scaled boost $\beta^2$ at 20.825 GHz")
    ax.legend(frameon=False, fontsize=8)
    return entry(fig, "degeneracy_boost", "Fit quality at a specified boost",
                 "Each target fixes the scaled boost at 20.825 GHz. The fit uses measured complex traces at "
                 "all selected frequencies and this notebook's scale policy. Both policies evaluate the reported "
                 "boost with the common scale fitted at the trial geometry. At their own boost values the two "
                 "saved geometries also provide feasible candidates. The lower panel enlarges the region near "
                 "the best residual. Tolerances describe this scan and carry no assigned confidence level.")


def result_text(record):
    ref = record["local"]["fit"]
    policy = "free_s" if record["case"].endswith("_during") else "unit_s"
    replay = record["sensitivity_replay"]["fit"][policy.removesuffix("_s")]
    ratio = 100*ref["free_s"][-1]/ref["free_dirs_at_unit_scale"][-1]
    _, x, y = _best(record, "boost")
    best = min(y.min(), 100*record["saved_rms"])
    starts = [s for profile in record["profiles"].values() for p in profile["points"] for s in p["starts"]]
    converged = sum(s["converged"] and s["feasible"] for s in starts)
    rows = []
    for tol in (.5, 1., 2.):
        take = x[y <= best+tol+1e-7]
        rows.append(f"| {tol:g} | {len(take)} / {len(x)} | "
                    + (f"{take.min():.2f} | {take.max():.2f} |" if len(take) else "— | — |"))
    txt = (f"At the fitted geometry the weakest combination changes the complex traces by "
           f"**{100*ref[policy][-1]:.3g}% RMS per mm** under this scale policy. A direct step of "
           f"{replay['step_mm']:.4f} mm along that direction gives **{100*replay['direct']:.3g}% per mm**. "
           f"Along the free-scale "
           f"weakest direction, refitting the scale retains **{ratio:.1f}%** of the fixed-scale response change.\n\n"
           f"The lowest measured-trace RMS found in the boost scan is **{y.min():.3f}%**. "
           f"The saved geometry gives **{100*record['saved_rms']:.3f}%**. "
           f"**{converged}/{len(starts)}** starting fits converged and met their constraints. "
           "Every plotted minimum was independently evaluated on a fresh GPU worker. The table lists the extremes "
           "among the sampled boosts within each tolerance. Values between those samples require further fits.\n\n"
           "| Allowed RMS increase [percentage points] | Accepted targets | Smallest sampled boost | Largest sampled boost |\n"
           "|---:|---:|---:|---:|\n" + "\n".join(rows))
    coordinate = ("thread", "T2 midpoint z") if "thread" in record["profiles"] else ("disk", "disk 2 z")
    for kind, name in (coordinate, ("weak", "weakest combination")):
        _, x, y = _best(record, kind)
        limits = []
        for tol in (1., 5.):
            good = x[y <= tol+1e-7]
            if len(good):
                limits.append(f"{good.min():+.3f} to {good.max():+.3f} mm at {tol:g}%")
        txt += f"\n\nSampled displacements from the fitted geometry for {name} span " + " and ".join(limits) + "."
    for kind, profile in record["profiles"].items():
        for point in profile["points"]:
            for s in point["starts"]:
                if not (s["converged"] and s["feasible"]):
                    alternate = "dFix geometry" if record.get("alternate_start") == "dFix" else "paired geometry"
                    seed = alternate if s["start"] == "peer" else "saved geometry"
                    txt += (f"\n\nFor the {kind} target {point['x']:.4g}, the start from the {seed} "
                            f"stopped at {s['achieved']:.4g} with {100*s['rms']:.3f}% RMS. "
                            f"The independently verified result for this target gives {100*point['rms']:.3f}% RMS.")
    return txt


def comparison_figure(records):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.75), layout="constrained")
    gate = "Time-gated" if records[0]["case"].startswith("gated_") else "Ungated"
    fig.suptitle(f"{gate} measurements · {len(records[0]['selected_frequencies_GHz'])} selected frequencies")
    for record, color, label in zip(records, (FREE, UNIT), ("Scale during", "Scale after")):
        policy = "free_s" if record["case"].endswith("_during") else "unit_s"
        s = np.asarray(record["local"]["fit"][policy])
        axes[0].semilogy(np.arange(len(s))+1, 100*s, ".-", color=color, label=label)
        thread = "thread" in record["profiles"]
        _, x, y = _best(record, "thread" if thread else "disk")
        axes[1].plot(x+record["thread2_z_mm" if thread else "disk2_z_mm"], y, ".-", color=color)
        _, x, y = _best(record, "boost")
        axes[2].plot(x, y-min(y.min(), 100*record["saved_rms"]), ".-", color=color)
    axes[0].set(xlabel="Combination rank", ylabel="Trace change [%/mm]", title="Local sensitivity")
    axes[0].xaxis.set_major_locator(MaxNLocator(6, integer=True))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(xlabel="T2 midpoint z [mm]" if thread else "Disk 2 z [mm]",
                ylabel="Reference trace difference [%]", title="Finite geometry displacement")
    axes[2].set(xlabel=r"Scaled $\beta^2$ at 20.825 GHz", ylabel="RMS increase [percentage points]", title="Boost profile")
    for ax in axes:
        ax.grid(alpha=.2)
    return entry(fig, "degeneracy_comparison", "Geometry and boost constraints",
                 "Each policy uses its own fitted geometry as the reference for its local and displacement "
                 "tests. The boost panel compares increases above each policy's lowest measured-trace RMS. "
                 "Full per-configuration results include both starting geometries and the weakest-direction scan.")
