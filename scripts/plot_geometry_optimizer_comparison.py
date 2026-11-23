"""Draw the optimizer comparison from its bundled numerical data."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "notes/geometry_optimizer"
MODES = ("var", "tFix", "dFix")
COLORS = {"previous": "#676e75", "new": "#0072b2"}


def read_spectra(path):
    groups = {}
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(row["case"], []).append(row)
    return {
        case: {k: np.asarray([float(r[k]) for r in rows]) for k in rows[0] if k != "case"}
        for case, rows in groups.items()
    }


def plot(directory):
    with (directory / "comparison.csv").open() as stream:
        rows = {r["case"]: r for r in csv.DictReader(stream)}
    spectra = read_spectra(directory / "spectra.csv.gz")
    with PdfPages(directory / "geometry_residuals.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.2), layout="constrained")
        fig.suptitle("Geometry-fit RMS across the twelve configurations")
        for ax, policy, title in zip(
            axes, ("after", "during"), ("Scale after · before scaling", "Scale during · after scaling")
        ):
            points = np.arange(6)
            for j, (g, m) in enumerate((g, m) for g in ("ungated", "gated") for m in MODES):
                r = rows[f"{g}_{m}_{policy}"]
                a, b = [float(r[k]) for k in ("previous_objective_pct", "new_objective_pct")]
                ax.plot([a, b], [j, j], color="#a1a8ae", lw=2.5)
                ax.scatter(
                    a,
                    j,
                    facecolor="white",
                    edgecolor=COLORS["previous"],
                    zorder=3,
                    s=42,
                    label="Previous search" if j == 0 else None,
                )
                ax.scatter(
                    b,
                    j,
                    color=COLORS["new"],
                    marker="|",
                    linewidth=2.7,
                    zorder=4,
                    s=105,
                    label="Wider search" if j == 0 else None,
                )
                if r.get("best_boost_profile_rms_pct"):
                    ax.scatter(
                        float(r["best_boost_profile_rms_pct"]),
                        j + 0.17,
                        color="#a34813",
                        marker="^",
                        s=26,
                        zorder=4,
                        label="Best boost-profile check" if j == 0 else None,
                    )
            ax.set(
                yticks=points,
                yticklabels=[f"Gate {g} · {m}" for g in ("off", "on") for m in MODES],
                xlabel="Relative RMS [%]",
                title=title,
                ylim=(5.6, -0.6),
            )
            ax.grid(axis="x", alpha=0.23)
            if policy == "after":
                ax.axvline(100, ls=":", lw=1.2, color="#3f4447", label="Zero predicted response")
            ax.legend(loc="best", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(3, 2, sharex=True, figsize=(9.2, 8), layout="constrained")
        fig.suptitle("Unscaled complex residual at each selected frequency · scale after")
        for i, mode in enumerate(MODES):
            for j, gate in enumerate(("ungated", "gated")):
                ax = axes[i, j]
                s = spectra[f"{gate}_{mode}_after"]
                use = s["selected"].astype(bool)
                for key, marker in (("previous", "o"), ("new", "+")):
                    ax.scatter(
                        s["frequency_GHz"][use],
                        100 * s[key + "_unscaled_residual"][use],
                        s=15,
                        marker=marker,
                        color=COLORS[key],
                        alpha=0.9,
                        label=key.capitalize() + " search",
                    )
                ax.axhline(100, color=".4", ls=":", lw=1)
                ax.set_title(f"Gate {'on' if gate=='gated' else 'off'} · {mode}")
                if j == 0:
                    ax.set_ylabel("Relative residual [%]")
                if i == 2:
                    ax.set_xlabel("Frequency [GHz]")
                if i == 0 and j == 0:
                    ax.legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        trial_file = directory / "optimizer_trials.json"
        if trial_file.is_file():
            scans = json.loads(trial_file.read_text())["gap_slices"]
            fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
            fig.suptitle("Unscaled residual near two feasible geometries")
            for ax, gate in zip(axes, ("ungated", "gated")):
                values = np.unique(np.asarray(scans[gate]["values"]), axis=0)
                shift, rms = values.T
                use = abs(shift) <= 0.06001
                ax.plot(1000 * shift[use], 100 * rms[use], ".-", lw=1.4, ms=3.5, color=COLORS["new"])
                center = np.isclose(shift, 0)
                ax.scatter(
                    1000 * shift[center],
                    100 * rms[center],
                    s=44,
                    color="#ad4214",
                    zorder=3,
                    label="Reference geometry",
                )
                ax.axhline(100, color=".45", ls=":", lw=1, label="Zero predicted response")
                ax.set(
                    xlabel="Change in mirror-to-first-disk gap [µm]",
                    title="Gate " + ("on" if gate == "gated" else "off"),
                )
                ax.grid(alpha=0.16)
            axes[0].set_ylabel("Unscaled relative RMS [%]")
            axes[1].legend(fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
    with PdfPages(directory / "boost_comparison.pdf") as pdf:
        for policy in ("after", "during"):
            fig, axes = plt.subplots(3, 2, sharex=True, figsize=(9.2, 8), layout="constrained")
            fig.suptitle(f"Scaled boost · scale {policy} geometry optimization")
            for i, mode in enumerate(MODES):
                for j, gate in enumerate(("ungated", "gated")):
                    s = spectra[f"{gate}_{mode}_{policy}"]
                    ax = axes[i, j]
                    for key, style in (("previous", "--"), ("new", "-")):
                        ax.plot(
                            s["frequency_GHz"],
                            s[key + "_scaled_boost"],
                            lw=1.4,
                            ls=style,
                            color=COLORS[key],
                            label=key.capitalize() + " search",
                        )
                    ax.set_title(f"Gate {'on' if gate=='gated' else 'off'} · {mode}")
                    ax.set_ylim(bottom=0)
                    if j == 0:
                        ax.set_ylabel(r"Scaled boost $\beta^2$")
                    if i == 2:
                        ax.set_xlabel("Frequency [GHz]")
                    if i == 0 and j == 0:
                        ax.legend(fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    plot(parser.parse_args().directory)
