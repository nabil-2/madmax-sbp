"""Read saved 3D reports, with explicit scale, gate and quality choices.

Opening a report never selects the active global result, fits a beam/geometry,
or replaces numerical exports. Historical arrays keep their original physics.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

from .analysis_3d_plots import load
from .time_gating import preprocessing_metadata
from .analysis_3d import validate_thread_positions, NOM_Z_MM


def variant_input_directory(time_gate=False, quality_threshold=0.30):
    """Each gate/quality combination has its own inputs and paired results."""
    if not isinstance(time_gate, (bool, np.bool_)):
        raise ValueError("time_gate must be True or False")
    if quality_threshold not in (0.20, 0.30, 0.40):
        raise ValueError("quality_threshold must be 0.20, 0.30 or 0.40")
    # The completed ungated q<0.20 analysis predates the variant subfolders.
    if not time_gate and quality_threshold == 0.20:
        return Path("data/3d")
    parent = Path("data/3d/time_gated" if time_gate else "data/3d")
    return parent / f"quality_q0p{round(100 * quality_threshold):02d}"


def comparison_directory(time_gate=False, quality_threshold=0.30, thread_positions="variable"):
    """Keep fixed-thread results separate from the existing variable-thread data."""
    mode = validate_thread_positions(thread_positions)
    folder = variant_input_directory(time_gate, quality_threshold) / "scale_comparison"
    return folder / "tFix" if mode == "fixed" else folder


@dataclass
class AnalysisReport:
    case: str
    label: str
    folder: Path
    metadata: dict
    result: dict
    bands: dict
    maps: dict
    geometry: dict
    profiles: dict
    beam: dict
    incident_profile: dict
    sections: dict
    nominal_maps: dict
    nominal_result: dict
    nominal_geometry: dict

    def summary(self):
        a = self.result
        preprocessing = (
            f"Time gate: {float(a['time_gate_start_ns']):g}–"
            f"{float(a['time_gate_stop_ns']):g} ns, "
            f"{float(a['time_gate_taper_ns']):g} ns cosine edges; first-return de-embedding. "
            if bool(a.get("time_gate_enabled", False)) else "Time gating: off. "
        )
        y = a["observed_S22"] - a["fitted_background"]
        unscaled = np.linalg.norm(y - a["template_S22"], axis=1) / np.linalg.norm(y, axis=1)
        use = a["eligible"]
        peak = int(np.argmax(a["beta2_conditional"]))
        return (
            f"**Dataset: {self.label}.** {preprocessing}"
            f"{len(a['trace_index'])} fitted samples; {use.sum()} selected frequencies; "
            f"{len(a['frequency_hz'])} evaluated frequencies. "
            f"Unscaled RMS: {100*np.sqrt(np.mean(unscaled[use]**2)):.2f}%; "
            f"post-scale RMS: {100*np.sqrt(np.mean(a['relative_residual'][use]**2)):.2f}%. "
            f"Peak boost: {a['beta2_conditional'][peak]:.2f} at "
            f"{a['frequency_hz'][peak]/1e9:.3f} GHz.\n\n"
            f"{self.metadata['description']}\n\n"
            f"Saved data: `{self.folder}`. Plots use this dataset's own fit, "
            "beam, frequency selection, nominal comparison and field exports."
        )


def load_report(case, root=".", *, time_gate=None, quality_threshold=None, thread_positions="variable"):
    root = Path(root)
    catalog = json.loads((root / "config/analysis_3d_notebooks.json").read_text())
    if case not in catalog["cases"]:
        raise ValueError(f"Unknown 3D analysis report: {case}")
    meta = dict(catalog["cases"][case])
    thread_positions = validate_thread_positions(thread_positions)
    if thread_positions == "fixed" and time_gate is None and quality_threshold is None:
        time_gate, quality_threshold = False, 0.30
    explicit = time_gate is not None or quality_threshold is not None
    if explicit:
        if case == "historical" or time_gate is None or quality_threshold is None:
            raise ValueError("Select a current scale policy, time_gate and quality_threshold together")
        inputs = comparison_directory(time_gate, quality_threshold, thread_positions)
        meta["data_directory"] = str(inputs / meta["scale_fit_stage"])
        gate_label = "time gate on" if time_gate else "time gate off"
        meta["label"] += f" | {gate_label} | q < {quality_threshold:.2f}"
        meta["description"] = (
            "All four threads enter the full-tilt geometry fit. Frequencies must pass "
            f"the Gaussian quality checks on T1–T3 with q < {quality_threshold:.2f}. "
            + ("The common complex scale is fitted at each trial geometry."
               if case == "scale_during" else
               "Geometry is fitted with cν=1; the common complex scale is fitted afterwards.")
        )
        meta["profile_quality_threshold"] = quality_threshold
        # These catalog hashes describe the default case, not another variant.
        meta.pop("source_sha256", None)
        meta.pop("previous_result_directory", None)
        for entry in catalog.get("configurations", []):
            if (entry["scale_mode"] == case.removeprefix("scale_")
                    and entry["time_gate"] == time_gate
                    and entry["quality_threshold"] == quality_threshold
                    and entry.get("thread_positions", "variable") == thread_positions):
                meta["notebook"] = entry["notebook"]
                break
    tag = "tFix" if thread_positions == "fixed" else "tVar"
    meta["label"] += " | " + tag
    meta["thread_positions"] = thread_positions
    if thread_positions == "fixed":
        meta["description"] += " Disk positions and tilts are fitted; every thread endpoint is held at its nominal position."
    folder = root / meta["data_directory"]
    if explicit and not (folder / "run_manifest.json").is_file():
        raise FileNotFoundError(
            f"This analysis combination is not finished yet: {folder}. "
            "No other dataset will be substituted. "
            + ("See outputs/threads_fixed/jobs.json." if thread_positions == "fixed"
               else "See outputs/3d_variants/jobs.json.")
        )
    a = load(folder / "disk_tilts_threads.npz")
    if str(a.get("thread_positions", "variable")) != thread_positions:
        raise ValueError("Report dataset has the wrong thread-position mode")
    if thread_positions == "fixed":
        np.testing.assert_array_equal(a["parameters"][9:], np.zeros(8))
        np.testing.assert_array_equal(a["thread_endpoint_z_mm"], np.repeat(NOM_Z_MM[:, None], 2, axis=1))
    profiles = load(folder / "measurement_inputs.npz")
    if preprocessing_metadata(a) != preprocessing_metadata(profiles):
        raise ValueError("Report result and measurement inputs use different time gating")
    if explicit:
        if preprocessing_metadata(a)["time_gate_enabled"] != time_gate:
            raise ValueError("Report dataset has the wrong time-gate setting")
        for values in (a, profiles):
            if float(values.get("profile_quality_threshold", 0.20)) != quality_threshold:
                raise ValueError("Report dataset has the wrong profile-quality threshold")
    frequencies = np.searchsorted(profiles["frequency_hz"], a["frequency_hz"])
    rows = np.searchsorted(profiles["trace_index"], a["trace_index"])
    np.testing.assert_array_equal(profiles["frequency_hz"][frequencies], a["frequency_hz"])
    np.testing.assert_array_equal(profiles["trace_index"][rows], a["trace_index"])
    np.testing.assert_array_equal(profiles["observed_S22"][rows][:, frequencies].T, a["observed_S22"])
    np.testing.assert_array_equal(profiles["shared_fit_mask"][frequencies], a["eligible"])
    np.testing.assert_allclose(profiles["fixed_background_S22"][rows][:, frequencies].T,
                               a["fitted_background"], rtol=0, atol=1e-15)
    if case != "historical" and str(a["scale_fit_stage"]) != meta["scale_fit_stage"]:
        raise ValueError("Report dataset has the wrong scale-fit policy")
    nominal = folder / "nominal_geometry"
    incident = load(folder / "incident_beam_profile.npz")
    incident["description"] = meta["beam_description"]
    return AnalysisReport(
        case, meta["label"], folder, meta, a,
        load(folder / "conditional_bands.npz"), load(folder / "field_maps.npz"),
        json.loads((folder / "disk_tilts_threads.json").read_text()), profiles,
        load(folder / "beam_prior.npz"), incident,
        load(folder / "longitudinal_field_integrals.npz"),
        load(nominal / "field_maps.npz"), load(nominal / "disk_tilts_threads.npz"),
        json.loads((nominal / "disk_tilts_threads.json").read_text()),
    )
