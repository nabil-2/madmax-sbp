"""Read the separate, saved datasets for the three full 3D reports.

Opening a report never selects the active global result, fits a beam/geometry,
or replaces numerical exports. Historical arrays keep their original physics.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

from .analysis_3d_plots import load
from .time_gating import preprocessing_metadata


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


def load_report(case, root="."):
    root = Path(root)
    catalog = json.loads((root / "config/analysis_3d_notebooks.json").read_text())
    if case not in catalog["cases"]:
        raise ValueError(f"Unknown 3D analysis report: {case}")
    meta = catalog["cases"][case]
    folder = root / meta["data_directory"]
    a = load(folder / "disk_tilts_threads.npz")
    profiles = load(folder / "measurement_inputs.npz")
    if preprocessing_metadata(a) != preprocessing_metadata(profiles):
        raise ValueError("Report result and measurement inputs use different time gating")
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
