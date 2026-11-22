"""Render current 3D notebooks, optionally including archived q<0.20 cases."""

from pathlib import Path
import argparse
import copy
import json

import nbformat
from nbclient import NotebookClient

from .analysis_3d_reports import load_report, comparison_directory
from .geometry_modes import GEOMETRY_MODES, geometry_mode as resolve_geometry_mode, saved_geometry_mode
from .analysis_3d_comparison import load_comparison


def configuration_filename(scale_mode, time_gate, quality_threshold=0.30, geometry_mode=None, *, thread_positions=None):
    if scale_mode not in ("during", "after") or quality_threshold not in (0.20, 0.30):
        raise ValueError("Choose scale during/after and q < 0.20/0.30")
    gate = "gated" if time_gate else "ungated"
    suffix = "_q020" if quality_threshold == 0.20 else ""
    tag = resolve_geometry_mode(geometry_mode, thread_positions)
    return f"sbp_3d_scale_{scale_mode}_{gate}_{tag}{suffix}.ipynb"


def configurations(root=".", *, include_historical=False, geometry_mode=None, thread_positions=None):
    catalog = json.loads((Path(root) / "config/analysis_3d_notebooks.json").read_text())
    entries = catalog["configurations"]
    entries = entries if include_historical else [c for c in entries if c["quality_threshold"] == 0.30]
    if geometry_mode is None and thread_positions is None:
        return entries
    mode = resolve_geometry_mode(geometry_mode, thread_positions)
    return [c for c in entries if saved_geometry_mode(c) == mode]


def validate_configurations(root=".", *, include_historical=False, geometry_mode=None, thread_positions=None):
    """Require the complete requested matrix and correctly matched saved inputs."""
    root = Path(root)
    entries = configurations(root, include_historical=include_historical, geometry_mode=geometry_mode, thread_positions=thread_positions)
    choices = [(0.30, mode) for mode in GEOMETRY_MODES]
    if include_historical:
        choices.append((0.20, "var"))
    if geometry_mode is not None or thread_positions is not None:
        selected = resolve_geometry_mode(geometry_mode, thread_positions)
        choices = [(q, mode) for q, mode in choices if mode == selected]
    expected = {(scale, gate, q, mode) for scale in ("during", "after")
                for gate in (False, True) for q, mode in choices}
    actual = {(c["scale_mode"], c["time_gate"], c["quality_threshold"], saved_geometry_mode(c)) for c in entries}
    if len(entries) != len(expected) or actual != expected:
        raise ValueError(f"The notebook catalog must contain {len(expected)} distinct configurations")
    reports = []
    for gate in (False, True):
        for q, mode in choices:
            load_comparison(root / comparison_directory(gate, q, mode))
    for entry in entries:
        if not (root / entry["notebook"]).is_file():
            raise FileNotFoundError(entry["notebook"])
        report = load_report("scale_" + entry["scale_mode"], root,
                             time_gate=entry["time_gate"], quality_threshold=entry["quality_threshold"],
                             geometry_mode=saved_geometry_mode(entry))
        reports.append(report)
    return reports


def render_notebook(path, root="."):
    """Execute the saved plot cells and preserve edits made while rendering."""
    root = Path(root).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    for _ in range(3):
        original = nbformat.read(path, as_version=4)
        executed = copy.deepcopy(original)
        NotebookClient(executed, timeout=1200, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        latest = nbformat.read(path, as_version=4)
        if [(c.id, c.source) for c in latest.cells] != [(c.id, c.source) for c in original.cells]:
            continue
        outputs = {c.id: c for c in executed.cells}
        for cell in latest.cells:
            if cell.cell_type == "code":
                cell.outputs = outputs[cell.id].outputs
                cell.execution_count = outputs[cell.id].execution_count
        nbformat.validate(latest)
        temporary = path.with_suffix(".ipynb.tmp")
        nbformat.write(latest, temporary)
        temporary.replace(path)
        return
    raise RuntimeError(f"Notebook repeatedly edited while rendering: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="Paths to render; default: the current configuration notebooks")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--geometry-mode", choices=GEOMETRY_MODES)
    group.add_argument("--thread-positions", choices=("variable", "fixed"))
    parser.add_argument("--include-historical", action="store_true",
                        help="Also render the four archived q<0.20 configuration notebooks")
    args = parser.parse_args()
    paths = args.notebooks
    if not paths:
        validate_configurations(include_historical=args.include_historical, geometry_mode=args.geometry_mode, thread_positions=args.thread_positions)
        paths = [c["notebook"] for c in configurations(include_historical=args.include_historical, geometry_mode=args.geometry_mode, thread_positions=args.thread_positions)]
    for path in paths:
        render_notebook(path)
        print(f"Rendered {path}", flush=True)


if __name__ == "__main__":
    main()
