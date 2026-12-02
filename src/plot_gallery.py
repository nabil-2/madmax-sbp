"""Build the documentation gallery from saved notebook PNGs; never run a cell.

Only the Python standard library is needed. Identical images are shared across
configurations, while each notebook output keeps its own comparison identity.
"""

from pathlib import Path
import base64
import hashlib
import json
import re

from .geometry_modes import saved_geometry_mode


COLLECTIONS = [
    ("3d", "3D analysis | q < 0.30"),
    ("comparison", "3D | scale-policy comparisons"),
    ("1d", "1D analysis"),
    ("verification", "Verification"),
    ("3d_archive", "Archived 3D | q < 0.20"),
    ("historical", "Original historical 3D"),
]

# Names for cells that display several figures under a single notebook heading.
MULTI_PLOT_LABELS = {
    "boost_figures": ["Full frequency range", "Resonance band"],
    "incident_beam_figures": ["Transverse profile", "Profile cuts"],
    "geometry_figures": ["Endpoint heights", "Disk surfaces and paths",
                         "Shifts and search ranges", "3D view"],
    "scale_effect_figures": ["Before scaling", "After scaling"],
    "residual_figures": ["Combined residual", "Individual threads"],
}


def _text(value):
    return "".join(value) if isinstance(value, list) else value


def notebook_sources(root):
    """List current configurations first, followed by other saved notebooks."""
    catalog = json.loads((root / "config/analysis_3d_notebooks.json").read_text())
    sources = []
    for entry in sorted(catalog["configurations"], key=lambda c: -c["quality_threshold"]):
        tag = saved_geometry_mode(entry)
        gate = "on" if entry["time_gate"] else "off"
        q = entry["quality_threshold"]
        sources.append(dict(
            notebook=entry["notebook"],
            collection="3d" if q == .30 else "3d_archive",
            scale=entry["scale_mode"], gate=entry["time_gate"], geometry=tag, q=q,
            label=f"3D | scale {entry['scale_mode']} | gate {gate} | {tag} | q < {q:.2f}",
        ))
    for tag in dict.fromkeys(source["geometry"] for source in sources):
        sources.append(dict(
            notebook=f"notebooks/3d_analysis/sbp_3d_scale_comparison_{tag}.ipynb",
            collection="comparison", scale="both", gate=False, geometry=tag, q=.30,
            label=f"Scale during versus after | gate off | {tag} | q < 0.30",
        ))
    for collection, notebook, label in (
        ("1d", "sbp_1d_analysis.ipynb", "1D analysis | saved notebook"),
        ("verification", "sbp_verification.ipynb", "Verification | saved notebook"),
        ("historical", catalog["cases"]["historical"]["notebook"], "Original historical 3D | var"),
    ):
        sources.append(dict(notebook=notebook, collection=collection, label=label,
                            scale=None, gate=None, geometry=None, q=None))
    return sources


def _notebook_plots(notebook, source_id, images):
    section, heading = "Plots", "Plot"
    plots = []
    for index, cell in enumerate(notebook["cells"]):
        source = _text(cell.get("source", ""))
        if cell["cell_type"] == "markdown":
            for line in source.splitlines():
                if line.startswith("## "):
                    section = heading = line[3:].strip()
                elif line.startswith("### "):
                    heading = line[4:].strip()
            continue
        pngs = [o for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]
        if not pngs:
            continue
        # Some plotting functions are imported directly, others through a module.
        functions = " ".join(dict.fromkeys(re.findall(
            r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(", source
        )))
        labels = next((labels for name, labels in MULTI_PLOT_LABELS.items()
                       if name + "(" in source and len(labels) == len(pngs)), [])
        if "curve_figure.savefig" in source and len(pngs) == 4:
            labels = ["T0", "T1", "T2", "T3"]
        image_index, previous = 0, None
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                raw = base64.b64decode(_text(data["image/png"]))
                if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError(f"Invalid PNG in {source_id}, cell {index}")
                digest = hashlib.sha256(raw).hexdigest()
                images.setdefault(digest, raw)
                suffix = (labels[image_index] if labels else
                          f"Plot {image_index + 1} of {len(pngs)}")
                title = heading + (" | " + suffix if len(pngs) > 1 else "")
                if "nominal_maps" in source and "nominal" not in title.lower():
                    title += " | Nominal geometry"
                if re.search(r"show_threads\s*=\s*False", source):
                    title += " | Without thread paths"
                previous = dict(
                    id=f"{source_id}:{cell.get('id', str(index))}:{image_index}",
                    title=title, section=section, caption="",
                    image=f"images/{digest}.png",
                    functions=functions,
                )
                plots.append(previous)
                image_index += 1
            elif previous is not None and "text/markdown" in data:
                previous["caption"] = _text(data["text/markdown"]).strip()
    return plots


def build_gallery(root, output):
    """Extract all existing figures, failing if a notebook is not rendered."""
    root, output = Path(root), Path(output)
    images, configurations = {}, []
    for source in notebook_sources(root):
        path = root / source["notebook"]
        notebook = json.loads(path.read_text())
        source_id = path.stem
        plots = _notebook_plots(notebook, source_id, images)
        if not plots:
            raise ValueError(f"Render this notebook before building the gallery: {path}")
        configurations.append(dict(source, id=source_id, plots=plots))
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for digest, raw in images.items():
        path = image_dir / (digest + ".png")
        if not path.exists():
            path.write_bytes(raw)
    manifest = dict(version=1,
                    collections=[dict(id=k, label=v) for k, v in COLLECTIONS],
                    configurations=configurations)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    # Remove obsolete generated images after a notebook has been rerendered.
    for path in image_dir.glob("*.png"):
        if path.stem not in images:
            path.unlink()
    return manifest


def _build_finished(app, exception):
    if exception is None and app.builder.format == "html":
        from sphinx.util import logging
        manifest = build_gallery(Path(app.srcdir).parent,
                                 Path(app.outdir) / "_static/plot_gallery")
        count = sum(len(c["plots"]) for c in manifest["configurations"])
        logging.getLogger(__name__).info("Plot gallery: %s saved plots from %s notebooks",
                                        count, len(manifest["configurations"]))


def setup(app):
    app.connect("build-finished", _build_finished)
    return dict(version="1", parallel_read_safe=True, parallel_write_safe=True)
