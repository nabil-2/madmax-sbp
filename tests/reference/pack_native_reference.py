"""Pack native Julia binary outputs into the small, portable regression fixture."""

from pathlib import Path
import sys
import tomllib
import numpy as np

root = Path(sys.argv[1])
meta = tomllib.loads((root / "manifest.toml").read_text())
arrays = {
    name: np.fromfile(
        root / s["file"], dtype=np.dtype(s["dtype"]).newbyteorder("<")
    ).reshape(s["shape"], order="F")
    for name, s in meta["arrays"].items()
}
output = Path(__file__).resolve().parents[1] / "fixtures/native_boostfractor.npz"
np.savez_compressed(output, **arrays, boostfractor_commit=meta["commit"])
print(output, output.stat().st_size)
