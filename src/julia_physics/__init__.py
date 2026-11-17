"""Array transport to the attributed Julia physics sources in julia_physics/.

One Julia process is kept alive per Python process to avoid repeated startup.
Only immutable basis/grid contexts are retained; no geometry solutions or bead
fields are reused between evaluations. There is no Python physics fallback.
"""

import atexit
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def julia_environment():
    env = os.environ.copy()
    env.setdefault(
        "JULIA_DEPOT_PATH",
        str(ROOT / "outputs/native_julia/depot")
        + os.pathsep
        + str(Path.home() / ".julia"),
    )
    env["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
    env["JULIA_NUM_THREADS"] = env.get(
        "MADMAX_SBP_JULIA_THREADS",
        env.get("JULIA_NUM_THREADS", env.get("SLURM_CPUS_PER_TASK", "1")),
    )
    env["OPENBLAS_NUM_THREADS"] = env.get("MADMAX_SBP_BLAS_THREADS", "1")
    return env


def julia_executable():
    requested = os.environ.get("MADMAX_SBP_JULIA")
    if requested:
        return requested
    cluster = Path("/software/julia/julia-1.10.13/bin/julia")
    found = str(cluster) if cluster.is_file() else shutil.which("julia")
    if found is None:
        raise RuntimeError(
            "Julia is required for the native physics backend; set MADMAX_SBP_JULIA and instantiate julia/physics."
        )
    return found


def _read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        part = stream.read(count - len(chunks))
        if not part:
            raise EOFError("Julia physics worker closed its output")
        chunks.extend(part)
    return bytes(chunks)


def _write_string(stream, value):
    data = value.encode("utf-8")
    stream.write(struct.pack("<I", len(data)))
    stream.write(data)


def _read_string(stream):
    count = struct.unpack("<I", _read_exact(stream, 4))[0]
    return _read_exact(stream, count).decode("utf-8")


class _Worker:
    def __init__(self):
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.errors = tempfile.TemporaryFile(mode="w+b")
        self.process = subprocess.Popen(
            [
                julia_executable(),
                "--startup-file=no",
                "--project=" + str(ROOT / "julia/physics"),
                str(ROOT / "src/julia_physics/worker.jl"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            env=julia_environment(),
        )
        if self.process.stdout.readline() != b"READY\n":
            self.errors.seek(0)
            message = self.errors.read().decode("utf-8", errors="replace")
            self.close()
            raise RuntimeError(
                "Cannot start Julia physics backend. Instantiate julia/physics.\n"
                + message
            )

    def request(self, command, arrays):
        with self.lock:
            source, destination = self.process.stdin, self.process.stdout
            source.write(command.encode("ascii") + b"\n")
            source.write(struct.pack("<I", len(arrays)))
            for key, value in arrays.items():
                array = np.atleast_1d(value)
                kind = (
                    2
                    if np.iscomplexobj(array)
                    else 3 if array.dtype.kind in "biu" else 1
                )
                dtype = {1: "<f8", 2: "<c16", 3: "<i8"}[kind]
                array = np.asarray(array, dtype=dtype, order="F")
                _write_string(source, key)
                source.write(struct.pack("BB", kind, array.ndim))
                source.write(struct.pack("<" + "Q" * array.ndim, *array.shape))
                source.write(array.tobytes(order="F"))
            source.flush()
            status = destination.readline()
            if status == b"ERR\n":
                kind, message = _read_string(destination), _read_string(destination)
                if kind in {"SingularException", "PosDefException", "LAPACKException"}:
                    raise np.linalg.LinAlgError(message)
                if kind in {"ArgumentError", "DomainError", "DimensionMismatch"}:
                    raise ValueError(message)
                raise RuntimeError(message)
            if status != b"OK\n":
                self.errors.seek(0, os.SEEK_END)
                end = self.errors.tell()
                self.errors.seek(max(0, end - 16000))
                diagnostics = self.errors.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    "Julia physics worker failed: " + repr(status)
                    + f"; exit code {self.process.poll()}\n" + diagnostics
                )
            result = {}
            count = struct.unpack("<I", _read_exact(destination, 4))[0]
            for _ in range(count):
                key = _read_string(destination)
                kind, ndim = struct.unpack("BB", _read_exact(destination, 2))
                shape = struct.unpack(
                    "<" + "Q" * ndim, _read_exact(destination, 8 * ndim)
                )
                dtype = np.dtype({1: "<f8", 2: "<c16", 3: "<i8"}[kind])
                data = _read_exact(destination, int(np.prod(shape)) * dtype.itemsize)
                result[key] = (
                    np.frombuffer(data, dtype=dtype).reshape(shape, order="F").copy()
                )
            return result

    def close(self):
        if getattr(self, "process", None) is None or self.pid != os.getpid():
            return
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.errors.close()


_worker = None
_start_lock = threading.Lock()


def request(command, **arrays):
    global _worker
    with _start_lock:
        if _worker is None or _worker.pid != os.getpid():
            _worker = _Worker()
            atexit.register(_worker.close)
    return _worker.request(command, arrays)


def context_for(model):
    if (
        not hasattr(model, "_native_context")
        or getattr(model, "_native_pid", None) != os.getpid()
    ):
        result = request(
            "context",
            x=model.x,
            y=model.y,
            frequency=model.f,
            basis=model.B,
            kt=model.arr.get("kt_per_m", np.zeros(model.B.shape[1])),
            radius=getattr(model, "radius", np.inf),
        )
        model._native_context = result["context"]
        model._native_pid = os.getpid()
        model.axion_initial = result["initial"]
        model.compute_backend = "cuda" if result["cuda"].item() else "cpu"
        model.compute_threads = int(result["threads"].item())
    return model._native_context


def sample_arguments(sample):
    return dict(ix=sample.i, iy=sample.j, weights=sample.weights)


def backend_info():
    """Report actual execution backend, device and CPU frequency parallelism."""
    info = request("backend")
    return dict(
        backend="cuda" if info["cuda"].item() else "cpu",
        device=bytes(info["device_utf8"].tolist()).decode("utf-8"),
        threads=int(info["threads"].item()),
    )
