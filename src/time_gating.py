"""A fixed, phase-preserving delay gate for complex frequency sweeps.

This is a first-return de-embedding option. The intrinsic booster model is
unchanged: using the gated data assumes the gate retains its full response.
"""

from dataclasses import dataclass
import numpy as np

PREPROCESSING_MODES = ("none", "time_gate")


@dataclass(frozen=True)
class TimeGate:
    start_ns: float = 20.0
    stop_ns: float = 45.0
    taper_ns: float = 2.0

    def __post_init__(self):
        values = np.array([self.start_ns, self.stop_ns, self.taper_ns], float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Time-gate settings must be finite")
        if self.start_ns < 0 or self.stop_ns <= self.start_ns:
            raise ValueError("Time gate requires 0 <= start_ns < stop_ns")
        if self.taper_ns < 0 or 2 * self.taper_ns > self.stop_ns - self.start_ns:
            raise ValueError("Time-gate taper must fit inside both ends of the gate")

    def metadata(self, frequencies_hz):
        f, df = _frequency_grid(frequencies_hz)
        time_gate_window(f, self)
        return dict(
            reflection_preprocessing="time_gate",
            time_gate_enabled=True,
            time_gate_start_ns=float(self.start_ns),
            time_gate_stop_ns=float(self.stop_ns),
            time_gate_taper_ns=float(self.taper_ns),
            time_gate_source_frequency_min_hz=float(f[0]),
            time_gate_source_frequency_max_hz=float(f[-1]),
            time_gate_source_frequency_count=len(f),
            time_gate_source_frequency_spacing_hz=df,
            time_gate_stage="full_sweep_before_analysis_band",
            time_gate_interpretation="first_return_deembedding",
        )


def _frequency_grid(frequencies_hz):
    f = np.asarray(frequencies_hz, float)
    if f.ndim != 1 or len(f) < 2 or not np.all(np.isfinite(f)):
        raise ValueError("Time gating needs a finite one-dimensional frequency grid")
    steps = np.diff(f)
    df = float(steps[0])
    if df <= 0 or not np.allclose(steps, df, rtol=1e-9, atol=1e-3):
        raise ValueError("Time gating needs strictly increasing, uniformly spaced frequencies")
    return f, df


def time_gate_window(frequencies_hz, gate):
    """Delay is modulo 1/df; start/stop are the outer, zero-valued edges."""
    f, df = _frequency_grid(frequencies_hz)
    period_ns = 1e9 / df
    if gate.stop_ns > period_ns:
        raise ValueError(f"Time gate must lie within the {period_ns:g} ns delay period")
    t = np.arange(len(f)) * (period_ns / len(f))
    h = np.zeros(len(f))
    a, b, edge = gate.start_ns, gate.stop_ns, gate.taper_ns
    h[(t >= a + edge) & (t <= b - edge)] = 1
    if edge:
        rise = (t >= a) & (t < a + edge)
        fall = (t > b - edge) & (t <= b)
        h[rise] = 0.5 * (1 - np.cos(np.pi * (t[rise] - a) / edge))
        h[fall] = 0.5 * (1 + np.cos(np.pi * (t[fall] - (b - edge)) / edge))
    if not np.any(h > 0):
        raise ValueError("Time gate contains no sampled delay bins")
    return t, h


def apply_time_gate(traces, frequencies_hz, gate):
    """Apply the same window to every trace, without removing complex phase."""
    f, _ = _frequency_grid(frequencies_hz)
    traces = np.asarray(traces, complex)
    if traces.ndim < 1 or traces.shape[-1] != len(f):
        raise ValueError("Trace frequency axis must be the last axis and match the sweep")
    if not np.all(np.isfinite(traces)):
        raise ValueError("Time gating requires finite complex samples")
    _, h = time_gate_window(f, gate)
    return np.fft.fft(np.fft.ifft(traces, axis=-1) * h, axis=-1)


def preprocessing_metadata(data):
    """Return portable scalar metadata; validate the gate on saved products."""
    mode = str(np.asarray(data.get("reflection_preprocessing", "none")).item())
    enabled = bool(np.asarray(data.get("time_gate_enabled", False)).item())
    if mode not in PREPROCESSING_MODES:
        raise ValueError("Saved reflection uses the removed template correction")
    if enabled != (mode == "time_gate"):
        raise ValueError("Time-gate metadata disagrees with reflection_preprocessing")
    if not enabled:
        return dict(reflection_preprocessing="none", time_gate_enabled=False)
    required = (
        "time_gate_start_ns", "time_gate_stop_ns", "time_gate_taper_ns",
        "time_gate_source_frequency_min_hz", "time_gate_source_frequency_max_hz",
        "time_gate_source_frequency_count", "time_gate_source_frequency_spacing_hz",
        "time_gate_stage", "time_gate_interpretation",
    )
    if any(key not in data for key in required):
        raise ValueError("Saved time-gated product lacks its gate/source metadata")
    meta = {key: np.asarray(data[key]).item() for key in required}
    gate = TimeGate(meta["time_gate_start_ns"], meta["time_gate_stop_ns"], meta["time_gate_taper_ns"])
    n = meta["time_gate_source_frequency_count"]
    df = meta["time_gate_source_frequency_spacing_hz"]
    if not isinstance(n, (int, np.integer)) or n < 2 or not np.isfinite(df) or df <= 0:
        raise ValueError("Invalid source sweep in time-gate metadata")
    f = meta["time_gate_source_frequency_min_hz"] + np.arange(n) * df
    if not np.isclose(f[-1], meta["time_gate_source_frequency_max_hz"], rtol=0, atol=1):
        raise ValueError("Inconsistent source sweep in time-gate metadata")
    if (meta["time_gate_stage"] != "full_sweep_before_analysis_band"
            or meta["time_gate_interpretation"] != "first_return_deembedding"):
        raise ValueError("Unrecognized time-gating convention")
    time_gate_window(f, gate)
    return dict(reflection_preprocessing=mode, time_gate_enabled=True, **meta)
