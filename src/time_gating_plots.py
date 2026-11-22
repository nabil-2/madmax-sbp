"""Show the recorded time gate using measurement data and saved preprocessing."""

import numpy as np
import matplotlib.pyplot as plt

from .analysis_band import load_raw_traces
from .analysis_3d_inputs import endpoint_background
from .analysis_3d_plots import entry
from .plot_text import render_text, THREAD_COLORS
from .time_gating import TimeGate, apply_time_gate, time_gate_window, preprocessing_metadata


def measurement_diagnostics(run_dir, profiles):
    """Reconstruct the full-sweep gate and verify the saved in-band inputs.

    Backgrounds use the same first/last valid samples as preparation. Their
    linear fit commutes with the frequency-axis gate. No model enters here.
    """
    meta = preprocessing_metadata(profiles)
    if not meta["time_gate_enabled"]:
        raise ValueError("Time-gate diagnostics require a time-gated dataset")
    gate = TimeGate(meta["time_gate_start_ns"], meta["time_gate_stop_ns"], meta["time_gate_taper_ns"])
    frequency, acquired = load_raw_traces(run_dir, full_band=True)
    expected = (meta["time_gate_source_frequency_min_hz"]
                + np.arange(meta["time_gate_source_frequency_count"])
                * meta["time_gate_source_frequency_spacing_hz"])
    np.testing.assert_array_equal(frequency, expected)
    raw = acquired[profiles["trace_index"]]
    band = np.searchsorted(frequency, profiles["frequency_hz"])
    np.testing.assert_array_equal(frequency[band], profiles["frequency_hz"])
    np.testing.assert_array_equal(raw[:, band], profiles["raw_observed_S22"])
    position = profiles["signed_line_m"]
    thread = profiles["thread_index"]
    background = np.empty_like(raw)
    references = np.zeros(len(raw), bool)
    for t in range(4):
        all_rows = np.flatnonzero(thread == t)
        valid = all_rows[~profiles["transient_trace_mask"][all_rows]]
        _, reference, coefficients = endpoint_background(
            position[valid], raw[valid], int(profiles["reference_points_per_end"])
        )
        background[all_rows] = np.column_stack((np.ones(len(all_rows)), position[all_rows] / 0.1)) @ coefficients
        references[valid] = reference
    np.testing.assert_array_equal(references, profiles["background_reference_mask"])
    gated = apply_time_gate(raw, frequency, gate)
    gated_background = apply_time_gate(background, frequency, gate)
    np.testing.assert_allclose(gated[:, band], profiles["observed_S22"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(gated_background[:, band], profiles["fixed_background_S22"],
                               rtol=1e-12, atol=1e-15)
    before = raw - background
    after = gated - gated_background
    np.testing.assert_allclose(apply_time_gate(before, frequency, gate), after, rtol=1e-11, atol=1e-15)
    delay, window = time_gate_window(frequency, gate)
    return dict(frequency_hz=frequency, band_index=band, before=before, after=after,
                raw_gamma=raw, gated_gamma=gated,
                delay_ns=delay, window=window, gate=gate,
                thread_index=thread, signed_line_m=position)


def _traces(data, observable):
    """Select the before/after arrays, matching math label and export suffix."""
    if observable == "gamma":
        return data["raw_gamma"], data["gated_gamma"], r"\Gamma", "_gamma"
    if observable == "delta_gamma":
        return data["before"], data["after"], r"\Delta\Gamma", ""
    raise ValueError("Choose observable='gamma' or 'delta_gamma'")


def _sample(data, thread, position_mm):
    rows = np.flatnonzero(data["thread_index"] == thread)
    if not len(rows):
        raise ValueError(f"Unknown thread T{thread}")
    index = rows[np.argmin(abs(data["signed_line_m"][rows] * 1000 - position_mm))]
    context = dict(thread_index=thread, position_mm=data["signed_line_m"][index] * 1000)
    return index, context


def delay_figure(
    data, *, thread=3, position_mm=0.0, dynamic_range_db=80, observable="delta_gamma",
    title="Time gating | T{thread_index} | s = {position_mm:.1f} mm",
    overview_title="Full delay period | {minimum_GHz:g}–{maximum_GHz:g} GHz source sweep",
    zoom_title="Gate region | {start_ns:g}–{stop_ns:g} ns | {taper_ns:g} ns cosine edges",
    x_label=r"Delay $\tau$ [ns]",
    y_label=r"$20\log_{10}|\mathrm{IFFT}({symbol})|$ [dB]",
    window_y_label=r"Gate $h(\tau)$",
    before_label="Before gate", after_label="After gate", window_label="Time window",
):
    index, context = _sample(data, thread, position_mm)
    gate = data["gate"]
    context.update(minimum_GHz=data["frequency_hz"][0] / 1e9,
                   maximum_GHz=data["frequency_hz"][-1] / 1e9,
                   start_ns=gate.start_ns, stop_ns=gate.stop_ns, taper_ns=gate.taper_ns)
    ungated, gated, symbol, suffix = _traces(data, observable)
    tiny = np.finfo(float).tiny
    before = 20 * np.log10(np.maximum(np.abs(np.fft.ifft(ungated[index])), tiny))
    after = 20 * np.log10(np.maximum(np.abs(np.fft.ifft(gated[index])), tiny))
    after[data["window"] == 0] = np.nan  # A zero response has no finite dB value.
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharey=True, layout="constrained")
    high = float(np.max(before))
    period = 1e9 / np.diff(data["frequency_hz"])[0]
    for axis, limits, subtitle in zip(
        axes, ((0, period), (max(0, gate.start_ns - 5), min(period, gate.stop_ns + 10))),
        (overview_title, zoom_title),
    ):
        raw_line, = axis.plot(data["delay_ns"], before, color="0.55", lw=1.1, label=render_text(before_label))
        kept_line, = axis.plot(data["delay_ns"], after, color=THREAD_COLORS[thread], lw=1.6,
                              label=render_text(after_label))
        axis.axvspan(gate.start_ns, gate.stop_ns, color=THREAD_COLORS[thread], alpha=.07)
        window_axis = axis.twinx()
        window_line, = window_axis.plot(data["delay_ns"], data["window"], color="#B56A00", lw=1.3,
                                        label=render_text(window_label))
        window_axis.set(ylim=(-.03, 1.08), ylabel=render_text(window_y_label))
        window_axis.tick_params(axis="y", colors="#9A5B00")
        axis.set(xlim=limits, ylim=(high - dynamic_range_db, high + 5),
                 xlabel=render_text(x_label), ylabel=render_text(y_label, symbol=symbol),
                 title=render_text(subtitle, **context))
        axis.grid(alpha=.15)
    axes[0].legend(handles=[raw_line, kept_line, window_line], loc="upper right", fontsize=8)
    figure.suptitle(render_text(title, **context))
    signal = "total measured reflection" if observable == "gamma" else "bead-dependent reflection"
    return entry(figure, f"time_gate_delay_T{thread}{suffix}", f"Delay-domain time gate | {signal}",
                 f"Absolute inverse-FFT amplitudes of the full-sweep {signal}. "
                 "The lower panel resolves the cosine edges of the time window.")


def spectrum_figure(
    data, *, thread=3, position_mm=0.0, observable="delta_gamma",
    title="Effect of time gating | T{thread_index} | s = {position_mm:.1f} mm",
    x_label="Frequency [GHz]",
    real_y_label=r"$\mathrm{Re}\,{symbol}$", imaginary_y_label=r"$\mathrm{Im}\,{symbol}$",
    before_label="Before gate", after_label="After gate",
):
    index, context = _sample(data, thread, position_mm)
    ungated, gated, symbol, suffix = _traces(data, observable)
    band = data["band_index"]
    frequency = data["frequency_hz"][band] / 1e9
    figure, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, sharey=True, layout="constrained")
    for axis, component, label in zip(axes, (np.real, np.imag), (real_y_label, imaginary_y_label)):
        axis.plot(frequency, component(ungated[index, band]), color="0.55", lw=1.2,
                  label=render_text(before_label))
        axis.plot(frequency, component(gated[index, band]), color=THREAD_COLORS[thread], lw=1.6,
                  label=render_text(after_label))
        axis.axhline(0, color="0.8", lw=.7)
        axis.set(xlim=(frequency[0], frequency[-1]), ylabel=render_text(label, symbol=symbol))
        axis.grid(alpha=.15)
    axes[0].legend(fontsize=9)
    axes[-1].set_xlabel(render_text(x_label))
    figure.suptitle(render_text(title, **context))
    signal = "total measured reflection" if observable == "gamma" else "baseline-subtracted bead response"
    return entry(figure, f"time_gate_spectrum_T{thread}{suffix}", f"Complex {signal} before and after gating",
                 f"Real and imaginary parts of the {signal} in the analysis band before and after the "
                 "full-sweep gate. Both panels use the same y scale.")


def thread_profiles_figure(
    data, frequency_GHz=20.795, *, share_y=False, observable="delta_gamma",
    title="Effect of time gating along the threads | {frequency_GHz:.3f} GHz",
    panel_title="T{thread_index}", x_label=r"$s$ [mm]", y_label=r"$|{symbol}|$",
    before_label="Before gate", after_label="After gate",
):
    band = data["band_index"]
    k = int(band[np.argmin(abs(data["frequency_hz"][band] - frequency_GHz * 1e9))])
    if abs(data["frequency_hz"][k] - frequency_GHz * 1e9) > 1:
        raise ValueError("Choose an acquired frequency")
    ungated, gated, symbol, suffix = _traces(data, observable)
    before, after = abs(ungated[:, k]), abs(gated[:, k])
    context = dict(frequency_GHz=data["frequency_hz"][k] / 1e9)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=share_y, layout="constrained")
    for thread, axis in enumerate(axes.flat):
        rows = np.flatnonzero(data["thread_index"] == thread)
        rows = rows[np.argsort(data["signed_line_m"][rows])]
        x = data["signed_line_m"][rows] * 1000
        axis.plot(x, before[rows], ".-", color="0.6", lw=.9, ms=3,
                  label=render_text(before_label))
        axis.plot(x, after[rows], ".-", color=THREAD_COLORS[thread], lw=1.3, ms=3,
                  label=render_text(after_label))
        axis.set(xlabel=render_text(x_label), ylabel=render_text(y_label, symbol=symbol),
                 title=render_text(panel_title, thread_index=thread))
        if not share_y:
            peak = max(before[rows].max(), after[rows].max())
            axis.set_ylim(0, 1.08 * peak if peak else 1)
        axis.tick_params(labelbottom=True)
        axis.legend(loc="upper left", fontsize=8)
        axis.grid(alpha=.15)
    if share_y:
        peak = max(before.max(), after.max())
        axes.flat[0].set_ylim(0, 1.08 * peak if peak else 1)
    figure.suptitle(render_text(title, **context))
    stem = "time_gate_thread_profiles_" + f"{context['frequency_GHz']:.3f}".replace(".", "p")
    signal = "total reflection" if observable == "gamma" else "baseline-subtracted bead response"
    return entry(figure, stem + suffix, f"Measured {signal} profiles before and after gating",
                 f"Magnitude of the {signal} at all acquired points on T0–T3 at the same frequency. "
                 + ("The panels share both axis scales. " if share_y else "The panels share x and use individual y ranges. ")
                 + "Lines connect the measured samples.")
