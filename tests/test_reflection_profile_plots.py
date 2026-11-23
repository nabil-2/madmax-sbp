"""Check that reflection plot variants preserve their complex inputs."""

import unittest

import matplotlib.pyplot as plt
import numpy as np

from src.analysis_3d_diagnostics import raw_fit_figure, scale_effect_figures
from src.analysis_3d_frequency_plots import gaussian_fit_examples
from src.analysis_3d_plots import combined_residual_figure, field_map_figures, field_map_vmax, phase_trace, residual_figures


class ReflectionProfilePlots(unittest.TestCase):
    def test_unscaled_reflection_sections_use_the_scale_at_the_map_frequency(self):
        frequency = 20.825
        raw = np.arange(1., 17.).reshape(1, 4, 2, 2)
        air = np.ones_like(raw, dtype=bool)
        air[:, 1, 0, 0] = False
        xy = np.zeros((4, 2, 2))
        z = np.zeros((4, 2))
        maps = dict(frequency_hz=np.array([frequency * 1e9]), x_m=np.array([-.1, .1]),
                    y_m=np.array([-.1, .1]), thread_endpoint_xy_m=xy, thread_endpoint_z_mm=z,
                    thread_midpoint_z_mm=z.mean(axis=1), disk_slopes=np.zeros((3, 2)),
                    disk_nearface_z_m=np.zeros(3), electric_field_support=air,
                    support=np.zeros_like(air), delta_gamma_magnitude=5*raw)
        result = dict(frequency_hz=np.array([20e9, frequency * 1e9]), quadratic_scale=np.array([0j, 3+4j]),
                      thread_endpoint_xy_m=xy, thread_endpoint_z_mm=z)
        record = dict(thread_endpoint_z_mm=z, disk_slopes_mrad=np.zeros((3, 2)), disk_nearface_z_mm=np.zeros(3))
        options = dict(frequencies_GHz=(frequency,), show_threads=False)
        scaled, = field_map_figures(maps, result, record, observable="delta_gamma", **options)
        unscaled, = field_map_figures(maps, result, record, observable="unscaled_delta_gamma",
                                      title_template="Fitted multiplier {scale_magnitude:.2f}", **options)
        self.assertNotEqual(scaled["stem"], unscaled["stem"])
        self.assertEqual(unscaled["figure"]._suptitle.get_text(), "Fitted multiplier 5.00")
        for item, multiplier in ((scaled, 5), (unscaled, 1)):
            self.addCleanup(plt.close, item["figure"])
            for t, axis in enumerate(item["figure"].axes[:4]):
                mesh = axis.collections[0]
                values = mesh.get_array().reshape(2, 2).T
                np.testing.assert_allclose(values.filled(np.nan), np.where(air[0,t], multiplier*raw[0,t], np.nan))
                self.assertEqual(mesh.get_clim(), (0, multiplier*raw.max()))
        result["quadratic_scale"][:] = 0
        with self.assertRaisesRegex(ValueError, "Regenerate the field map"):
            field_map_vmax(maps, observable="unscaled_delta_gamma", frequencies_GHz=(frequency,), result=result)
        maps["unscaled_delta_gamma_magnitude"] = raw
        maps["delta_gamma_magnitude"][:] = 0
        self.assertEqual(field_map_vmax(maps, observable="unscaled_delta_gamma", frequencies_GHz=(frequency,)), raw.max())

    def test_residual_copies_compare_the_same_measurements_before_and_after_scaling(self):
        threads = np.tile(np.arange(4), 2)
        frequencies = np.array([20.825e9, 21e9])
        data = np.outer([1+2j, -2+1j], np.arange(1, 9, dtype=float))
        data[1, threads == 0] = 0
        background = (10-7j) * np.arange(1, 9)
        template = data * np.array([-2, 2j, -1j, -3])[threads]
        scale = np.sum(template.conj() * data, axis=1) / np.sum(abs(template)**2, axis=1)

        def relative(error, positions):
            signal_norm = np.linalg.norm(data[:, positions], axis=1)
            return np.linalg.norm(error[:, positions], axis=1) / np.where(signal_norm > 0, signal_norm, np.nan)

        before = template - data
        after = scale[:, None] * template - data
        result = dict(frequency_hz=frequencies, eligible=np.array([True, False]), thread_index=threads,
                      observed_S22=data+background, fitted_background=np.broadcast_to(background, data.shape),
                      template_S22=template, geometry_relative_residual=relative(before, slice(None)),
                      relative_residual=relative(after, slice(None)),
                      relative_residual_by_thread=np.column_stack([relative(after, threads == t) for t in range(4)]))
        scaled = residual_figures(result)
        unscaled = residual_figures(result, unscaled_model=True, profile_frequency_GHz=20.825)
        for scaled_item, unscaled_item in zip(scaled, unscaled):
            self.assertNotEqual(scaled_item["stem"], unscaled_item["stem"])
        for entries, error in ((scaled, after), (unscaled, before)):
            for item in entries:
                self.addCleanup(plt.close, item["figure"])
            pooled, individual = [item["figure"].axes[0] for item in entries]
            expected = 100 * relative(error, slice(None))
            np.testing.assert_allclose(pooled.lines[0].get_ydata(), expected)
            self.assertFalse(any(line.get_marker() == "o" for line in pooled.lines))
            for t in range(4):
                np.testing.assert_allclose(individual.lines[t].get_ydata(), 100 * relative(error, threads == t))
        for item in unscaled:
            ax = item["figure"].axes[0]
            zero_model, = [line for line in ax.lines if line.get_label() == "Zero model (100%)"]
            np.testing.assert_array_equal(zero_model.get_ydata(), [100, 100])
            self.assertGreater(ax.get_ylim()[1], max(np.nanmax(line.get_ydata()) for line in ax.lines))
        combined = unscaled[0]["figure"].axes[0]
        marker, = [line for line in combined.lines if line.get_marker() == "D"]
        np.testing.assert_allclose(marker.get_xdata(), [20.825])
        np.testing.assert_allclose(marker.get_ydata(), 100 * relative(before, slice(None))[:1])

        nominal = dict(frequency_hz=frequencies, eligible=result["eligible"],
                       geometry_relative_residual=relative(-data, slice(None)))
        only_combined = combined_residual_figure(nominal, unscaled_model=True, stem="nominal_residual_before_scaling")
        self.addCleanup(plt.close, only_combined["figure"])
        self.assertNotEqual(only_combined["stem"], unscaled[0]["stem"])
        curve, zero_model = only_combined["figure"].axes[0].lines
        np.testing.assert_array_equal(curve.get_ydata(), [100, 100])
        np.testing.assert_array_equal(zero_model.get_ydata(), [100, 100])

        overlay = combined_residual_figure(result, nominal_result=nominal, unscaled_model=True,
                                           objective_label_template="Fitted geometry")
        self.addCleanup(plt.close, overlay["figure"])
        nominal_curve, fitted_curve, zero_model = overlay["figure"].axes[0].lines
        self.assertEqual([nominal_curve.get_label(), fitted_curve.get_label()], ["Nominal geometry", "Fitted geometry"])
        for actual, original in ((nominal_curve, curve), (fitted_curve, combined.lines[0])):
            np.testing.assert_array_equal(actual.get_xdata(), original.get_xdata())
            np.testing.assert_array_equal(actual.get_ydata(), original.get_ydata())
            self.assertEqual(actual.get_marker(), "None")
        np.testing.assert_array_equal(zero_model.get_ydata(), [100, 100])
        with self.assertRaisesRegex(ValueError, "frequency grid"):
            combined_residual_figure(result, nominal_result=dict(nominal, frequency_hz=frequencies[::-1]),
                                     unscaled_model=True)

    def test_unscaled_reflection_copy_uses_the_same_data_and_unit_scale_on_every_thread(self):
        threads = np.tile(np.arange(4), 3)
        positions = np.repeat([.03, -.02, 0.], 4)
        i = np.arange(len(threads))
        background = (2 + .1j) + (.3 - .2j) * i
        measured = (.4 + .3j) * (i - 5)
        template = (.2 - .5j) * (i + 1)
        for subtract_background, scale in ((True, -2 + 3j), (False, 0j)):
            result = dict(frequency_hz=np.array([20.825e9]), thread_index=threads,
                          signed_line_m=positions, fitted_background=background[None],
                          observed_S22=(background + measured)[None], template_S22=template[None],
                          predicted_S22=(background + scale * template)[None])
            options = dict(show_background=False, subtract_background=subtract_background)
            fitted = raw_fit_figure(result, **options)
            unscaled = raw_fit_figure(result, **options, unscaled_model=True)
            self.assertNotEqual(fitted["stem"], unscaled["stem"])
            self.assertEqual(fitted["figure"].axes[0].lines[1].get_label(), "Fitted model")
            self.assertEqual(unscaled["figure"].axes[0].lines[1].get_label(), "Unscaled model")
            offset = 0 if subtract_background else background
            for item, model in ((fitted, scale * template), (unscaled, template)):
                self.addCleanup(plt.close, item["figure"])
                axes = item["figure"].axes
                self.assertEqual(len(axes), 8)
                for thread in range(4):
                    ids = np.flatnonzero(threads == thread)
                    ids = ids[np.argsort(positions[ids])]
                    for axis, component in zip(axes[2*thread:2*thread+2], (np.real, np.imag)):
                        points, curve = axis.lines
                        np.testing.assert_array_equal(points.get_xdata(), 1000 * positions[ids])
                        np.testing.assert_array_equal(curve.get_xdata(), points.get_xdata())
                        np.testing.assert_allclose(points.get_ydata(), component((measured + offset)[ids]))
                        np.testing.assert_allclose(curve.get_ydata(), component((model + offset)[ids]))

    def test_phase_wrap_preserves_samples_and_zero_has_undefined_phase(self):
        signal = np.exp(1j * np.deg2rad([179, -178, -90, 0, 25]))
        signal[3] = 0
        x, y = phase_trace(np.arange(5), signal)
        np.testing.assert_allclose(x, [0, np.nan, 1, 2, 3, 4])
        np.testing.assert_allclose(y, [179, np.nan, -178, -90, np.nan, 25])

    def test_gaussian_magnitude_and_phase_match_the_cartesian_curves(self):
        observed = np.array([[2+1j, 1+2j], [3+1j, 3+2j], [2-1j, 2+3j]])
        profiles = dict(
            frequency_hz=np.array([20.825e9, 21.010e9]), thread_index=np.full(3, 3),
            signed_line_m=np.array([.03, -.02, 0]), transient_trace_mask=np.zeros(3, bool),
            observed_S22=observed,
            gaussian_parameters=np.tile([.1, .7, .8], (4, 2, 1)),
            gaussian_coefficients=np.tile([2+1j, .1+.2j, -1+.2j], (4, 2, 1)),
        )
        metrics = dict(selected=np.array([True, False]),
                       accepted=np.tile([[True], [False]], (1, 4)),
                       q=np.tile([[.1], [.3]], (1, 4)), threshold=.20,
                       at_bound=np.zeros((2, 4), bool))
        original = gaussian_fit_examples(profiles, metrics)
        polar = gaussian_fit_examples(profiles, metrics, magnitude_phase=True)
        for item in (polar, original):
            self.addCleanup(plt.close, item["figure"])
        self.assertNotEqual(original["stem"], polar["stem"])
        for column, axis in enumerate(original["figure"].axes):
            magnitude, phase = polar["figure"].axes[column::2]
            for i in range(2):  # Measured samples and the complete fitted curve
                x, real = axis.lines[i].get_data()
                signal = real + 1j * axis.lines[i+2].get_ydata()
                np.testing.assert_allclose(magnitude.lines[i].get_xdata(), x)
                np.testing.assert_allclose(magnitude.lines[i].get_ydata(), abs(signal))
                np.testing.assert_allclose(phase.lines[i].get_xdata(), x)
                np.testing.assert_allclose(phase.lines[i].get_ydata(), np.angle(signal, deg=True))

    def test_scale_uses_background_subtracted_data_and_complex_rotation(self):
        measured = np.array([2+1j, 3+3j, 4+1j])
        template = np.array([1+2j, 2+2j, 3-1j])
        background = np.array([1-2j, 2-1j, 3+1j])
        scale = -2+1j
        result = dict(frequency_hz=np.array([20.825e9]), quadratic_scale=np.array([scale]),
                      thread_index=np.full(3, 3), signed_line_m=np.array([.02, -.01, 0]),
                      observed_S22=(measured+background)[None, :],
                      fitted_background=background[None, :], template_S22=template[None, :])
        polar = scale_effect_figures(result, magnitude_phase=True)
        order = np.argsort(result["signed_line_m"])
        for item, model in zip(polar, (template, scale * template)):
            self.addCleanup(plt.close, item["figure"])
            magnitude, phase = item["figure"].axes
            for i, signal in enumerate((measured[order], model[order])):
                np.testing.assert_allclose(magnitude.lines[i].get_ydata(), abs(signal))
                x, phase_degrees = phase.lines[i].get_data()
                np.testing.assert_allclose(x[np.isfinite(x)], 1000 * result["signed_line_m"][order])
                np.testing.assert_allclose(phase_degrees[np.isfinite(x)], np.angle(signal, deg=True))
        for before, after in zip(polar[0]["figure"].axes, polar[1]["figure"].axes):
            self.assertEqual(before.get_ylim(), after.get_ylim())
