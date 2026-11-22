"""Check that reflection plot variants preserve their complex inputs."""

import unittest

import matplotlib.pyplot as plt
import numpy as np

from src.analysis_3d_diagnostics import raw_fit_figure, scale_effect_figures
from src.analysis_3d_frequency_plots import gaussian_fit_examples
from src.analysis_3d_plots import phase_trace


class ReflectionProfilePlots(unittest.TestCase):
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
