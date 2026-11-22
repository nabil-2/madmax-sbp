"""Check a known delayed signal, phase, baseline commutation and CLI isolation."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.time_gating import TimeGate, apply_time_gate, time_gate_window, preprocessing_metadata
from src.analysis_3d_inputs import endpoint_background, prepare_measurement, load_measurement
from src.analysis_3d_plots import load as load_plot
from src import time_gating_plots
from src import run_3d


def sweep():
    f = 12e9 + np.arange(2001) * 5e6
    delay = np.arange(len(f)) / (len(f) * 5e6)
    wave = lambda index: np.exp(-2j * np.pi * (f - f[0]) * delay[index])
    return f, wave


class TimeGateTests(unittest.TestCase):
    def test_keeps_known_pulse_with_its_complex_phase_and_rejects_other_returns(self):
        f, wave = sweep()
        wanted = (1.2 - .7j) * wave(250)
        raw = wanted + (.3 + .4j) * wave(50) + (2 - 3j) * wave(550)
        gated = apply_time_gate(np.stack([raw, 2j * raw]), f, TimeGate())
        np.testing.assert_allclose(gated, np.stack([wanted, 2j * wanted]), atol=2e-12)

    def test_window_edges_and_rejects_invalid_settings_and_frequency_grids(self):
        f = 12e9 + np.arange(2000) * 5e6  # Exact 0.1 ns delay bins.
        t, h = time_gate_window(f, TimeGate())
        for delay, expected in ((19, 0), (20, 0), (21, .5), (22, 1),
                                (43, 1), (44, .5), (45, 0), (46, 0)):
            np.testing.assert_allclose(h[np.argmin(abs(t-delay))], expected, atol=1e-12)
        for args in ((-1, 45, 2), (45, 20, 2), (20, 45, 13), (20, 45, -1), (20, np.nan, 2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TimeGate(*args)
        for invalid in (f[::-1], f[[0, 1, 3]], [f[0]], [np.nan, f[1]]):
            with self.assertRaises(ValueError):
                apply_time_gate(np.ones(len(invalid), complex), invalid, TimeGate())
        with self.assertRaisesRegex(ValueError, 'delay period'):
            time_gate_window(f, TimeGate(20, 201, 2))

    def test_fixed_endpoint_baseline_and_common_gate_commute(self):
        f, wave = sweep()
        x = np.linspace(-.2, .2, 24)
        raw = ((.4+.2j) + (.03-.01j)*x[:, None]) * wave(50)
        raw += np.exp(-2*(x[:, None]/.08)**2) * (wave(250)+.4j*wave(550))
        baseline = endpoint_background(x, raw)[0]
        gated_raw = apply_time_gate(raw, f, TimeGate())
        gated_baseline = endpoint_background(x, gated_raw)[0]
        np.testing.assert_allclose(gated_raw-gated_baseline,
                                   apply_time_gate(raw-baseline, f, TimeGate()), atol=1e-12)

    def test_preparation_gates_full_sweep_then_crops_and_preserves_raw_data(self):
        f, wave = sweep()
        x = np.tile(np.linspace(-.2, .2, 16), 4)
        shape = np.exp(-2*(x/.09)**2)
        wanted = (1-.3j) * wave(250)
        raw = (.3+.02j*x[:, None])*wave(50) + shape[:, None]*(wanted+(.4+.7j)*wave(550))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with h5py.File(root/'s11_traces.h5', 'w') as h:
                h['frequencies_Hz'] = f
                h['s_parameter'] = raw
            pd.DataFrame(dict(measurement_json=[json.dumps({'trace_index': i}) for i in range(64)],
                              sub_thread_index=np.repeat(np.arange(4), 16), position_m=x,
                              position_x_m=x, position_y_m=np.zeros(64), position_z_m=np.zeros(64))).to_csv(root/'scan_log.csv', index=False)
            profile = (np.array([0., .9, 0.]), np.array([0j, 0j, 1+0j]), 0., 0., True)
            with patch('src.analysis_3d_inputs.fit_profile', return_value=profile), \
                 patch('src.analysis_3d_inputs.transverse_integral', return_value=0.):
                path = prepare_measurement(root, root/'gated.npz', time_gate=TimeGate())
            a = load_measurement(path)
            keep = (f>=20e9)&(f<=22e9)
            np.testing.assert_array_equal(a['raw_observed_S22'], raw[:, keep])
            np.testing.assert_allclose(a['observed_S22'], shape[:, None]*wanted[keep], atol=1e-12)
            diagnostics = time_gating_plots.measurement_diagnostics(root, a)
            np.testing.assert_array_equal(diagnostics['raw_gamma'], raw)
            np.testing.assert_allclose(diagnostics['gated_gamma'], shape[:, None]*wanted, atol=1e-12)
            self.assertEqual(a['reflection_preprocessing'].item(), 'time_gate')
            self.assertEqual(a['time_gate_source_frequency_count'], 2001)
            self.assertEqual(preprocessing_metadata(a)['time_gate_stop_ns'], 45.)
            load_plot(path)  # The plotting loader recognizes the same provenance.
            with h5py.File(root/'s11_traces.h5') as h:
                np.testing.assert_array_equal(h['s_parameter'][:], raw)
            a.pop('raw_observed_S22')
            np.savez(root/'incomplete.npz', **a)
            with self.assertRaisesRegex(ValueError, 'original raw samples'):
                load_measurement(root/'incomplete.npz')

    def test_total_reflection_figures_include_background_and_have_separate_exports(self):
        f, wave = sweep()
        gate = TimeGate()
        delay, window = time_gate_window(f, gate)
        threads = np.repeat(np.arange(4), 2)
        positions = np.tile([.01, 0.], 4)
        bead = (1 + positions[:, None]) * wave(250)
        raw = bead + .8j*wave(80) + .5*wave(300)
        gated = apply_time_gate(raw, f, gate)
        band = np.flatnonzero(f >= 20e9)
        data = dict(raw_gamma=raw, gated_gamma=gated, before=bead, after=bead,
                    thread_index=threads, signed_line_m=positions, frequency_hz=f,
                    band_index=band, delay_ns=delay, window=window, gate=gate)
        k = np.flatnonzero(f == 20.795e9)[0]
        for observable, before, after in [('gamma', raw, gated), ('delta_gamma', bead, bead)]:
            with self.subTest(observable=observable):
                options = {'observable': observable} if observable == 'gamma' else {}
                spectrum = time_gating_plots.spectrum_figure(data, **options)
                profiles = time_gating_plots.thread_profiles_figure(data, 20.795, **options)
                delays = time_gating_plots.delay_figure(data, **options)
                for item in (spectrum, profiles, delays):
                    self.addCleanup(plt.close, item['figure'])
                    self.assertEqual(item['stem'].endswith('_gamma'), observable == 'gamma')
                    self.assertEqual(r'\Delta' in item['figure'].axes[0].get_ylabel(), observable == 'delta_gamma')
                for i, values in enumerate((before, after)):
                    for axis, component in zip(spectrum['figure'].axes, (np.real, np.imag)):
                        np.testing.assert_allclose(axis.lines[i].get_ydata(), component(values[-1, band]))
                    for t, axis in enumerate(profiles['figure'].axes):
                        # Inputs on each thread run in descending position order.
                        np.testing.assert_allclose(axis.lines[i].get_ydata(), abs(values[threads == t, k][::-1]))
                    line = delays['figure'].axes[0].lines[i]
                    expected = abs(np.fft.ifft(values[-1]))
                    keep = expected > 1e-10
                    np.testing.assert_allclose(line.get_ydata()[keep], 20*np.log10(expected[keep]), atol=1e-10)
                    if i == 1:
                        self.assertTrue(np.isnan(line.get_ydata()[window == 0]).all())

    def test_rejects_unrecorded_gating(self):
        with self.assertRaisesRegex(ValueError, 'metadata'):
            preprocessing_metadata(dict(reflection_preprocessing='time_gate'))
        with self.assertRaisesRegex(ValueError, 'lacks'):
            preprocessing_metadata(dict(reflection_preprocessing='time_gate', time_gate_enabled=True))


class TimeGateCLITests(unittest.TestCase):
    def test_prepare_only_selects_an_isolated_gated_directory(self):
        with patch('sys.argv', ['run_3d', '--prepare-only', '--time-gate']), \
             patch.object(run_3d, 'prepare_inputs') as prepare, patch.object(run_3d, 'run') as run:
            run_3d.main()
        self.assertEqual(prepare.call_args.args[0], 'data/3d/time_gated')
        self.assertEqual(prepare.call_args.kwargs['time_gate'], TimeGate())
        run.assert_not_called()

    def test_both_modes_reuse_same_prepared_input_directory(self):
        with patch('sys.argv', ['run_3d', '--both', '--prepare', '--time-gate']), \
             patch.object(run_3d, 'prepare_inputs'), patch.object(run_3d.subprocess, 'run') as children:
            run_3d.main()
        self.assertEqual(children.call_count, 2)
        for call in children.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index('--data-dir')+1], 'data/3d/time_gated')
            self.assertNotIn('--time-gate', command)

    def test_reusing_gated_inputs_keeps_gated_output_directory(self):
        f, _ = sweep()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'measurement_inputs.npz').touch()
            with patch('sys.argv', ['run_3d', '--data-dir', directory]), \
                 patch.object(run_3d, 'load_measurement', return_value=TimeGate().metadata(f)), \
                 patch.object(run_3d, 'run') as run:
                run_3d.main()
        self.assertEqual(run.call_args.args[0], 'outputs/time_gated/after_geometry')

    def test_isolated_run_cannot_activate_against_unrelated_root_inputs(self):
        with self.assertRaisesRegex(ValueError, 'Isolated inputs'):
            run_3d.run('unused', 1, data_dir='data/3d/time_gated', activate=True)

    def test_gate_request_cannot_silently_reuse_ungated_inputs(self):
        for args in (['--time-gate'], ['--gate-stop-ns', '50'],
                     ['--prepare-only', '--time-gate', '--gate-taper-ns', '15']):
            with self.subTest(args=args), patch('sys.argv', ['run_3d', *args]), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                run_3d.main()
            self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
