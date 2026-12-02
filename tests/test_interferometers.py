"""IDS position readout, scan timing, partial runs, and legacy configurations."""

import csv
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

from src.acquisition import MeasurementConfig, VnaMeasurement, acquire, create_demo_config
from src.interferometers import DISKS, IDS3010, POSITION_FILE


class InterferometerScanTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.config = MeasurementConfig.from_file(create_demo_config(temp))
        self.config.scan.sub_thread_indices = [0]
        self.config.interferometers.sample_interval_s = 0.01
        self.output = Path(temp) / "run"
        self.config.output_dir = str(self.output)
        self.addresses = self.config.interferometers.disk_ip_addresses
        self.commands = {address: [] for address in self.addresses.values()}
        self.sweep_active = Event()
        self.sample_during_sweep = Event()
        self.fail_in_sweep = False

    def connect(self, endpoint, timeout):
        """Emulate firmware 1.7.9 on disks 1/2 and 2.0.0 on disk 3."""
        address, port = endpoint
        self.assertEqual(port, 9090)
        self.assertGreater(timeout, 0)
        disk = list(self.addresses.values()).index(address) + 1
        connection = MagicMock()
        commands = self.commands[address]

        def reply(_size):
            packet = json.loads(connection.sendall.call_args.args[0])
            self.assertEqual((packet["jsonrpc"], packet["api"]), ("2.0", 2))
            namespace = "sen" if disk == 3 else "ids"
            prefix = f"com.attocube.{namespace}."
            if not packet["method"].startswith(prefix):
                commands.append(packet["method"])
                error = {"code": -32601, "message": "Method not found"}
                return json.dumps({"jsonrpc": "2.0", "id": packet["id"], "error": error}).encode()
            if namespace == "sen":
                self.assertEqual(packet["pid"], "sen")
            else:
                self.assertNotIn("pid", packet)
            method = packet["method"].removeprefix(prefix)
            commands.append(method)
            if method == "system.getCurrentMode":
                idle = disk == 2 and "system.startMeasurement" not in commands
                result = [0, "system idle" if idle else "measurement running"]
            elif method in ("system.startMeasurement", "system.stopMeasurement"):
                result = [0]
            elif method == "displacement.getAbsolutePositions":
                result = [0, 100 * disk + 1, 100 * disk + 2, 100 * disk + 3]
                if disk == 3 and self.sweep_active.is_set():
                    self.sample_during_sweep.set()
                    if self.fail_in_sweep:
                        result = [17]
            else:
                raise AssertionError(method)
            return (json.dumps({"id": packet["id"], "result": result}) + "\r\n").encode()

        connection.makefile.return_value.__enter__.return_value.readline.side_effect = reply
        return connection

    def scan_with_ids(self):
        # Exercise the normal hardware path with the motor and VNA on the bench simulated.
        from src.acquisition import build_motor

        def sweep(_measurement, _point):
            self.sweep_active.set()
            self.assertTrue(self.sample_during_sweep.wait(3))
            return {}

        with (
            patch("src.acquisition.build_motor", return_value=build_motor(self.config, True)),
            patch("src.interferometers.socket.create_connection", side_effect=self.connect),
            patch.object(VnaMeasurement, "measure", sweep),
        ):
            acquire(self.config, vna_testmode=True, progress=False)

    def manifest(self):
        return json.loads((self.output / "scan_manifest.json").read_text())

    def rows(self):
        with (self.output / POSITION_FILE).open(newline="") as fh:
            return list(csv.DictReader(fh))

    def test_records_all_disks_during_sweep(self):
        self.scan_with_ids()
        rows = self.rows()
        self.assertGreaterEqual(len(rows), 3)
        manifest = self.manifest()
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["interferometers"]["samples"], len(rows))
        self.assertFalse(manifest["interferometers"]["simulated"])
        for i, disk in enumerate(DISKS, 1):
            times = [datetime.fromisoformat(row[f"{disk}_timestamp_utc"]) for row in rows]
            self.assertEqual(times, sorted(times))
            for axis in (1, 2, 3):
                self.assertEqual(int(rows[1][f"{disk}_axis_{axis}_pm"]), i * 100 + axis)
            rejected = [cmd for cmd in self.commands[self.addresses[disk]] if cmd.startswith("com.")]
            self.assertEqual(rejected, ["com.attocube.sen.system.getCurrentMode"] if i < 3 else [])
            for method in ("system.startMeasurement", "system.stopMeasurement"):
                self.assertEqual(self.commands[self.addresses[disk]].count(method), int(i == 2))

    def test_namespace_probe_propagates_unrelated_errors(self):
        for reply in (
            {"id": 1, "error": {"code": -32603, "message": "Internal error"}},
            {"id": 999, "error": {"code": -32601, "message": "Method not found"}},
        ):
            with self.subTest(reply=reply), patch("socket.create_connection") as connect:
                sock = connect.return_value
                reader = sock.makefile.return_value.__enter__.return_value
                reader.readline.return_value = json.dumps(reply).encode()
                with self.assertRaisesRegex(RuntimeError, r"com\.attocube\.sen\.system\.getCurrentMode"):
                    with IDS3010.measuring(self.addresses["disk_1"]):
                        self.fail("unexpected connection")
                sock.sendall.assert_called_once()

    def test_device_failure_preserves_complete_rows_and_closes_run(self):
        self.fail_in_sweep = True
        with self.assertRaisesRegex(RuntimeError, r"192\.168\.3\.5.*status 17"):
            self.scan_with_ids()
        manifest = self.manifest()
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("status 17", manifest["error"])
        self.assertEqual(len(self.rows()), manifest["interferometers"]["samples"])
        self.assertGreaterEqual(len(self.rows()), 1)
        self.assertIn("system.stopMeasurement", self.commands[self.addresses["disk_2"]])

    def test_interrupt_stops_recording_and_keeps_partial_data(self):
        with patch.object(VnaMeasurement, "measure", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                acquire(self.config, simulate=True, vna_testmode=True, progress=False)
        manifest = self.manifest()
        self.assertEqual(manifest["status"], "aborted")
        self.assertGreaterEqual(len(self.rows()), 1)
        self.assertEqual(manifest["interferometers"]["samples"], len(self.rows()))

    def test_simulation_and_legacy_overwrite(self):
        with patch(
            "socket.create_connection", side_effect=AssertionError("unexpected network I/O")
        ):
            acquire(self.config, simulate=True, vna_testmode=True, progress=False)
            self.assertTrue(self.manifest()["interferometers"]["simulated"])
            self.assertTrue(self.rows())
            # Older configuration files omit the entire section.
            self.config.interferometers = MeasurementConfig.from_dict({}).interferometers
            with self.assertRaises(FileExistsError):
                acquire(self.config, simulate=True, vna_testmode=True, progress=False)
            acquire(self.config, simulate=True, vna_testmode=True, overwrite=True, progress=False)
            self.assertFalse((self.output / POSITION_FILE).exists())
            self.assertNotIn("interferometers", self.manifest())
