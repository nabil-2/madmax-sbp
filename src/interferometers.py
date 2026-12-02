"""Time-series acquisition for three Ethernet-connected attocube IDS3010s."""

from __future__ import annotations

import csv
import json
import math
import socket
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from ipaddress import IPv4Address
from pathlib import Path
from threading import Event, Thread

DISKS = ("disk_1", "disk_2", "disk_3")
POSITION_FILE = "interferometer_positions.csv"


@dataclass
class InterferometerConfig:
    disk_ip_addresses: dict[str, str]
    sample_interval_s: float = 1.0

    def __post_init__(self):
        if set(self.disk_ip_addresses) != set(DISKS):
            raise ValueError(f"interferometers.disk_ip_addresses requires {', '.join(DISKS)}")
        addresses = {IPv4Address(address) for address in self.disk_ip_addresses.values()}
        if len(addresses) != len(DISKS):
            raise ValueError("Each disk must have its own interferometer address")
        if not math.isfinite(self.sample_interval_s) or self.sample_interval_s <= 0:
            raise ValueError("interferometers.sample_interval_s must be finite and positive")


def timestamp_utc():
    """Host clock used by both the VNA scan points and the IDS readouts."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class _MethodNotFound(RuntimeError):
    """The device rejected this particular JSON-RPC method (-32601)."""


class IDS3010:
    """attocube JSON-RPC v2 over TCP, with one namespace per device."""

    def __init__(self, address, connection, reader):
        self.address = address
        self.connection = connection
        self.reader = reader
        self.request_id = 0
        self.namespace = "sen"

    def request(self, method):
        self.request_id += 1
        rpc_method = f"com.attocube.{self.namespace}.{method}"
        request = {
            "jsonrpc": "2.0",
            "api": 2,
            "id": self.request_id,
            "method": rpc_method,
        }
        if self.namespace == "sen":
            request["pid"] = "sen"
        try:
            self.connection.sendall(json.dumps(request).encode("ascii"))
            response = json.loads(self.reader.readline(65536))
            if response.get("id") != self.request_id:
                raise ValueError(f"unexpected RPC response {response}")
            if "error" in response:
                error = response["error"]
                if error.get("code") == -32601:
                    raise _MethodNotFound(f"IDS3010 {self.address}, {rpc_method}: {error}")
                raise ValueError(f"RPC error {error}")
            status, *values = response["result"]
            if status not in (0, "null"):
                raise ValueError(f"device status {status}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(f"IDS3010 {self.address}, {rpc_method}: {exc}") from exc
        return values

    @classmethod
    @contextmanager
    def measuring(cls, address):
        try:
            sock = socket.create_connection((address, 9090), timeout=5.0)
        except OSError as exc:
            raise ConnectionError(f"Cannot connect to IDS3010 at {address}:9090: {exc}") from exc
        with sock, sock.makefile("rb") as reader, ExitStack() as cleanup:
            device = cls(address, sock, reader)
            try:
                (mode,) = device.request("system.getCurrentMode")
            except _MethodNotFound:
                # Legacy firmware (e.g. 1.7.9) exposes com.attocube.ids.*.
                # Probe only with this read before issuing any start/stop command.
                device.namespace = "ids"
                (mode,) = device.request("system.getCurrentMode")
            if mode == "system idle":
                device.request("system.startMeasurement")
                cleanup.callback(device.request, "system.stopMeasurement")
                mode = "measurement starting"
            deadline = time.monotonic() + 180
            while mode in ("measurement starting", "measurement restarting"):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"IDS3010 {address} still in mode {mode!r}")
                time.sleep(0.5)
                (mode,) = device.request("system.getCurrentMode")
            if mode != "measurement running":
                raise RuntimeError(
                    f"IDS3010 {address} in mode {mode!r}, expected measurement running"
                )
            yield device

    def positions_pm(self):
        values = self.request("displacement.getAbsolutePositions")
        if len(values) != 3 or not all(
            type(v) in (float, int) and math.isfinite(v) for v in values
        ):
            raise ValueError(f"IDS3010 {self.address} returned invalid axis positions: {values}")
        return values


class InterferometerRecorder:
    def __init__(self, config: InterferometerConfig, simulated: bool):
        self.config = config
        self.simulated = simulated
        self.samples = 0
        self.error = None

    def check(self):
        """Propagate background read/write errors on the acquisition thread."""
        if self.error is not None:
            raise RuntimeError(f"Interferometer recording failed: {self.error}") from self.error

    @contextmanager
    def record(self, directory: Path, overwrite: bool):
        with ExitStack() as stack:
            fh = stack.enter_context(
                (directory / POSITION_FILE).open(
                    "w" if overwrite else "x", newline="", encoding="utf-8"
                )
            )
            writer = csv.writer(fh)
            header = []
            for disk in DISKS:
                header.append(f"{disk}_timestamp_utc")
                header.extend(f"{disk}_axis_{axis}_pm" for axis in (1, 2, 3))
            writer.writerow(header)
            fh.flush()

            devices = []
            if not self.simulated:
                for disk in DISKS:
                    address = self.config.disk_ip_addresses[disk]
                    devices.append(stack.enter_context(IDS3010.measuring(address)))

            def sample():
                row = []
                for index in range(len(DISKS)):
                    positions = (0, 0, 0) if self.simulated else devices[index].positions_pm()
                    row.extend((timestamp_utc(), *positions))
                writer.writerow(row)
                fh.flush()
                self.samples += 1

            stop = Event()
            interval = self.config.sample_interval_s

            def poll():
                try:
                    deadline = time.monotonic() + interval
                    while not stop.wait(max(0, deadline - time.monotonic())):
                        started = time.monotonic()
                        sample()
                        deadline = started + interval
                except Exception as exc:
                    self.error = exc

            sample()  # Require one complete set before moving the bead.
            worker = Thread(target=poll, name="IDS3010 sampler")
            try:
                worker.start()
                yield
            finally:
                stop.set()
                if worker.ident is not None:
                    worker.join()
            self.check()
            sample()  # Bracket the last VNA sweep, including for very short scans.
