"""A crashed backend must retain its actual diagnostic, not just empty EOF."""

from io import BytesIO
from types import SimpleNamespace
import os
import threading
import unittest
from src.julia_physics import _Worker


class WorkerDiagnosticsTests(unittest.TestCase):
    def test_backend_eof_reports_exit_status_and_stderr(self):
        worker = _Worker.__new__(_Worker)
        worker.pid = os.getpid()
        worker.lock = threading.Lock()
        worker.errors = BytesIO(b"compiler or device failure\n")
        worker.process = SimpleNamespace(
            stdin=BytesIO(), stdout=BytesIO(), poll=lambda: -11
        )
        with self.assertRaisesRegex(RuntimeError, "exit code -11") as error:
            worker.request("backend", {})
        self.assertIn("compiler or device failure", str(error.exception))


if __name__ == "__main__":
    unittest.main()
