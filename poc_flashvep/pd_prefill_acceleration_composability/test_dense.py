import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from .dense import check_ports, launch_path
from .nvlink import delta, snapshot


class LaunchTests(unittest.TestCase):
    def test_venv_bin_precedes_ambient_path(self):
        with tempfile.TemporaryDirectory() as prefix, patch.dict(os.environ, {"PATH": "/usr/bin"}):
            python = Path(prefix) / "bin" / "python"
            self.assertEqual(launch_path(python).split(os.pathsep), [str(python.parent), "/usr/bin"])

    def test_port_check_rejects_active_listener(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with self.assertRaises(OSError):
                check_ports([port])
        check_ports([port])

    def test_link_payload_counter_delta(self):
        prefix = "GPU 2: NVIDIA H100 80GB HBM3 (UUID: GPU-aa)\n"
        before = prefix + " Link 0: Data Tx: 100 KiB\n Link 0: Data Rx: 101 KiB\n"
        after = prefix + " Link 0: Data Tx: 250 KiB\n Link 0: Data Rx: 102 KiB\n"
        with patch("subprocess.check_output", side_effect=(before, after)):
            initial, final = snapshot(["GPU-aa"]), snapshot(["GPU-aa"])
        self.assertEqual(delta(initial, final), {"GPU-aa": {"tx_kib": 150, "rx_kib": 1}})
        self.assertIsNone(delta(final, initial))


if __name__ == "__main__":
    unittest.main()
