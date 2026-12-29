import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_TEMP = tempfile.TemporaryDirectory(prefix="nons-studio-test-")
os.environ["LOCALAPPDATA"] = _TEMP.name

from PySide6.QtWidgets import QApplication
from studio_app import MainWindow


class StudioAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_window_builds_four_tabs_and_empty_time_ring(self):
        window = MainWindow()
        self.assertEqual(window.tabs.count(), 4)
        self.assertEqual(window.time_percent.text(), "0% времени")
        self.assertIn("Готов к запуску", window.time_status.text())
        self.assertEqual(window.ring.percent, 0.0)
        self.assertFalse(window.ring.grab().isNull())
        window.loss_chart.set_series([1.2, 0.8, 0.5], [1.3, 0.9, 0.7])
        window.loss_chart.resize(480, 160)
        self.assertFalse(window.loss_chart.grab().isNull())
        window.close()


if __name__ == "__main__":
    unittest.main()
