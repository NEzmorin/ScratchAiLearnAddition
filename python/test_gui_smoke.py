import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_TEMP_ROOT = tempfile.TemporaryDirectory(prefix="brainlab-gui-test-")
os.environ["APPDATA"] = _TEMP_ROOT.name

from PySide6.QtWidgets import QApplication

from brain_engine import create_brain
from console_app import MainWindow


class DesktopGuiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_window_builds_and_refreshes(self):
        window = MainWindow()
        self.assertEqual(window.tabs.count(), 7)
        self.assertIn("BRAIN LAB", window.windowTitle())
        brain = create_brain("transformer-v4", [], embedding=8, hidden=16, context=4, heads=2, blocks=1)
        window.brain = brain
        window._rebuild_runtime()
        window._refresh_all()
        self.assertIn("READY", window.status_label.text())
        self.assertIn("transformer-mh-v1", window.model_info.text())
        window.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
