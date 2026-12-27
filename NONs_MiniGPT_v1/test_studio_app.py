import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_test_root = tempfile.TemporaryDirectory()
os.environ["LOCALAPPDATA"] = _test_root.name

from PySide6.QtWidgets import QApplication

from studio_app import MainWindow


class MiniGPTStudioSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_main_window_builds_fishing_and_quality_memory_controls(self):
        window = MainWindow()
        try:
            self.assertTrue(window.fishing_check.isEnabled())
            self.assertEqual(window.fishing_patience_spin.value(), 3)
            self.assertFalse(window.like_button.isEnabled())
            self.assertFalse(window.dislike_button.isEnabled())
            self.assertIn("Quality Memory", window.quality_memory_status.text())
            self.assertTrue(window.load_brain_btn.isEnabled())
            self.assertFalse(window.check_brain_btn.isEnabled())
            self.assertFalse(window.brain_verified)
            self.assertIn("Файл не выбран", window.brain_file_label.text())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
