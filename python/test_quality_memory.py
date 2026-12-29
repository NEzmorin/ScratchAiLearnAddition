import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NONs_MiniGPT_v1"))

from quality_memory import QualityMemory


class QualityMemoryTests(unittest.TestCase):
    def test_feedback_persists_across_instances(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "memory.sqlite3"
            memory = QualityMemory(path)
            row_id = memory.add_feedback(
                "Что такое Солнце?", "Солнце — звезда.", 1,
                checkpoint="BEST.pt",
                generation_settings={"top_p": 0.9},
            )
            memory.add_feedback(
                "Кто такой Пушкин?", "Не знаю.", -1,
                checkpoint="LAST.pt",
            )

            reopened = QualityMemory(path)
            self.assertEqual(reopened.count(), 2)
            rows = reopened.recent(10)
            self.assertEqual(rows[1]["id"], row_id)
            self.assertEqual(rows[1]["rating"], 1)
            self.assertEqual(rows[1]["checkpoint"], "BEST.pt")
            self.assertEqual(json.loads(rows[1]["generation_settings"]), {"top_p": 0.9})
            self.assertEqual(rows[0]["rating"], -1)

    def test_rejects_empty_content_and_invalid_rating(self):
        with tempfile.TemporaryDirectory() as temp:
            memory = QualityMemory(Path(temp) / "memory.sqlite3")
            with self.assertRaises(ValueError):
                memory.add_feedback("", "ответ", 1)
            with self.assertRaises(ValueError):
                memory.add_feedback("вопрос", "ответ", 0)
            self.assertEqual(memory.count(), 0)


if __name__ == "__main__":
    unittest.main()
