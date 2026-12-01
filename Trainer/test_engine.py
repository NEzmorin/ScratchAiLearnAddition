from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

import torch

from engine import export_brain, load_brain, _import_weights, train
from model import BrainMLP


class BrainInteropTests(unittest.TestCase):
    def test_brain_v1_export_import_roundtrip(self):
        vocab = ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>", "привет", "мир"]
        model = BrainMLP(len(vocab), 12, 8, 16)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        x = torch.zeros((2, 12), dtype=torch.long)
        y = torch.tensor([5, 6], dtype=torch.long)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.json"
            export_brain(path, model, optimizer, vocab, 1, float(loss), 0.001)
            brain = load_brain(path)
            restored = BrainMLP(len(vocab), 12, 8, 16)
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.001)
            _import_weights(brain, restored, restored_optimizer)
            for original, actual in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(original, actual))
            self.assertEqual(brain["format"], "ScratchAiLearnAddition.Brain")
            self.assertEqual(brain["model"]["t"], 1)

    def test_one_step_cpu_smoke_and_checkpoint_export(self):
        rows = [
            {"question": "Привет", "answer": "Здравствуй", "relevance": 1},
            {"question": "Как дела", "answer": "Хорошо", "relevance": 1},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "tiny.jsonl"
            data.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                encoding="utf-8",
            )
            events = []
            config = {
                "data_paths": [str(data)], "output_dir": str(root / "out"),
                "epochs": 1, "batch_size": 2, "learning_rate": 0.001,
                "vocab_limit": 64, "context": 12, "embedding": 8, "hidden": 16,
                "max_steps": 1, "max_records": 0, "shuffle_buffer": 4,
                "log_every": 1, "save_every_steps": 1, "seed": 42,
                "require_cuda": False, "import_brain": "", "resume_path": "",
            }
            train(config, events.append, threading.Event(), threading.Event())
            self.assertTrue((root / "out" / "latest.pt").is_file())
            exported = load_brain(root / "out" / "nons-brain-trained.json")
            self.assertEqual(exported["formatVersion"], 1)
            self.assertTrue(any(event["type"] == "finished" for event in events))


if __name__ == "__main__":
    unittest.main()
