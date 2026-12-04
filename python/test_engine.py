import json
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

import torch

from brain_engine import (
    BrainRuntime, TorchBrainModel, analyze_text, create_brain, extend_vocab,
    parameter_count, preference_self_test, train_model, validate_brain,
)


class BrainEngineSmokeTests(unittest.TestCase):
    def test_new_architectures_forward(self):
        for architecture in ("mlp", "transformer-v3", "transformer-v4"):
            with self.subTest(architecture=architecture):
                brain = create_brain(
                    architecture, [], embedding=8, hidden=16, context=4,
                    heads=2, blocks=1, mlp_layers=2,
                )
                extend_vocab(brain, Counter({"привет": 5, "ответ": 4, "модель": 3}))
                validate_brain(brain)
                model = TorchBrainModel(brain["model"], torch.device("cpu"))
                inputs = torch.tensor([[0, 0, 3, 5], [0, 3, 5, 6]], dtype=torch.long)
                logits = model(inputs)
                self.assertEqual(tuple(logits.shape), (2, len(brain["vocab"])))
                self.assertTrue(torch.isfinite(logits).all().item())
                # Preserve the legacy behavior for a fully padded input row.
                empty_logits = model(torch.zeros((1, 4), dtype=torch.long))
                self.assertTrue(torch.isfinite(empty_logits).all().item())
                self.assertLessEqual(parameter_count(brain["model"]), 3_000_000)

    def test_legacy_mlp_formats(self):
        for version in (1, 2):
            with self.subTest(version=version):
                brain = create_brain("mlp", [], embedding=8, hidden=16, context=4, mlp_layers=2)
                model_data = brain["model"]
                if version == 1:
                    for key in ("Wmid", "bmid"):
                        model_data.pop(key, None)
                        model_data["m"].pop(key, None)
                        model_data["vAdam"].pop(key, None)
                model_data.pop("architecture", None)
                model_data.pop("layerCount", None)
                model_data["version"] = version
                brain["formatVersion"] = version
                validate_brain(brain)
                runtime = BrainRuntime(brain, "cpu")
                self.assertEqual(runtime.model.architecture, "mlp-v1" if version == 1 else "mlp-v2")
                logits = runtime.logits([0, 0, 3, 4])
                self.assertEqual(logits.numel(), len(brain["vocab"]))

    def test_stream_reader_and_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "tiny.jsonl"
            with dataset.open("w", encoding="utf-8") as stream:
                for index in range(120):
                    row = {
                        "type": "qa",
                        "question": f"Вопрос номер {index}: что такое модель?",
                        "answer": f"Модель номер {index} учится отвечать на вопрос.",
                        "weight": 1.0,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            brain = create_brain("transformer-v4", [], embedding=8, hidden=16, context=6, heads=2, blocks=1)
            events = []
            output = root / "trained.json"
            autosave = root / "autosave.json"
            result = train_model(
                brain,
                [dataset],
                [],
                {
                    "mode": "manual",
                    "minutes": 1,
                    "batch_size": 8,
                    "max_examples": 128,
                    "eval_every": 50,
                    "learning_rate": 0.001,
                    "device": "cpu",
                    "loader_workers": 0,
                    "extend_vocab": True,
                    "output": str(output),
                    "autosave": str(autosave),
                },
                threading.Event(),
                events.append,
            )
            validate_brain(result)
            self.assertTrue(output.is_file())
            self.assertTrue(autosave.is_file())
            self.assertGreater(result["model"]["t"], 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["formatVersion"], 5)
            self.assertTrue(any(event.get("type") == "finished" for event in events))
            self.assertGreaterEqual(sum(event.get("type") == "progress" for event in events), 2)
            self.assertTrue(all(isinstance(result["model"][key], list) for key in ("embeddings", "Wout", "bout")))

    def test_analyzer_and_preferences(self):
        result = analyze_text("Бля, почему это вообще не работает? Ну да, прекрасно!")
        self.assertIn("не", result["negations"])
        self.assertIn("question", result["intents"])
        self.assertTrue(result["colloquial"])
        memory = preference_self_test()
        self.assertEqual(memory["passed"], memory["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
