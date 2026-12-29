import json
import tempfile
import threading
import unittest
from unittest.mock import patch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NONs_MiniGPT_v1"))

import torch

from brain_engine import validation_record
from mini_gpt_engine import (
    _build_vocab, _dataset_fingerprint, load_checkpoint, train_minigpt,
    generate_reply, needs_clarification,
)
from non_mini_gpt import MiniGPTConfig, NonMiniGPT


class MiniGPTEngineTests(unittest.TestCase):
    def test_generation_confidence_is_returned_as_bounded_score(self):
        model = NonMiniGPT(MiniGPTConfig(
            vocab_size=32, context_size=8, embedding_size=8,
            heads=2, layers=1, ff_size=16,
        ))
        prompt = torch.tensor([[3, 4]], dtype=torch.long)
        output, confidence = model.generate(
            prompt, max_new_tokens=3, top_k=8, return_confidence=True
        )
        self.assertEqual(output.shape[0], 1)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_smart_generation_ranks_multiple_candidates(self):
        class FakeConfig:
            context_size = 8

        class FakeModel:
            config = FakeConfig()

            def __init__(self):
                self.calls = 0
                self.confidences = iter([0.3, 0.7, 0.5])

            def generate(self, input_ids, **_kwargs):
                self.calls += 1
                suffix = torch.tensor([[5, 2]], dtype=torch.long, device=input_ids.device)
                return torch.cat((input_ids, suffix), dim=1), next(self.confidences)

        fake_model = FakeModel()
        payload = {"vocab": ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>", "привет"]}
        with patch("mini_gpt_engine.load_checkpoint", return_value=(fake_model, payload)):
            answer, _model, result = generate_reply(
                "unused.pt", "привет", candidate_count=3
            )
        self.assertEqual(fake_model.calls, 3)
        self.assertEqual(answer, "привет")
        self.assertTrue(result["_smart_generation"]["enabled"])
        self.assertEqual(result["_smart_generation"]["selected_candidate"], 2)
        self.assertEqual(len(result["_smart_generation"]["candidates"]), 3)

    def test_clarification_detector_only_flags_obviously_contextual_prompts(self):
        self.assertTrue(needs_clarification("Что это?"))
        self.assertTrue(needs_clarification("Сделай это"))
        self.assertTrue(needs_clarification("А почему?"))
        self.assertFalse(needs_clarification("Что такое трансформер?"))
        self.assertFalse(needs_clarification("Привет!"))

    def _dataset(self, root: Path, count: int = 24) -> Path:
        path = root / "tiny.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for index in range(count):
                stream.write(json.dumps({
                    "type": "qa",
                    "user": f"вопрос номер {index}",
                    "assistant": f"ответ номер {index} готов",
                    "relevance": 1,
                }, ensure_ascii=False) + "\n")
        return path

    def test_vocab_has_reserved_tokens_and_small_split_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._dataset(Path(temp), 1)
            vocab, stats = _build_vocab([path], 128)
            self.assertEqual(vocab[:5], ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>"])
            self.assertGreaterEqual(len(vocab), 6)
            if validation_record({"type": "qa", "user": "вопрос номер 0",
                                   "assistant": "ответ номер 0 готов", "weight": 1.0}):
                self.assertTrue(stats["fallback_all_train"])

    def test_dataset_fingerprint_changes_with_content(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._dataset(Path(temp), 2)
            before = _dataset_fingerprint([path], 64, 12000)
            with path.open("a", encoding="utf-8") as stream:
                stream.write('{"type":"text","text":"дополнительная запись"}\n')
            after = _dataset_fingerprint([path], 64, 12000)
            self.assertNotEqual(before, after)

    def test_finetune_on_new_dataset_from_best_keeps_checkpoint_vocab(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "source").mkdir()
            source_dataset = self._dataset(root / "source", 30)
            output = root / "models"
            base_settings = {
                "context_size": 8, "vocab_size": 128, "batch_size": 4,
                "minutes": 1, "epochs": 1, "max_examples": 12,
                "learning_rate": 0.001, "device": "cpu", "mixed_precision": False,
            }
            train_minigpt(source_dataset, output, base_settings,
                          stop_event=threading.Event(), emit=lambda _event: None)
            last_path = output / "LAST.pt"
            self.assertTrue(last_path.is_file())
            best_path = output / "BEST.pt"
            best_path.write_bytes(last_path.read_bytes())
            _source_model, source_payload = load_checkpoint(best_path, torch.device("cpu"))

            new_dataset = root / "new.jsonl"
            with new_dataset.open("w", encoding="utf-8") as stream:
                for index in range(30):
                    stream.write(json.dumps({
                        "type": "qa",
                        "user": f"новый запрос {index}",
                        "assistant": f"новый материал {index} для изучения",
                    }, ensure_ascii=False) + "\n")

            fine_tune_settings = dict(base_settings, checkpoint_path=str(best_path))
            result = train_minigpt(
                new_dataset, output, fine_tune_settings,
                stop_event=threading.Event(), emit=lambda _event: None, resume=True,
            )
            _model, tuned_payload = load_checkpoint(last_path, torch.device("cpu"))
            self.assertEqual(tuned_payload["vocab"], source_payload["vocab"])
            self.assertEqual(tuned_payload["state"]["epoch"], 1)
            self.assertEqual(tuned_payload["state"]["finetuned_from"], "BEST.pt")
            self.assertIn(result["status"], {"completed", "example_limit", "time_limit"})

    def test_fishing_stops_after_validation_plateau(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = self._dataset(root, 60)
            output = root / "models"
            settings = {
                "context_size": 8, "vocab_size": 128, "batch_size": 4,
                "minutes": 1, "epochs": 5, "max_examples": 0,
                "learning_rate": 0.001, "device": "cpu", "mixed_precision": False,
                "fishing_enabled": True, "fishing_patience": 1,
                "fishing_min_delta": 0.001,
            }
            with patch("mini_gpt_engine._evaluate", return_value=(0.5, 1)), \
                 patch("mini_gpt_engine._evaluate_generation_quality",
                       side_effect=[
                           {"score": 50.0, "reference_f1": 40.0,
                            "repeat_rate": 5.0, "empty_rate": 0.0, "samples": 4},
                           {"score": 48.0, "reference_f1": 37.0,
                            "repeat_rate": 7.0, "empty_rate": 0.0, "samples": 4},
                       ]):
                result = train_minigpt(
                    dataset, output, settings,
                    stop_event=threading.Event(), emit=lambda _event: None,
                )
            self.assertEqual(result["status"], "fishing_quality_degradation")
            self.assertTrue((output / "LAST.pt").is_file())
            self.assertTrue((output / "BEST.pt").is_file())
            _model, payload = load_checkpoint(output / "LAST.pt", torch.device("cpu"))
            self.assertEqual(payload["state"]["fishing_bad_checks"], 1)
            self.assertEqual(payload["state"]["fishing_metric_version"], 1)
            self.assertEqual(payload["state"]["fishing_best_quality"], 50.0)

    def test_training_exception_writes_finite_emergency_last(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = self._dataset(root, 24)
            output = root / "models"
            with patch("mini_gpt_engine.NonMiniGPT.forward_last",
                       side_effect=RuntimeError("simulated batch failure")):
                with self.assertRaisesRegex(RuntimeError, "simulated batch failure"):
                    train_minigpt(
                        dataset, output,
                        {"context_size": 8, "vocab_size": 128, "batch_size": 4,
                         "minutes": 1, "epochs": 1, "max_examples": 8,
                         "learning_rate": 0.001, "device": "cpu", "mixed_precision": False},
                        stop_event=threading.Event(), emit=lambda _event: None,
                    )
            self.assertTrue((output / "LAST.pt").is_file())
            model, payload = load_checkpoint(output / "LAST.pt", torch.device("cpu"))
            self.assertGreater(model.parameter_count(), 0)
            self.assertEqual(payload["state"]["epoch"], 0)

    def test_cpu_training_writes_loadable_atomic_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = self._dataset(root, 30)
            output = root / "models"
            output.mkdir()
            (output / "BEST.pt").write_bytes(b"old-best-checkpoint")
            (output / "LAST.pt").write_bytes(b"old-last-checkpoint")
            result = train_minigpt(
                dataset, output,
                {"context_size": 8, "vocab_size": 128, "batch_size": 4,
                 "minutes": 1, "epochs": 1, "max_examples": 12,
                 "learning_rate": 0.001, "device": "cpu", "mixed_precision": False},
                stop_event=threading.Event(), emit=lambda _event: None,
            )
            self.assertTrue((output / "LAST.pt").is_file())
            self.assertTrue(list(output.glob("BEST.previous.*.pt")))
            self.assertTrue(list(output.glob("LAST.previous.*.pt")))
            self.assertIn(result["status"], {"completed", "example_limit", "time_limit"})
            model, payload = load_checkpoint(output / "LAST.pt", torch.device("cpu"))
            self.assertGreater(model.parameter_count(), 0)
            self.assertEqual(payload["format"], "NON'S MiniGPT")
            self.assertTrue(torch.isfinite(next(model.parameters())).all().item())


if __name__ == "__main__":
    unittest.main()
