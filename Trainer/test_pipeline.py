"""Small regression tests for the streaming reader and Brain-compatible model."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from main import _export_brain, _load_brain_json, _load_brain_weights

from dataset import (
    SPECIAL_TOKENS,
    build_vocab,
    iter_batches,
    iter_records,
    normalize_item,
    tokenize,
)
from model import BrainMLP


class DatasetTests(unittest.TestCase):
    def test_tokenizer_keeps_special_tokens_and_punctuation(self):
        self.assertEqual(
            tokenize("<USER> Привет, мир!"),
            ["<user>", "привет", ",", "мир", "!"],
        )

    def test_huggingface_question_answer_and_relevance(self):
        good = normalize_item({
            "question": "Привет?", "answer": "Здравствуй!",
            "relevance": 1,
        })
        bad = normalize_item({
            "question": "Привет?", "answer": "Совсем другое",
            "relevance": 0,
        })
        self.assertEqual(good["type"], "qa")
        self.assertIsNone(bad)

    def test_streaming_jsonl_vocab_and_batches(self):
        rows = [
            {"question": "Как дела?", "answer": "Хорошо!", "relevance": 1},
            {"text": "Это тестовая фраза."},
            {"question": "Что это?", "answer": "Это пример.", "relevance": 0},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tiny.jsonl"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                encoding="utf-8",
            )
            records = list(iter_records(path))
            self.assertEqual(len(records), 2)
            vocab = build_vocab(path, max_vocab=64)
            self.assertEqual(vocab[:5], list(SPECIAL_TOKENS))
            batches = list(iter_batches(path, vocab, 12, 4, shuffle_buffer=1))
            self.assertTrue(batches)
            self.assertTrue(all(len(x) == len(y) for x, y in batches))

    def test_brain_json_export_import_roundtrip(self):
        vocab = list(SPECIAL_TOKENS) + ["привет", "мир"]
        model = BrainMLP(vocab_size=len(vocab), context_size=12,
                         embedding_size=8, hidden_size=16)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        x = torch.zeros((2, 12), dtype=torch.long)
        y = torch.tensor([5, 6], dtype=torch.long)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "brain.json"
            _export_brain(path, model, optimizer, vocab, 1, float(loss), 0.002)
            brain = _load_brain_json(path)
            restored = BrainMLP(len(vocab), 12, 8, 16)
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.002)
            _load_brain_weights(brain, restored, restored_optimizer, torch.device("cpu"))

            for original, imported in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(original, imported))
            self.assertEqual(brain["format"], "ScratchAiLearnAddition.Brain")
            self.assertEqual(brain["formatVersion"], 1)
            self.assertEqual(brain["model"]["t"], 1)

    def test_model_output_shape_matches_brain_logits(self):
        model = BrainMLP(vocab_size=32, context_size=12,
                         embedding_size=48, hidden_size=128)
        logits = model(torch.zeros((3, 12), dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (3, 32))


if __name__ == "__main__":
    unittest.main()
