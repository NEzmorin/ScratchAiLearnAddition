from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dataset_preprocessor import apply_length_policy, prepare_dataset
from brain_engine import validation_record
from mini_gpt_engine import _record_examples
from non_mini_gpt import MiniGPTConfig, NonMiniGPT, expand_context


class DatasetPreprocessorTests(unittest.TestCase):
    def _write_jsonl(self, rows):
        folder = tempfile.TemporaryDirectory()
        path = Path(folder.name) / "sample.jsonl"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        self.addCleanup(folder.cleanup)
        return path

    def test_report_counts_duplicates_unknowns_and_long_records(self):
        record = {"type": "qa", "user": "alpha beta", "assistant": "gamma delta epsilon"}
        rows = [json.dumps(record), json.dumps(record),
                json.dumps({"type": "text", "text": "one two three four five six"})]
        path = self._write_jsonl(rows)
        vocab, report = prepare_dataset([path], vocab_limit=6, context_size=5)
        self.assertGreaterEqual(len(vocab), 6)
        self.assertEqual(report["records"], 3)
        self.assertEqual(report["duplicates"], 1)
        self.assertEqual(report["unique_records"], 2)
        self.assertEqual(report["over_context"], 2)
        self.assertGreater(report["unknown_ratio"], 0.0)
        self.assertEqual(report["context_size"], 5)

    def test_split_mode_breaks_long_text_into_context_sized_records(self):
        from brain_engine import record_tokens
        record = {"type": "text", "text": "one two three four five six seven"}
        parts = list(apply_length_policy(record, context_size=5, mode="split"))
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(len(record_tokens(part)) <= 5 for part in parts))
        self.assertEqual(" ".join(part["text"] for part in parts),
                         "one two three four five six seven")

    def test_drop_mode_removes_only_records_over_context(self):
        short = {"type": "text", "text": "short"}
        long = {"type": "text", "text": "one two three four five six"}
        self.assertEqual(list(apply_length_policy(short, 5, "drop")), [short])
        self.assertEqual(list(apply_length_policy(long, 5, "drop")), [])

    def test_split_mode_preserves_question_for_long_qa_answer(self):
        from brain_engine import record_tokens
        record = {"type": "qa", "user": "why now", "assistant": "one two three four five six"}
        parts = list(apply_length_policy(record, context_size=7, mode="split"))
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(part["user"] == "why now" for part in parts))
        self.assertTrue(all(len(record_tokens(part)) <= 7 for part in parts))

    def test_report_counts_empty_malformed_and_invalid_jsonl_lines(self):
        valid = json.dumps({"type": "text", "text": "hello world"})
        path = self._write_jsonl(["", "{broken json", json.dumps({"question": "missing answer"}), valid])
        _vocab, report = prepare_dataset([path], context_size=128)
        self.assertEqual(report["empty_lines"], 1)
        self.assertEqual(report["malformed_lines"], 1)
        self.assertEqual(report["invalid_lines"], 1)
        self.assertEqual(report["records"], 1)

    def test_tiny_all_validation_corpus_falls_back_to_train_without_validation(self):
        record = None
        for index in range(1000):
            candidate = {"type": "text", "text": f"tiny validation sample {index}"}
            if validation_record(candidate):
                record = candidate
                break
        self.assertIsNotNone(record)
        path = self._write_jsonl([json.dumps(record)])
        _vocab, report = prepare_dataset([path], context_size=128)
        self.assertTrue(report["fallback_all_train"])
        self.assertEqual(report["validation_records"], 0)
        self.assertEqual(report["train_records"], 1)

    def test_qa_question_prefix_is_kept_when_it_fits(self):
        record = {"type": "qa", "user": "alpha beta",
                  "assistant": "gamma delta epsilon zeta"}
        token_to_id = {
            "<pad>": 0, "<unk>": 1, "<eos>": 2, "<user>": 3,
            "<assistant>": 4, "alpha": 5, "beta": 6, "gamma": 7,
            "delta": 8, "epsilon": 9, "zeta": 10,
        }
        examples = list(_record_examples(record, token_to_id, context=6))
        self.assertEqual(len(examples), 5)  # four answer tokens plus EOS
        expected_prefix = [3, 5, 6, 4]
        for inputs, _target, _weight in examples:
            values = [value for value in inputs.tolist() if value != 0]
            self.assertEqual(values[:4], expected_prefix)

    def test_context_expansion_preserves_weights_and_resizes_positions(self):
        model = NonMiniGPT(MiniGPTConfig(
            vocab_size=16, context_size=64, embedding_size=16,
            heads=4, layers=1, ff_size=32,
        ))
        expanded = expand_context(model, 128)
        self.assertEqual(expanded.config.context_size, 128)
        self.assertEqual(tuple(expanded.position_embedding.weight.shape), (128, 16))
        original = model.state_dict()
        migrated = expanded.state_dict()
        for name, value in original.items():
            if name != "position_embedding.weight":
                self.assertTrue((value == migrated[name]).all().item(), name)

    def test_plain_text_uses_fixed_context_rows(self):
        record = {"type": "text", "text": "one two three four five"}
        token_to_id = {
            "<pad>": 0, "<unk>": 1, "<eos>": 2, "<user>": 3,
            "<assistant>": 4, "one": 5, "two": 6, "three": 7,
            "four": 8, "five": 9,
        }
        examples = list(_record_examples(record, token_to_id, context=3))
        self.assertEqual(len(examples), 6)  # five words plus EOS
        self.assertTrue(all(inputs.numel() == 3 for inputs, _target, _weight in examples))


if __name__ == "__main__":
    unittest.main()
