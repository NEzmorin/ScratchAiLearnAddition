import json
import tempfile
import threading
import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from brain_engine import (
    BrainRuntime, ExampleStream, TorchBrainModel, analyze_text, create_brain, extend_vocab,
    parameter_count, preference_self_test, scan_dataset, train_model, validate_brain,
    score_answer, tokenize, normalize_record, record_tokens, iter_records,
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

    def test_transformer_sdpa_matches_manual_attention(self):
        for architecture in ("transformer-v3", "transformer-v4"):
            with self.subTest(architecture=architecture):
                brain = create_brain(
                    architecture, [], embedding=8, hidden=16, context=4,
                    heads=2, blocks=2,
                )
                extend_vocab(brain, Counter({"привет": 5, "ответ": 4, "модель": 3}))
                model = TorchBrainModel(brain["model"], torch.device("cpu"))
                inputs = torch.tensor(
                    [[0, 0, 3, 5], [0, 3, 5, 6], [0, 0, 0, 0]],
                    dtype=torch.long,
                )
                actual = model(inputs)
                p = model.params
                batch, context = inputs.shape
                x = F.embedding(inputs, p["embeddings"])
                x = x + p["positionEmbeddings"].unsqueeze(0)
                active = inputs.ne(0)
                active[:, -1] |= ~active.any(dim=1)
                query = x[:, -1, :]

                if architecture == "transformer-v3":
                    q = query @ p["Wq"]
                    k = x @ p["Wk"]
                    v = x @ p["Wv"]
                    scores = torch.einsum("be,bce->bc", q, k) / (model.embedding ** 0.5)
                    scores = scores.masked_fill(~active, torch.finfo(scores.dtype).min)
                    attention = torch.softmax(scores, dim=-1)
                    context_vector = torch.einsum("bc,bce->be", attention, v)
                    hidden = torch.tanh(query + context_vector @ p["Wo"])
                    ff1 = torch.tanh(hidden @ p["Wff1"] + p["bff1"])
                    ff2 = ff1 @ p["Wff2"] + p["bff2"]
                    expected = torch.tanh(hidden + ff2) @ p["Wout"] + p["bout"]
                else:
                    head_dim = model.head_dim
                    for layer in range(model.layers):
                        suffix = str(layer)
                        q = (query @ p["Wq" + suffix]).view(batch, model.heads, head_dim)
                        k = (x @ p["Wk" + suffix]).view(batch, context, model.heads, head_dim).permute(0, 2, 1, 3)
                        v = (x @ p["Wv" + suffix]).view(batch, context, model.heads, head_dim).permute(0, 2, 1, 3)
                        scores = torch.einsum("bhd,bhcd->bhc", q, k) / (head_dim ** 0.5)
                        scores = scores.masked_fill(~active.unsqueeze(1), torch.finfo(scores.dtype).min)
                        attention = torch.softmax(scores, dim=-1)
                        context_vector = torch.einsum("bhc,bhcd->bhd", attention, v).reshape(batch, model.embedding)
                        hidden = torch.tanh(query + context_vector @ p["Wo" + suffix])
                        ff1 = torch.tanh(hidden @ p["Wff1_" + suffix] + p["bff1_" + suffix])
                        ff2 = ff1 @ p["Wff2_" + suffix] + p["bff2_" + suffix]
                        query = torch.tanh(hidden + ff2)
                    expected = query @ p["Wout"] + p["bout"]

                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                model.zero_grad(set_to_none=True)
                actual.square().mean().backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_stream_shuffle_changes_each_epoch_without_losing_examples(self):
        records = [
            {"type": "qa", "user": f"вопрос номер {index}", "assistant": f"ответ номер {index}"}
            for index in range(200)
        ]
        vocab = ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>",
                 "вопрос", "номер", "ответ", *[str(index) for index in range(200)]]
        stream = ExampleStream([], records, vocab, context=4, shuffle_buffer=4096)
        first = list(stream)
        second = list(stream)
        self.assertEqual(len(first), len(second))
        self.assertEqual(
            Counter((tuple(row), target, weight) for row, target, weight in first),
            Counter((tuple(row), target, weight) for row, target, weight in second),
        )
        self.assertNotEqual(
            [(tuple(row), target) for row, target, _ in first],
            [(tuple(row), target) for row, target, _ in second],
        )

    def test_chunk_shuffle_sampler_preserves_examples_and_changes_order(self):
        from brain_engine import ChunkShuffleSampler
        dataset = list(range(12000))
        sampler = ChunkShuffleSampler(dataset, chunk_size=2048)
        first = list(sampler)
        second = list(sampler)
        self.assertEqual(len(first), len(dataset))
        self.assertEqual(set(first), set(dataset))
        self.assertEqual(set(second), set(dataset))
        self.assertNotEqual(first, second)

    def test_disk_cache_build_and_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "cache-test.jsonl"
            records = [
                {"type": "qa", "user": f"вопрос номер {index}", "assistant": f"ответ номер {index}"}
                for index in range(100)
            ]
            with dataset.open("w", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            brain = create_brain("transformer-v4", [], embedding=8, hidden=16, context=4, heads=2, blocks=1)
            stats, _ = scan_dataset([dataset], [], brain)
            extend_vocab(brain, stats["token_counts"])
            from brain_engine import build_cached_dataset
            cache_root = root / "cache"
            messages = []
            first = build_cached_dataset([dataset], [], brain["vocab"], 4, stats["train_examples"],
                                          cache_root, messages.append)
            first_rows = [(first[i][0].clone(), first[i][1].clone(), first[i][2].clone())
                          for i in range(min(10, len(first)))]
            self.assertEqual(len(first), stats["train_examples"])
            self.assertTrue(any("Кэш готов" in message for message in messages))
            second_messages = []
            second = build_cached_dataset([dataset], [], brain["vocab"], 4, stats["train_examples"],
                                           cache_root, second_messages.append)
            self.assertEqual(len(second), len(first))
            self.assertTrue(any("Кэш датасета найден" in message for message in second_messages))
            from torch.utils.data import DataLoader
            spawned_loader = DataLoader(second, batch_size=8, num_workers=2,
                                         multiprocessing_context="spawn")
            spawned_batch = next(iter(spawned_loader))
            self.assertEqual(tuple(spawned_batch[0].shape), (8, 4))
            self.assertEqual(tuple(spawned_batch[1].shape), (8,))
            for index, expected in enumerate(first_rows):
                actual = second[index]
                torch.testing.assert_close(actual[0], expected[0])
                torch.testing.assert_close(actual[1], expected[1])
                torch.testing.assert_close(actual[2], expected[2])

    def test_validation_samples_map_after_vocab_extension(self):
        records = [
            {
                "type": "qa",
                "user": f"вопрос номер {index} про кварцит",
                "assistant": f"ответ о кварците номер {index}",
            }
            for index in range(300)
        ]
        brain = create_brain("transformer-v4", [], embedding=8, hidden=16, context=4, heads=2, blocks=1)
        stats, validation_sample = scan_dataset([], records, brain)
        self.assertGreater(stats["validation_examples"], 0)
        self.assertTrue(any("кварцит" in row or target == "кварцит" for row, target, _ in validation_sample))
        added = extend_vocab(brain, stats["token_counts"])
        self.assertGreater(added, 0)
        token_to_id = {token: index for index, token in enumerate(brain["vocab"])}
        self.assertGreater(token_to_id.get("кварцит", 1), 1)
        mapped = [
            ([token_to_id.get(token, 1) for token in row], token_to_id.get(target, 1), weight)
            for row, target, weight in validation_sample
        ]
        self.assertTrue(any(token_to_id["кварцит"] in row for row, _, _ in mapped))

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
            self.assertEqual(output.read_bytes(), autosave.read_bytes())
            self.assertGreater(result["model"]["t"], 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["formatVersion"], 5)
            self.assertTrue(any(event.get("type") == "finished" for event in events))
            self.assertGreaterEqual(sum(event.get("type") == "progress" for event in events), 2)
            self.assertTrue(all(isinstance(result["model"][key], list) for key in ("embeddings", "Wout", "bout")))

    def test_eval_respects_repeated_words_and_order(self):
        repeated = score_answer("кот", "кот кот кот")
        reversed_words = score_answer("синий большой дом", "дом большой синий")
        self.assertLess(repeated["score"], 0.55)
        self.assertLess(reversed_words["score"], 1.0)
        self.assertFalse(repeated["pass"])

    def test_literal_special_markers_are_not_control_tokens(self):
        record = normalize_record({
            "type": "qa",
            "user": "Покажи строку <assistant> и <user>",
            "assistant": "Это обычный текст.",
        })
        tokens = record_tokens(record)
        self.assertEqual(tokens.count("<assistant>"), 1)
        self.assertEqual(tokens.count("<user>"), 1)
        self.assertNotIn("<assistant>", tokenize("буквально <assistant>"))
        self.assertNotIn("<user>", tokenize("буквально <user>"))

    def test_string_false_relevance_is_filtered(self):
        self.assertIsNone(normalize_record({
            "type": "qa", "user": "вопрос", "assistant": "ответ", "relevance": "false"
        }))
        self.assertIsNone(normalize_record({
            "type": "qa", "user": "вопрос", "assistant": "ответ", "relevance": False
        }))

    def test_brain_validation_rejects_non_finite_weights(self):
        brain = create_brain("transformer-v4", [], embedding=8, hidden=16, context=4, heads=2, blocks=1)
        brain["model"]["embeddings"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "не конечное"):
            validate_brain(brain)

    def test_ambiguous_csv_rows_are_not_silently_relabelled_as_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ambiguous.csv"
            path.write_text("left,right\\na short field,a much longer field\\n", encoding="utf-8")
            self.assertEqual(list(iter_records(path)), [])

    def test_preparation_failure_keeps_original_brain_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "prep-failure.jsonl"
            with dataset.open("w", encoding="utf-8") as stream:
                for index in range(120):
                    stream.write(json.dumps({
                        "type": "qa", "user": f"вопрос {index}", "assistant": f"ответ {index}"
                    }, ensure_ascii=False) + "\\n")
            brain = create_brain("transformer-v4", [], embedding=8, hidden=16, context=4, heads=2, blocks=1)
            with patch("brain_engine.build_cached_dataset", side_effect=RuntimeError("simulated cache failure")):
                with self.assertRaisesRegex(RuntimeError, "simulated cache failure"):
                    train_model(
                        brain, [dataset], [], {"mode": "manual", "device": "cpu", "extend_vocab": True,
                        "output": str(root / "out.json")}, threading.Event(), lambda event: None,
                    )
            self.assertIsInstance(brain["model"]["embeddings"], list)
            self.assertIsInstance(brain["model"]["Wout"], list)

    def test_analyzer_and_preferences(self):
        result = analyze_text("Бля, почему это вообще не работает? Ну да, прекрасно!")
        self.assertIn("не", result["negations"])
        self.assertIn("question", result["intents"])
        self.assertTrue(result["colloquial"])
        memory = preference_self_test()
        self.assertEqual(memory["passed"], memory["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
