from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path

from dataset import SPECIAL_TOKENS, build_vocab, iter_batches, iter_records, normalize_item, tokenize
from model import BrainMLP
import torch


class DatasetTests(unittest.TestCase):
    def test_tokenizer_special_tokens(self):
        self.assertEqual(tokenize("<USER> Привет, мир!"),
                         ["<user>","привет",",","мир","!"])

    def test_den4ik_relevance_zero_is_skipped(self):
        self.assertIsNone(normalize_item({"question":"q","answer":"bad","relevance":0}))
        self.assertEqual(normalize_item({"question":"q","answer":"a","relevance":1})["type"],"qa")

    def test_aliases_and_text(self):
        self.assertEqual(normalize_item({"вопрос":"Привет","ответ":"Здравствуй"})["type"],"qa")
        self.assertEqual(normalize_item({"joke":"Шутка"})["type"],"text")

    def test_pretty_json_database_records_wrapper(self):
        payload = {
            "name": "Russian sample",
            "records": [
                {"type": "text", "text": "Пример текста.", "weight": 1},
                {"type": "qa", "user": "Привет?", "assistant": "Здравствуйте!", "weight": 1},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "database.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            records = list(iter_records(path))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["type"], "text")
        self.assertEqual(records[1]["type"], "qa")
        self.assertEqual(records[1]["user"], "Привет?")

    def test_json_array_database(self):
        payload = [
            {"question": "Вопрос?", "answer": "Ответ."},
            {"text": "Обычный текст."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "array.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            records = list(iter_records(path))
        self.assertEqual([record["type"] for record in records], ["qa", "text"])

    def test_jsonl_stream_vocab_and_batches(self):
        rows=[{"question":"Как дела?","answer":"Хорошо!","relevance":1},
              {"text":"Пример текста."},
              {"question":"Что?","answer":"Неверно","relevance":0}]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"tiny.jsonl"
            p.write_text("\\n".join(json.dumps(x,ensure_ascii=False) for x in rows),encoding="utf-8")
            self.assertEqual(len(list(iter_records(p))),2)
            vocab,count=build_vocab([p],max_vocab=64)
            self.assertEqual(vocab[:5],list(SPECIAL_TOKENS))
            batches=list(iter_batches([p],vocab,12,4,shuffle_buffer=1))
            self.assertTrue(batches)
            self.assertEqual(len(batches[0]),3)

    def test_model_forward(self):
        model=BrainMLP(32,12,48,128)
        output=model(torch.zeros((3,12),dtype=torch.long))
        self.assertEqual(tuple(output.shape),(3,32))


if __name__=="__main__":
    unittest.main()
