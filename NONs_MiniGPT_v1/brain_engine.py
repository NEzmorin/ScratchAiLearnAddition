#!/usr/bin/env python3
"""Shared Brain Lab engine: Brain v1-v5, streaming datasets, PyTorch training and decoding."""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, Sampler, TensorDataset, get_worker_info

try:
    import ijson
except ImportError:
    ijson = None

FORMAT = "ScratchAiLearnAddition.Brain"
SPECIAL = ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>"]
MAX_VOCAB = 12000
MAX_PARAMS = 3_000_000
SUPPORTED = {".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt"}
TOKEN_RE = re.compile(r"<user>|<assistant>|[a-zа-яё0-9]+|[^\s\w]|_", re.IGNORECASE | re.UNICODE)
TEXT_HEADERS = {"text", "sentence", "content", "body", "joke", "jokes", "joke_text", "text_ru", "anecdote", "anekdot", "story", "quote", "текст", "анекдот", "шутка", "шутки", "содержание"}
QUESTION_HEADERS = {"q", "question", "user", "prompt", "input", "instruction", "вопрос"}
ANSWER_HEADERS = {"a", "answer", "assistant", "response", "output", "completion", "ответ"}


def tokenize(text: Any) -> list[str]:
    # Literal special-token spellings in user data must never become control tokens.
    raw = str(text or "").lower()
    raw = re.sub(r"<(pad|unk|eos|user|assistant)>", lambda match: "‹" + match.group(1) + "›", raw)
    return TOKEN_RE.findall(raw)


def detokenize(tokens: Iterable[str]) -> str:
    out = ""
    no_space_before = set(".,!?;:%)]}»…")
    no_space_after = set("([{«")
    for token in tokens:
        if not token:
            continue
        if not out:
            out = token
        elif token[0] in no_space_before or out[-1] in no_space_after:
            out += token
        else:
            out += " " + token
    return out.strip()


def dialogue_weight(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(number) or number <= 0:
        return 1.0
    return max(0.25, min(5.0, number))


def normalize_record(item: Any) -> Optional[dict[str, Any]]:
    if isinstance(item, str):
        item = {"type": "text", "text": item}
    if not isinstance(item, dict):
        return None
    relevance = item.get("relevance", item.get("is_relevant", item.get("relevant")))
    if relevance is not None and not (isinstance(relevance, str) and not relevance.strip()):
        try:
            numeric_relevance = float(relevance)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(numeric_relevance) or numeric_relevance <= 0:
            return None

    raw_type = str(item.get("type", item.get("kind", "")) or "").strip().lower()
    category = str(item.get("category", raw_type) or "").strip().lower()
    weight = dialogue_weight(item.get("weight", item.get("priority", item.get("importance", 1))))
    text = item.get("text") if isinstance(item.get("text"), str) else item.get("sentence")
    text = text.strip() if isinstance(text, str) else ""
    has_pair = any(item.get(k) for k in ("user", "prompt", "input", "q", "question"))
    if (raw_type in {"text", "sentence", "fact", "plain"} or (text and not has_pair)) and text:
        return {"type": "text", "text": text[:10000], "weight": weight, "category": "text"}

    user = next((item.get(k) for k in ("user", "prompt", "input", "q", "question") if isinstance(item.get(k), str)), None)
    assistant = next((item.get(k) for k in ("assistant", "response", "output", "a", "answer") if isinstance(item.get(k), str)), None)
    if not user or not assistant or not user.strip() or not assistant.strip():
        return None
    user, assistant = user.strip()[:10000], assistant.strip()[:10000]
    kind = "edge" if raw_type == "edge" or category in {"edge", "insult", "profanity", "provocation"} else "qa"
    return {"type": kind, "user": user, "assistant": assistant, "weight": weight, "category": category or kind}


def record_text(record: dict[str, Any]) -> str:
    return record.get("text", "") if record["type"] == "text" else record.get("user", "") + " " + record.get("assistant", "")


def record_tokens(record: dict[str, Any]) -> list[str]:
    if record["type"] == "text":
        return ["<assistant>", *tokenize(record["text"]), "<eos>"]
    return ["<user>", *tokenize(record["user"]), "<assistant>", *tokenize(record["assistant"]), "<eos>"]


def validation_record(record: dict[str, Any]) -> bool:
    body = record.get("text", "") if record["type"] == "text" else record.get("user", "") + "\u241f" + record.get("assistant", "")
    source = unicodedata.normalize("NFKC", record.get("type", "qa") + "\0" + body).strip().lower()
    encoded = source.encode("utf-16-le", errors="surrogatepass")
    value = 2166136261
    for offset in range(0, len(encoded), 2):
        unit = encoded[offset] | (encoded[offset + 1] << 8)
        value = ((value ^ unit) * 16777619) & 0xFFFFFFFF
    return value % 100 < 10


def make_token_examples(record: dict[str, Any], context: int):
    tokens = record_tokens(record)
    assistant_token = "<assistant>"
    start = len(tokens) - 1 - tokens[::-1].index(assistant_token) + 1
    weight = float(record.get("weight", 1.0))
    for target_pos in range(start, len(tokens)):
        row = tokens[max(0, target_pos - context):target_pos]
        row = ["<pad>"] * (context - len(row)) + row
        yield row, tokens[target_pos], weight


def make_examples(record: dict[str, Any], token_to_id: dict[str, int], context: int):
    for row, target, weight in make_token_examples(record, context):
        yield [token_to_id.get(token, 1) for token in row], token_to_id.get(target, 1), weight


def _json_items(path: Path) -> Iterator[Any]:
    if ijson is None:
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            items = data.get("records", data.get("dialogs"))
            if isinstance(items, list):
                yield from items
            else:
                raise ValueError(f"{path.name}: ожидался массив или поле records/dialogs. Установи ijson для больших JSON.")
        else:
            raise ValueError(f"{path.name}: неподдерживаемая JSON-структура")
        return

    prefix = None
    with path.open("rb") as stream:
        for item_prefix, event, _ in ijson.parse(stream):
            if event == "start_array" and item_prefix in ("", "records", "dialogs"):
                prefix = "item" if item_prefix == "" else item_prefix + ".item"
                break
    if prefix is None:
        raise ValueError(f"{path.name}: ожидается массив или поле records/dialogs")
    with path.open("rb") as stream:
        yield from ijson.items(stream, prefix)


def _csv_records(path: Path) -> Iterator[Any]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        if path.suffix.lower() == ".csv":
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
            except csv.Error:
                pass
        reader = csv.DictReader(stream, delimiter=delimiter)
        for row in reader:
            norm = {str(k or "").strip().lower().lstrip("\ufeff"): v for k, v in row.items() if k}
            text_key = next((k for k in norm if k in TEXT_HEADERS), None)
            q_key = next((k for k in norm if k in QUESTION_HEADERS), None)
            a_key = next((k for k in norm if k in ANSWER_HEADERS), None)
            if text_key:
                yield {"type": norm.get("type", "text"), "text": norm.get(text_key), "category": norm.get("category", "text"), "weight": norm.get("weight", norm.get("priority", 1)), "relevance": norm.get("relevance")}
            elif q_key and a_key:
                yield {"type": norm.get("type", "qa"), "user": norm.get(q_key), "assistant": norm.get(a_key), "category": norm.get("category", "qa"), "weight": norm.get("weight", norm.get("priority", 1)), "relevance": norm.get("relevance")}
            elif len([v for v in norm.values() if v and str(v).strip()]) == 1:
                # A single-column text file is safe to infer; ambiguous multi-column
                # rows are skipped rather than silently converted into unrelated text.
                value = next(str(v).strip() for v in norm.values() if v and str(v).strip())
                yield {"type": "text", "text": value}


def iter_records(path: Path, byte_range: Optional[tuple[int, int]] = None) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson", ".txt"}:
        size = path.stat().st_size
        start, end = byte_range or (0, size)
        with path.open("rb") as stream:
            if start > 0:
                stream.seek(start - 1)
                if stream.read(1) != b"\n":
                    stream.readline()
            else:
                stream.seek(0)
            while stream.tell() < end:
                raw = stream.readline()
                if not raw:
                    break
                if suffix == ".txt":
                    candidate = {"type": "text", "text": raw.decode("utf-8", errors="replace").strip("\r\n\ufeff ")}
                else:
                    if not raw.strip():
                        continue
                    try:
                        candidate = json.loads(raw.decode("utf-8-sig"))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                record = normalize_record(candidate)
                if record:
                    yield record
        return
    if suffix in {".csv", ".tsv"}:
        for candidate in _csv_records(path):
            record = normalize_record(candidate)
            if record:
                yield record
        return
    if suffix == ".json":
        for candidate in _json_items(path):
            record = normalize_record(candidate)
            if record:
                yield record
        return
    raise ValueError(f"Неподдерживаемый формат: {path.name}")


def collect_dataset_paths(value: Path) -> list[Path]:
    if value.is_file():
        if value.suffix.lower() not in SUPPORTED:
            raise ValueError(f"Формат {value.suffix} не поддерживается")
        return [value]
    if not value.is_dir():
        raise FileNotFoundError(f"Не найдена папка или файл: {value}")
    paths = sorted(path for path in value.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED)
    if not paths:
        raise ValueError("В папке не найдены CSV, TSV, TXT, JSONL, NDJSON или JSON файлы")
    if len(paths) > 1000:
        raise ValueError("Поддерживается максимум 1000 файлов датасета")
    return paths


def scan_dataset(paths: list[Path], memory_records: list[dict[str, Any]], brain: dict[str, Any], max_validation_examples: int = 4096):
    context = int(brain["model"]["contextSize"])
    known_tokens = set(brain["vocab"])
    stats = {"records": 0, "train_records": 0, "validation_records": 0, "train_examples": 0, "validation_examples": 0,
             "tokens": 0, "unknown": 0, "malformed_lines": 0, "relevance_filtered": 0,
             "invalid_records": 0, "types": Counter(), "token_counts": Counter()}
    validation_sample: list[tuple[list[str], str, float]] = []
    rng = random.Random(0x51A7C0DE)

    def consume(record: dict[str, Any]):
        stats["records"] += 1
        stats["types"][record["type"]] += 1
        tokens = record_tokens(record)
        validation = validation_record(record)
        if validation:
            stats["validation_records"] += 1
            for example in make_token_examples(record, context):
                stats["validation_examples"] += 1
                if len(validation_sample) < max_validation_examples:
                    validation_sample.append(example)
                else:
                    pick = rng.randrange(stats["validation_examples"])
                    if pick < max_validation_examples:
                        validation_sample[pick] = example
        else:
            stats["train_records"] += 1
            stats["tokens"] += len(tokens)
            for token in tokens:
                stats["token_counts"][token] += 1
                if token not in known_tokens:
                    stats["unknown"] += 1
            stats["train_examples"] += max(0, len(tokens) - (len(tokens) - 1 - tokens[::-1].index("<assistant>") + 1))

    for record in memory_records:
        consume(record)
    for path in paths:
        print(f"[scan] {path.name}", flush=True)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError:
                        stats["malformed_lines"] += 1
                        continue
                    record = normalize_record(raw)
                    if record is None:
                        if isinstance(raw, dict) and raw.get("relevance") is not None:
                            try:
                                if float(raw.get("relevance")) <= 0:
                                    stats["relevance_filtered"] += 1
                                    continue
                            except (TypeError, ValueError):
                                pass
                        stats["invalid_records"] += 1
                        continue
                    consume(record)
        else:
            for record in iter_records(path):
                consume(record)
    if stats["train_records"] == 0:
        raise ValueError("После разбиения train/validation не осталось обучающих записей")
    if stats["train_examples"] == 0:
        raise ValueError("Не получено ни одного train-примера")
    return stats, validation_sample


def parameter_keys(model_data: dict[str, Any]) -> list[str]:
    architecture = model_data.get("architecture")
    if architecture == "transformer-mh-v1":
        keys = ["embeddings", "positionEmbeddings"]
        for layer in range(int(model_data["layerCount"])):
            s = str(layer)
            keys += ["Wq" + s, "Wk" + s, "Wv" + s, "Wo" + s, "Wff1_" + s, "bff1_" + s, "Wff2_" + s, "bff2_" + s]
        return keys + ["Wout", "bout"]
    if architecture == "transformer-causal-1h-v1":
        return ["embeddings", "positionEmbeddings", "Wq", "Wk", "Wv", "Wo", "Wff1", "bff1", "Wff2", "bff2", "Wout", "bout"]
    if architecture == "mlp-deep-v1":
        keys = ["embeddings", "W1", "b1"]
        for layer in range(2, int(model_data["layerCount"]) + 1):
            suffix = "" if layer == 2 else str(layer - 1)
            keys += ["Wmid" + suffix, "bmid" + suffix]
        return keys + ["W2", "b2"]
    keys = ["embeddings", "W1", "b1"]
    if "Wmid" in model_data:
        keys += ["Wmid", "bmid"]
    return keys + ["W2", "b2"]


class TorchBrainModel(nn.Module):
    def __init__(self, model_data: dict[str, Any], device: torch.device):
        super().__init__()
        self.architecture = model_data.get("architecture", "mlp-v1" if int(model_data.get("version", 1)) == 1 else "mlp-v2")
        self.heads = int(model_data.get("heads", 1))
        self.layers = int(model_data.get("layerCount", 2 if self.architecture == "mlp-v2" else 1))
        self.context = int(model_data["contextSize"])
        self.embedding = int(model_data["embeddingSize"])
        self.hidden = int(model_data["hiddenSize"])
        self.vocab = int(model_data["vocabSize"])
        self.head_dim = self.embedding // self.heads if self.heads else self.embedding
        self.keys = parameter_keys(model_data)
        self.params = nn.ParameterDict({
            key: nn.Parameter(torch.as_tensor(model_data[key], dtype=torch.float32, device=device))
            for key in self.keys
        })

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        p = self.params
        b, c = token_ids.shape
        x = F.embedding(token_ids, p["embeddings"])
        if self.architecture in {"mlp-deep-v1", "mlp-v1", "mlp-v2", "mlp-legacy"} or "W1" in self.keys:
            hidden = x.reshape(b, -1)
            for layer in range(self.layers if self.architecture == "mlp-deep-v1" else (2 if "Wmid" in self.keys else 1)):
                if layer == 0:
                    w, bias = p["W1"], p["b1"]
                else:
                    suffix = "" if layer == 1 and self.architecture != "mlp-deep-v1" else ("" if layer == 1 else str(layer))
                    w, bias = p["Wmid" + suffix], p["bmid" + suffix]
                hidden = torch.tanh(F.linear(hidden, w, bias))
            return F.linear(hidden, p["W2"], p["b2"])

        x = x + p["positionEmbeddings"].unsqueeze(0)
        # Keep the legacy all-padding fallback without a Python bool check:
        # that check would synchronize CUDA on every forward pass.
        active = token_ids.ne(0)
        active[:, -1] |= ~active.any(dim=1)
        query = x[:, -1, :]
        if self.architecture == "transformer-causal-1h-v1":
            q = query @ p["Wq"]
            k = x @ p["Wk"]
            v = x @ p["Wv"]
            # Fused scaled dot-product attention; same query/key/value math.
            mask = active[:, None, None, :]
            context = F.scaled_dot_product_attention(
                q[:, None, None, :], k[:, None, :, :], v[:, None, :, :],
                attn_mask=mask, dropout_p=0.0,
            )[:, 0, 0, :]
            att_out = context @ p["Wo"]
            hidden = torch.tanh(query + att_out)
            ff1 = torch.tanh(hidden @ p["Wff1"] + p["bff1"])
            ff2 = ff1 @ p["Wff2"] + p["bff2"]
            final = torch.tanh(hidden + ff2)
            return final @ p["Wout"] + p["bout"]

        head_dim = self.head_dim
        for layer in range(self.layers):
            s = str(layer)
            q = (query @ p["Wq" + s]).view(b, self.heads, head_dim)
            k = (x @ p["Wk" + s]).view(b, c, self.heads, head_dim).permute(0, 2, 1, 3)
            v = (x @ p["Wv" + s]).view(b, c, self.heads, head_dim).permute(0, 2, 1, 3)
            mask = active[:, None, None, :]
            context = F.scaled_dot_product_attention(
                q.unsqueeze(2), k, v, attn_mask=mask, dropout_p=0.0,
            ).squeeze(2).reshape(b, self.embedding)
            attention_out = context @ p["Wo" + s]
            hidden = torch.tanh(query + attention_out)
            ff1 = torch.tanh(hidden @ p["Wff1_" + s] + p["bff1_" + s])
            ff2 = ff1 @ p["Wff2_" + s] + p["bff2_" + s]
            query = torch.tanh(hidden + ff2)
        return query @ p["Wout"] + p["bout"]


def validate_brain(brain: dict[str, Any]) -> None:
    if brain.get("format") != FORMAT:
        raise ValueError("Это не файл ScratchAiLearnAddition.Brain")
    version = int(brain.get("formatVersion", 0))
    if version not in {1, 2, 3, 4, 5}:
        raise ValueError(f"Неподдерживаемая версия Brain: {version}")
    vocab = brain.get("vocab")
    m = brain.get("model")
    if not isinstance(vocab, list) or not isinstance(m, dict) or len(vocab) < 5:
        raise ValueError("В JSON отсутствует словарь или объект model")
    if len(vocab) != int(m.get("vocabSize", -1)):
        raise ValueError("Размер vocab не совпадает с model.vocabSize")
    for token in SPECIAL:
        if token not in vocab:
            raise ValueError(f"В словаре отсутствует {token}")
    arch = m.get("architecture")
    if version in {1, 2} and not arch:
        arch = "mlp-v1" if version == 1 else "mlp-v2"
        m["architecture"] = arch
    m.setdefault("layerCount", 1 if version == 1 else 2 if version == 2 else 1)
    expected = {
        3: "transformer-causal-1h-v1",
        4: "mlp-deep-v1",
        5: "transformer-mh-v1",
    }
    if version in expected and arch != expected[version]:
        raise ValueError(f"Brain v{version}: архитектура не совпадает с {expected[version]}")
    if version in {1, 2} and int(m.get("contextSize", 99)) > 12:
        raise ValueError("Старые MLP v1/v2 поддерживают контекст максимум 12 токенов")
    e, h, c, v = (int(m.get(k, 0)) for k in ("embeddingSize", "hiddenSize", "contextSize", "vocabSize"))
    if not (1 <= e <= 256 and 1 <= h <= 512 and 1 <= c <= 64 and v <= MAX_VOCAB):
        raise ValueError("Размеры модели выходят за ограничения Brain Lab")
    if arch == "transformer-mh-v1":
        heads = int(m.get("heads", 0))
        layers = int(m.get("layerCount", 0))
        if not (1 <= heads <= 8 and 1 <= layers <= 4 and e % heads == 0):
            raise ValueError("Некорректные heads/layerCount/embeddingSize")
    if arch == "mlp-deep-v1" and not 2 <= int(m.get("layerCount", 0)) <= 6:
        raise ValueError("MLP v3 должен иметь от 2 до 6 скрытых слоёв")
    def check_matrix(key: str, rows: int, cols: int):
        value = m.get(key)
        if not isinstance(value, list) or len(value) != rows or any(not isinstance(row, list) or len(row) != cols for row in value):
            raise ValueError(f"Неверная форма {key}: ожидается {rows}×{cols}")

    def check_vector(key: str, size: int):
        value = m.get(key)
        if not isinstance(value, list) or len(value) != size:
            raise ValueError(f"Неверная длина {key}: ожидается {size}")

    for key in parameter_keys(m):
        value = m.get(key)
        if not isinstance(value, list):
            raise ValueError(f"В модели отсутствует массив {key}")
        flat_values = (item for row in value for item in row) if value and isinstance(value[0], list) else iter(value)
        if any(not isinstance(number, (int, float)) or not math.isfinite(float(number)) for number in flat_values):
            raise ValueError(f"Параметр {key} содержит нечисловое или не конечное значение")
    check_matrix("embeddings", v, e)
    if arch.startswith("transformer-"):
        check_matrix("positionEmbeddings", c, e)
        if arch == "transformer-causal-1h-v1":
            for key in ("Wq", "Wk", "Wv", "Wo"):
                check_matrix(key, e, e)
            check_matrix("Wff1", e, h); check_vector("bff1", h)
            check_matrix("Wff2", h, e); check_vector("bff2", e)
        else:
            for layer in range(int(m["layerCount"])):
                suffix = str(layer)
                for prefix in ("Wq", "Wk", "Wv", "Wo"):
                    check_matrix(prefix + suffix, e, e)
                check_matrix("Wff1_" + suffix, e, h); check_vector("bff1_" + suffix, h)
                check_matrix("Wff2_" + suffix, h, e); check_vector("bff2_" + suffix, e)
        check_matrix("Wout", e, v); check_vector("bout", v)
    else:
        check_matrix("W1", h, c * e); check_vector("b1", h)
        if arch == "mlp-deep-v1":
            for layer in range(2, int(m["layerCount"]) + 1):
                suffix = "" if layer == 2 else str(layer - 1)
                check_matrix("Wmid" + suffix, h, h); check_vector("bmid" + suffix, h)
        elif "Wmid" in m:
            check_matrix("Wmid", h, h); check_vector("bmid", h)
        check_matrix("W2", v, h); check_vector("b2", v)
    brain.setdefault("training", {"steps": 0, "loss": 0.0, "trainLoss": 0.0, "validationLoss": 0.0, "learningRate": 0.001})
    brain.setdefault("settings", {"systemPrompt": ""})
    m.setdefault("m", {})
    m.setdefault("vAdam", {})
    m.setdefault("t", 0)


def parameter_count(model_data: dict[str, Any]) -> int:
    total = 0
    for key in parameter_keys(model_data):
        value = model_data[key]
        if value and isinstance(value[0], list):
            total += sum(len(row) for row in value)
        else:
            total += len(value)
    return total


def zero_like_tree(value: Any) -> Any:
    if isinstance(value, list):
        return [zero_like_tree(v) for v in value]
    if isinstance(value, (int, float)):
        return 0.0
    return value


def create_brain(architecture: str, records: list[dict[str, Any]], embedding: int = 32, hidden: int = 128,
                 context: int = 24, heads: int = 4, blocks: int = 2, mlp_layers: int = 3) -> dict[str, Any]:
    embedding = max(4, min(256, int(embedding)))
    hidden = max(8, min(512, int(hidden)))
    context = max(1 if architecture == "mlp" else 4, min(64, int(context)))
    counts = Counter(token for r in records for token in tokenize(record_text(r)))
    vocab = list(SPECIAL)
    for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if token not in vocab:
            vocab.append(token)
        if len(vocab) >= MAX_VOCAB:
            break
    v = len(vocab)
    rnd = random.Random()
    def matrix(rows: int, cols: int, scale: float):
        return [[rnd.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]

    if architecture == "mlp":
        layer_count = max(2, min(6, int(mlp_layers)))
        model_data: dict[str, Any] = {
            "version": 4, "architecture": "mlp-deep-v1", "layerCount": layer_count,
            "contextSize": context, "embeddingSize": embedding, "hiddenSize": hidden, "vocabSize": v,
            "embeddings": matrix(v, embedding, 0.08),
            "W1": matrix(hidden, context * embedding, math.sqrt(2 / (context * embedding))),
            "b1": [0.0] * hidden,
        }
        for layer in range(2, layer_count + 1):
            suffix = "" if layer == 2 else str(layer - 1)
            model_data["Wmid" + suffix] = matrix(hidden, hidden, math.sqrt(2 / hidden))
            model_data["bmid" + suffix] = [0.0] * hidden
        model_data["W2"] = matrix(v, hidden, math.sqrt(2 / hidden))
        model_data["b2"] = [0.0] * v
        version = 4
    elif architecture == "transformer-v3":
        context = max(4, context)
        model_data = {
            "version": 3, "architecture": "transformer-causal-1h-v1", "heads": 1, "layerCount": 1,
            "contextSize": context, "embeddingSize": embedding, "hiddenSize": hidden, "vocabSize": v,
            "embeddings": matrix(v, embedding, 0.08), "positionEmbeddings": matrix(context, embedding, 0.02),
            "Wq": matrix(embedding, embedding, math.sqrt(1 / embedding)),
            "Wk": matrix(embedding, embedding, math.sqrt(1 / embedding)),
            "Wv": matrix(embedding, embedding, math.sqrt(1 / embedding)),
            "Wo": matrix(embedding, embedding, math.sqrt(1 / embedding)),
            "Wff1": matrix(embedding, hidden, math.sqrt(2 / embedding)), "bff1": [0.0] * hidden,
            "Wff2": matrix(hidden, embedding, math.sqrt(2 / hidden)), "bff2": [0.0] * embedding,
            "Wout": matrix(embedding, v, math.sqrt(2 / embedding)), "bout": [0.0] * v,
        }
        version = 3
    else:
        context = max(4, context)
        heads = max(1, min(8, int(heads)))
        while heads > 1 and embedding % heads:
            heads -= 1
        blocks = max(1, min(4, int(blocks)))
        model_data = {
            "version": 5, "architecture": "transformer-mh-v1", "heads": heads, "layerCount": blocks,
            "contextSize": context, "embeddingSize": embedding, "hiddenSize": hidden, "vocabSize": v,
            "embeddings": matrix(v, embedding, 0.08), "positionEmbeddings": matrix(context, embedding, 0.02),
        }
        for layer in range(blocks):
            s = str(layer)
            for prefix in ("Wq", "Wk", "Wv", "Wo"):
                model_data[prefix + s] = matrix(embedding, embedding, math.sqrt(1 / embedding))
            model_data["Wff1_" + s] = matrix(embedding, hidden, math.sqrt(2 / embedding))
            model_data["bff1_" + s] = [0.0] * hidden
            model_data["Wff2_" + s] = matrix(hidden, embedding, math.sqrt(2 / hidden))
            model_data["bff2_" + s] = [0.0] * embedding
        model_data["Wout"] = matrix(embedding, v, math.sqrt(2 / embedding))
        model_data["bout"] = [0.0] * v
        version = 5

    for key in parameter_keys(model_data):
        model_data.setdefault("m", {})[key] = zero_like_tree(model_data[key])
        model_data.setdefault("vAdam", {})[key] = zero_like_tree(model_data[key])
    model_data["t"] = 0
    brain = {
        "format": FORMAT, "formatVersion": version, "vocab": vocab, "contextSize": context,
        "model": model_data,
        "training": {"steps": 0, "loss": 0.0, "trainLoss": 0.0, "validationLoss": 0.0, "learningRate": 0.001},
        "settings": {"systemPrompt": ""},
    }
    if parameter_count(model_data) > MAX_PARAMS:
        raise ValueError(f"Конфигурация превышает лимит {MAX_PARAMS:,} параметров. Уменьши размер словаря, embedding, hidden или число блоков.")
    return brain


def extend_vocab(brain: dict[str, Any], counts: Counter) -> int:
    m = brain["model"]
    known = set(brain["vocab"])
    room = MAX_VOCAB - len(brain["vocab"])
    additions = [(token, count) for token, count in counts.items() if token not in known and count > 0]
    additions.sort(key=lambda item: (-item[1], item[0]))
    e, h = int(m["embeddingSize"]), int(m["hiddenSize"])
    per_token = (2 * e + 1) if str(m.get("architecture", "")).startswith("transformer-") else (e + h + 1)
    room_by_params = max(0, (MAX_PARAMS - parameter_count(m)) // max(1, per_token))
    additions = additions[:max(0, min(room, room_by_params))]
    if not additions:
        return 0
    rng = random.Random()
    for token, _ in additions:
        brain["vocab"].append(token)
        m["embeddings"].append([rng.uniform(-0.08, 0.08) for _ in range(e)])
        m["m"]["embeddings"].append([0.0] * e)
        m["vAdam"]["embeddings"].append([0.0] * e)
        if str(m.get("architecture", "")).startswith("transformer-"):
            for row_i in range(e):
                scale = math.sqrt(2 / e)
                m["Wout"][row_i].append(rng.uniform(-scale, scale))
                m["m"]["Wout"][row_i].append(0.0)
                m["vAdam"]["Wout"][row_i].append(0.0)
            m["bout"].append(0.0)
            m["m"]["bout"].append(0.0)
            m["vAdam"]["bout"].append(0.0)
        else:
            m["W2"].append([rng.uniform(-math.sqrt(2 / h), math.sqrt(2 / h)) for _ in range(h)])
            m["m"]["W2"].append([0.0] * h)
            m["vAdam"]["W2"].append([0.0] * h)
            m["b2"].append(0.0)
            m["m"]["b2"].append(0.0)
            m["vAdam"]["b2"].append(0.0)
    m["vocabSize"] = len(brain["vocab"])
    brain["training"]["loss"] = brain["training"]["trainLoss"] = brain["training"]["validationLoss"] = 0.0
    return len(additions)


class ExampleStream(IterableDataset):
    def __init__(self, paths: list[Path], memory_records: list[dict[str, Any]], vocab: list[str], context: int, shuffle_buffer: int = 1024):
        super().__init__()
        self.paths = [str(p) for p in paths]
        self.records = memory_records
        self.token_to_id = {token: i for i, token in enumerate(vocab)}
        self.context = context
        self.shuffle_buffer = max(256, int(shuffle_buffer))
        self._iteration = 0

    def __iter__(self):
        info = get_worker_info()
        wid, workers = (info.id, info.num_workers) if info else (0, 1)
        # Persistent DataLoader workers keep their torch seed across epochs.
        # Advance a local epoch counter so each pass gets a fresh deterministic shuffle.
        iteration = self._iteration
        self._iteration += 1
        rng = random.Random((torch.initial_seed() + wid * 7919 + iteration * 104729) & 0xFFFFFFFF)
        paths = [Path(p) for p in self.paths]
        selected: list[tuple[Path, Optional[tuple[int, int]]]] = []
        if workers <= 1:
            selected = [(p, None) for p in paths]
        elif len(paths) >= workers:
            selected = [(p, None) for p in paths[wid::workers]]
        else:
            for p in paths:
                if p.suffix.lower() in {".jsonl", ".ndjson", ".txt"}:
                    size = p.stat().st_size
                    selected.append((p, (size * wid // workers, size * (wid + 1) // workers)))
                elif wid == 0:
                    selected.append((p, None))

        buffer: list[tuple[list[int], int, float]] = []
        for record in self.records if wid == 0 else []:
            if not validation_record(record):
                for example in make_examples(record, self.token_to_id, self.context):
                    if len(buffer) < self.shuffle_buffer:
                        buffer.append(example)
                    else:
                        idx = rng.randrange(len(buffer))
                        yield buffer[idx]
                        buffer[idx] = example
        for path, byte_range in selected:
            for record in iter_records(path, byte_range):
                if validation_record(record):
                    continue
                for example in make_examples(record, self.token_to_id, self.context):
                    if len(buffer) < self.shuffle_buffer:
                        buffer.append(example)
                    else:
                        idx = rng.randrange(len(buffer))
                        yield buffer[idx]
                        buffer[idx] = example
        rng.shuffle(buffer)
        yield from buffer


def collate_examples(batch):
    return (
        torch.tensor([row[0] for row in batch], dtype=torch.long),
        torch.tensor([row[1] for row in batch], dtype=torch.long),
        torch.tensor([row[2] for row in batch], dtype=torch.float32),
    )


def _cache_fingerprint(paths: list[Path], memory_records: list[dict[str, Any]],
                       vocab: list[str], context: int) -> str:
    sources = []
    for path in paths:
        stat = path.stat()
        sources.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    payload = {
        "version": 1,
        "sources": sources,
        "memory_records": memory_records,
        "vocab_sha256": hashlib.sha256("\\0".join(vocab).encode("utf-8")).hexdigest(),
        "context": int(context),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_cached_dataset(paths: list[Path], memory_records: list[dict[str, Any]],
                         vocab: list[str], context: int, example_count: int,
                         cache_root: Path, progress: Optional[Callable[[str], None]] = None) -> TensorDataset:
    """Tokenize the corpus once and keep compact examples in disk-backed NumPy arrays."""
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    key = _cache_fingerprint(paths, memory_records, vocab, context)
    final_dir = cache_root / key
    x_path, y_path, w_path = final_dir / "x.npy", final_dir / "y.npy", final_dir / "w.npy"
    manifest_path = final_dir / "manifest.json"
    if all(path.is_file() for path in (x_path, y_path, w_path, manifest_path)):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("key") == key and int(manifest.get("count", -1)) == int(example_count):
                if progress:
                    progress(f"Кэш датасета найден: {example_count:,} примеров.")
                return _open_cached_dataset(x_path, y_path, w_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    temporary_dir = cache_root / (key + ".tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir, ignore_errors=True)
    temporary_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(f"Создаю кэш обучающих примеров: {example_count:,} строк...")
    x_map = np.lib.format.open_memmap(temporary_dir / "x.npy", mode="w+", dtype=np.uint16,
                                      shape=(example_count, context))
    y_map = np.lib.format.open_memmap(temporary_dir / "y.npy", mode="w+", dtype=np.uint16,
                                      shape=(example_count,))
    w_map = np.lib.format.open_memmap(temporary_dir / "w.npy", mode="w+", dtype=np.float32,
                                      shape=(example_count,))
    token_to_id = {token: index for index, token in enumerate(vocab)}
    written = 0
    chunk: list[tuple[list[int], int, float]] = []

    def flush_chunk():
        nonlocal written, chunk
        if not chunk:
            return
        end = written + len(chunk)
        if end > example_count:
            raise RuntimeError("Число примеров при построении кэша превысило результат сканирования датасета.")
        x_map[written:end] = np.asarray([item[0] for item in chunk], dtype=np.uint16)
        y_map[written:end] = np.asarray([item[1] for item in chunk], dtype=np.uint16)
        w_map[written:end] = np.asarray([item[2] for item in chunk], dtype=np.float32)
        written = end
        chunk = []

    def consume(record):
        nonlocal chunk
        if validation_record(record):
            return
        for example in make_examples(record, token_to_id, context):
            chunk.append(example)
            if len(chunk) >= 8192:
                flush_chunk()

    try:
        for record in memory_records:
            consume(record)
        for path in paths:
            if progress:
                progress(f"Кэширование: {path.name}")
            for record in iter_records(path):
                consume(record)
        flush_chunk()
        if written != example_count:
            raise RuntimeError(
                f"Число примеров не совпало: сканирование ожидало {example_count:,}, кэш построил {written:,}."
            )
        for array in (x_map, y_map, w_map):
            array.flush()
        del x_map, y_map, w_map
        (temporary_dir / "manifest.json").write_text(
            json.dumps({"key": key, "count": written, "context": context, "dtype": "uint16"},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        if final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=True)
        temporary_dir.replace(final_dir)
    except Exception:
        try:
            del x_map, y_map, w_map
        except UnboundLocalError:
            pass
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise
    if progress:
        progress(f"Кэш готов: {written:,} примеров.")
    return _open_cached_dataset(x_path, y_path, w_path)


class ChunkShuffleSampler(Sampler[int]):
    """Shuffle cached examples in bounded chunks instead of allocating randperm(N)."""
    def __init__(self, data_source, chunk_size: int = 65536):
        self.length = len(data_source)
        self.chunk_size = max(1024, int(chunk_size))
        self.epoch = 0

    def __len__(self):
        return self.length

    def __iter__(self):
        seed = (torch.initial_seed() + self.epoch * 104729) & 0xFFFFFFFF
        self.epoch += 1
        rng = random.Random(seed)
        chunks = list(range((self.length + self.chunk_size - 1) // self.chunk_size))
        rng.shuffle(chunks)
        for chunk in chunks:
            start = chunk * self.chunk_size
            stop = min(self.length, start + self.chunk_size)
            indices = list(range(start, stop))
            rng.shuffle(indices)
            yield from indices


def _open_cached_dataset(x_path: Path, y_path: Path, w_path: Path) -> TensorDataset:
    # r+ avoids read-only NumPy warnings; training never mutates these tensors.
    x = torch.from_numpy(np.load(x_path, mmap_mode="r+"))
    y = torch.from_numpy(np.load(y_path, mmap_mode="r+"))
    weights = torch.from_numpy(np.load(w_path, mmap_mode="r+"))
    return TensorDataset(x, y, weights)


def load_adam_state(model_data: dict[str, Any], model: TorchBrainModel, optimizer: torch.optim.Optimizer, device: torch.device):
    moments, variances = model_data.get("m", {}), model_data.get("vAdam", {})
    step = max(0, int(model_data.get("t", 0) or 0))
    # Fused CUDA Adam expects its step counter on the parameter device;
    # regular/foreach Adam keeps the scalar counter on CPU.
    fused = bool(optimizer.defaults.get("fused", False))
    step_device = device if fused else torch.device("cpu")
    for key, parameter in model.params.items():
        if key not in moments or key not in variances:
            continue
        try:
            avg = torch.as_tensor(moments[key], dtype=torch.float32, device=device)
            avg_sq = torch.as_tensor(variances[key], dtype=torch.float32, device=device)
            if avg.shape == parameter.shape and avg_sq.shape == parameter.shape:
                optimizer.state[parameter] = {"step": torch.tensor(float(step), device=step_device), "exp_avg": avg.clone(), "exp_avg_sq": avg_sq.clone()}
        except (TypeError, ValueError, RuntimeError):
            continue


def export_runtime(brain: dict[str, Any], model: TorchBrainModel, optimizer: torch.optim.Optimizer, updates: int,
                   train_loss: float, val_loss: Optional[float], learning_rate: float):
    data = brain["model"]
    for key, parameter in model.params.items():
        data[key] = parameter.detach().to(device="cpu", dtype=torch.float32).tolist()
    m_out, v_out, steps = {}, {}, []
    for key, parameter in model.params.items():
        state = optimizer.state.get(parameter)
        if state:
            m_out[key] = state["exp_avg"].detach().cpu().tolist()
            v_out[key] = state["exp_avg_sq"].detach().cpu().tolist()
            steps.append(int(state["step"].item()))
        else:
            m_out[key] = zero_like_tree(data[key])
            v_out[key] = zero_like_tree(data[key])
    data["m"], data["vAdam"] = m_out, v_out
    data["t"] = max(steps, default=int(data.get("t", 0) or 0))
    training = brain.setdefault("training", {})
    training["steps"] = max(int(training.get("steps", 0) or 0), int(data.get("t", 0) or 0))
    training["learningRate"] = learning_rate
    training["trainLoss"] = training["loss"] = train_loss
    if val_loss is not None:
        training["validationLoss"] = val_loss


def save_brain(path: Path, brain: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(brain, stream, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def copy_brain_file(source: Path, destination: Path):
    """Copy an already serialized checkpoint without serializing the Brain again."""
    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def load_brain(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        brain = json.load(stream)
    validate_brain(brain)
    return brain


def choose_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA выбрана, но PyTorch не видит CUDA. Установи CUDA-сборку PyTorch.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS недоступен на этом устройстве")
    return device


@torch.no_grad()
def evaluate_model(model: TorchBrainModel, examples: list[tuple[list[int], int, float]], device: torch.device, batch_size: int = 256):
    if not examples:
        return None
    model.eval()
    total = torch.zeros((), dtype=torch.float32, device=device)
    count = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, len(examples), batch_size):
        part = examples[start:start + batch_size]
        x = torch.tensor([v[0] for v in part], dtype=torch.long, device=device)
        y = torch.tensor([v[1] for v in part], dtype=torch.long, device=device)
        weights = torch.tensor([v[2] for v in part], dtype=torch.float32, device=device)
        losses = F.cross_entropy(model(x), y, reduction="none")
        total.add_((losses * weights).sum())
        count.add_(weights.sum())
    model.train()
    return float((total / count.clamp_min(1e-8)).item())


class BrainRuntime:
    def __init__(self, brain: dict[str, Any], device_name: str = "cpu"):
        validate_brain(brain)
        self.device = choose_device(device_name)
        self.model = TorchBrainModel(brain["model"], self.device).eval()
        self.vocab = brain["vocab"]
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        self.system_prompt = brain.get("settings", {}).get("systemPrompt", "")

    @torch.no_grad()
    def logits(self, token_ids: list[int]) -> torch.Tensor:
        context = int(self.model.context)
        row = token_ids[-context:]
        row = [0] * (context - len(row)) + row
        x = torch.tensor([row], dtype=torch.long, device=self.device)
        return self.model(x)[0]

    def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 80, temperature: float = 0.7,
                 greedy: bool = False, top_k: int = 20, repetition_penalty: float = 1.15,
                 rng: Optional[random.Random] = None) -> str:
        rng = rng or random.Random()
        tokens = ["<user>", *tokenize((system_prompt + " " if system_prompt else "") + prompt), "<assistant>"]
        ids = [self.token_to_id.get(token, 1) for token in tokens]
        generated: list[str] = []
        blocked = {self.token_to_id.get(x, -1) for x in ("<pad>", "<unk>", "<user>", "<assistant>")}
        eos = self.token_to_id.get("<eos>", 2)
        recent: deque[int] = deque(maxlen=8)
        temperature = max(0.05, min(3.0, float(temperature or 0.7)))
        repetition_penalty = max(1.0, min(2.5, float(repetition_penalty or 1.0)))
        top_k = max(1, min(int(top_k or 20), len(self.vocab)))
        for _ in range(max(1, min(300, int(max_tokens)))):
            scores = self.logits(ids).clone() / temperature
            for token_id in blocked:
                if 0 <= token_id < scores.numel():
                    scores[token_id] = -1e9
            for token_id in set(recent):
                if 0 <= token_id < scores.numel():
                    scores[token_id] = scores[token_id] * repetition_penalty if scores[token_id] < 0 else scores[token_id] / repetition_penalty
            if greedy:
                next_id = int(torch.argmax(scores).item())
            else:
                values, indices = torch.topk(scores, k=min(top_k, scores.numel()))
                probs = torch.softmax(values, dim=0).cpu().tolist()
                pick = rng.random()
                acc, index = 0.0, len(probs) - 1
                for i, prob in enumerate(probs):
                    acc += prob
                    if pick <= acc:
                        index = i
                        break
                next_id = int(indices[index].item())
            if next_id == eos:
                break
            token = self.vocab[next_id]
            if token.startswith("<") and token.endswith(">"):
                break
            ids.append(next_id)
            recent.append(next_id)
            generated.append(token)
        return detokenize(generated)


def _contradiction_count(text: str) -> int:
    low = text.lower()
    pairs = [("не является", "является"), ("не был", "был"), ("не была", "была"),
             ("не может", "может"), ("не умеет", "умеет"), ("не вращается", "вращается")]
    found = 0
    for negative, positive in pairs:
        if negative in low and positive in low.replace(negative, ""):
            found += 1
    return found


def score_continuation(prompt: str, text: str) -> dict[str, float]:
    words = [t for t in tokenize(text) if len(t) > 2]
    prompt_words = set(t for t in tokenize(prompt) if len(t) > 2)
    overlap = len(set(words) & prompt_words) / max(1, len(prompt_words))
    unique = len(set(words)) / max(1, len(words))
    repetitions = max(0, len(words) - len(set(words))) / max(1, len(words))
    contradictions = _contradiction_count(text)
    length_score = min(1.0, len(words) / 12.0)
    quality = max(0.0, min(1.0, 0.45 * unique + 0.35 * length_score + 0.20 * (1 - repetitions) - 0.12 * contradictions))
    relevance = max(0.0, min(1.0, 0.4 + overlap * 0.6))
    score = 0.45 * quality + 0.45 * relevance - contradictions * 0.15
    return {"score": score, "qualityScore": quality, "relevance": relevance, "contradictions": float(contradictions)}


def generate_thinking(runtime: BrainRuntime, prompt: str, system_prompt: str = "", max_tokens: int = 80,
                     think_candidates: int = 3, temperature: float = 0.7, top_k: int = 20,
                     repetition_penalty: float = 1.15):
    concepts = []
    for seed in range(max(2, min(5, int(think_candidates)))):
        text = runtime.generate(prompt, system_prompt, max_tokens=18, temperature=max(0.85, temperature),
                                top_k=top_k, repetition_penalty=repetition_penalty,
                                rng=random.Random(time.time_ns() + seed))
        metrics = score_continuation(prompt, text)
        concepts.append({"text": text, **metrics})
    concepts.sort(key=lambda item: item["score"], reverse=True)
    selected = concepts[0]["text"] if concepts else ""
    conditioned = prompt + ("\nКлючевая мысль: " + selected if selected else "")
    drafts = []
    for seed in range(2):
        text = runtime.generate(conditioned, system_prompt, max_tokens=max_tokens,
                                temperature=temperature, top_k=top_k,
                                repetition_penalty=repetition_penalty,
                                rng=random.Random(time.time_ns() + 101 + seed))
        drafts.append({"text": text, **score_continuation(prompt, text)})
    drafts.sort(key=lambda item: item["score"], reverse=True)
    return (drafts[0]["text"] if drafts else ""), {
        "selectedConcept": selected, "concepts": concepts, "finalScores": drafts,
        "note": "Оценка основана на эвристиках повторов, длины, тематического совпадения и нескольких шаблонах противоречий; это не проверка фактов.",
    }


def score_answer(output: str, expected: str, keywords: str = "", threshold: float = 0.55) -> dict[str, Any]:
    actual = [x for x in tokenize(output) if x not in SPECIAL]
    wanted = [x for x in tokenize(expected) if x not in SPECIAL]
    actual_counts, wanted_counts = Counter(actual), Counter(wanted)
    common = sum((actual_counts & wanted_counts).values())
    precision = common / max(1, len(actual))
    recall = common / max(1, len(wanted))
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    order_similarity = difflib.SequenceMatcher(None, actual, wanted, autojunk=False).ratio()
    lexical_score = 0.65 * f1 + 0.35 * order_similarity
    kws = [x for x in (v.strip().lower() for v in keywords.split(",")) if x]
    missing = [word for word in kws if word not in output.lower()]
    coverage = (len(kws) - len(missing)) / max(1, len(kws))
    exact = bool(wanted) and actual == wanted
    score = 1.0 if exact else (0.7 * lexical_score + 0.3 * coverage if kws else lexical_score)
    return {"score": score, "f1": f1, "order_similarity": order_similarity,
            "pass": score >= threshold and not missing, "missing": missing}


DEFAULT_CASES = [
    {"category": "dialogue", "prompt": "Привет", "expected": "Привет! Чем могу помочь?", "keywords": "привет, помочь"},
    {"category": "dialogue", "prompt": "Спасибо за помощь!", "expected": "Пожалуйста! Рад помочь.", "keywords": "пожалуйста, помочь"},
    {"category": "question", "prompt": "Сколько будет 2 + 2? Ответь числом.", "expected": "4", "keywords": "4"},
    {"category": "trick", "prompt": "Правда ли, что Солнце вращается вокруг Земли?", "expected": "Нет, Земля вращается вокруг Солнца.", "keywords": "нет, земля, солнца"},
    {"category": "dialogue", "prompt": "Диалог до этого момента: Пользователь: Меня зовут Анна. Ассистент: Приятно познакомиться! Пользователь: Как меня зовут?", "expected": "Анна.", "keywords": "анна"},
    {"category": "negation", "prompt": "Не говори, что собака — дикое животное. Что это за животное?", "expected": "Собака — домашнее животное.", "keywords": "собака, домашнее, животное"},
    {"category": "negation", "prompt": "Я не хочу длинный ответ. Что такое кошка? Ответь кратко.", "expected": "Кошка — домашнее животное.", "keywords": "кошка, домашнее, животное"},
    {"category": "context", "prompt": "Прочитай заметку: в городе есть парк, музей, река, школа, библиотека и вокзал. В конце заметки указано: столица Франции — Париж. Вопрос: какая столица Франции?", "expected": "Париж.", "keywords": "париж"},
    {"category": "context", "prompt": "В длинной записи упоминались разные числа: 17, 42, 81, 96, 108. Последняя важная запись: кодовое слово — ОРХИДЕЯ. Какое кодовое слово?", "expected": "ОРХИДЕЯ.", "keywords": "орхидея"},
    {"category": "continuation", "prompt": "Продолжи фразу: Солнце даёт нам свет и...", "expected": "тепло.", "keywords": "тепло"},
    {"category": "instruction", "prompt": "Ответь одним словом: какого цвета снег?", "expected": "Белый.", "keywords": "белый"},
]


def run_cases(runtime: BrainRuntime, cases: list[dict[str, Any]], threshold: float = 0.55):
    rows = []
    for case in cases:
        output = runtime.generate(case["prompt"], getattr(runtime, "system_prompt", ""), max_tokens=60, greedy=True)
        rows.append({"category": case.get("category", "custom"), "prompt": case["prompt"], "expected": case["expected"],
                     "output": output, **score_answer(output, case["expected"], case.get("keywords", ""), threshold)})
    avg = sum(row["score"] for row in rows) / max(1, len(rows))
    return {"results": rows, "avg": avg, "passRate": sum(row["pass"] for row in rows) / max(1, len(rows))}


def _optimizer_for(brain: dict[str, Any], model: TorchBrainModel, device: torch.device, lr: float):
    # Fused Adam batches optimizer work into fewer CUDA kernel launches. Fall back
    # to foreach/standard Adam on older or unsupported PyTorch builds.
    if device.type == "cuda":
        try:
            opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999),
                                   eps=1e-8, fused=True)
        except (TypeError, RuntimeError):
            opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999),
                                   eps=1e-8, foreach=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999),
                               eps=1e-8, foreach=device.type == "cpu")
    load_adam_state(brain["model"], model, opt, device)
    return opt


def _save_checkpoint(brain: dict[str, Any], model: TorchBrainModel, optimizer: torch.optim.Optimizer,
                     path: Path, updates: int, train_loss: float, val_loss: Optional[float], lr: float):
    export_runtime(brain, model, optimizer, updates, train_loss, val_loss, lr)
    save_brain(path, brain)


def _release_exported_weights(brain: dict[str, Any], model: TorchBrainModel):
    data = brain["model"]
    for key in model.keys:
        data[key] = None
    data["m"], data["vAdam"] = {}, {}


def train_model(brain: dict[str, Any], paths: list[Path], memory_records: list[dict[str, Any]],
                config: dict[str, Any], stop_event, callback: Callable[[dict[str, Any]], None],
                cases: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    validate_brain(brain)
    paths = list(paths)
    cases = cases or []
    mode = config.get("mode", "auto")
    if mode == "smart" and not cases:
        raise ValueError("Для SMART-режима нужен хотя бы один Eval-эталон.")
    preparation_started = time.monotonic()
    callback({"type": "log", "text": "Сканирую данные и считаю частоты токенов..."})
    stats, val_sample = scan_dataset(paths, memory_records, brain)
    if mode == "auto" and not val_sample:
        raise ValueError("Для AUTO-режима не получено validation-примеров. Добавь минимум пять записей одного типа (лучше 10+), чтобы выделить контрольную выборку.")
    oov_before = stats["unknown"] / max(1, stats["tokens"])
    added = extend_vocab(brain, stats["token_counts"]) if config.get("extend_vocab", True) else 0
    if added:
        callback({"type": "log", "text": f"Словарь расширен: +{added} токенов. Итого {len(brain['vocab']):,}."})
    # Validation samples were retained as token strings during scanning.
    # Map them only after vocabulary extension, so newly added words are not
    # incorrectly scored as <unk> in validation loss.
    token_to_id = {token: i for i, token in enumerate(brain["vocab"])}
    val_sample = [
        ([token_to_id.get(token, 1) for token in row], token_to_id.get(target, 1), weight)
        for row, target, weight in val_sample
    ]
    callback({"type": "prepared", "stats": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items() if k != "token_counts"},
              "oov_before": oov_before, "vocab_added": added, "validation_sample": len(val_sample)})
    device = choose_device(config.get("device", "auto"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    data = brain["model"]
    runtime_model = TorchBrainModel(data, device)
    lr = float(config.get("learning_rate", brain.get("training", {}).get("learningRate", 0.001)) or 0.001)
    optimizer = _optimizer_for(brain, runtime_model, device, lr)
    amp_dtype = None
    scaler = None
    if device.type == "cuda" and config.get("mixed_precision", True):
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if amp_dtype == torch.float16:
            scaler = torch.amp.GradScaler("cuda")

    workers = max(0, min(int(config.get("loader_workers", 0)), max(0, (os.cpu_count() or 2) - 1)))
    use_dynamic_stream = mode == "smart" and config.get("drill", False)
    if use_dynamic_stream:
        callback({"type": "log", "text": "SMART DRILL использует потоковый режим, чтобы новые эталоны попадали в следующие эпохи."})
        dataset = ExampleStream(paths, memory_records, brain["vocab"], int(data["contextSize"]), int(config.get("shuffle_buffer", 1024)))
        loader_args = {"dataset": dataset, "batch_size": max(1, min(int(config.get("batch_size", 256)), 2048)),
                       "num_workers": 0, "pin_memory": device.type == "cuda", "drop_last": False,
                       "collate_fn": collate_examples}
    else:
        cache_root = Path(config.get("cache_dir") or (Path(config.get("output", "brainlab-current.json")).parent / ".brainlab-cache"))
        dataset = build_cached_dataset(
            paths, memory_records, brain["vocab"], int(data["contextSize"]),
            int(stats["train_examples"]), cache_root,
            progress=lambda message: callback({"type": "log", "text": message}),
        )
        loader_args = {"dataset": dataset, "batch_size": max(1, min(int(config.get("batch_size", 256)), 2048)),
                       "num_workers": workers, "pin_memory": device.type == "cuda", "drop_last": False,
                       "sampler": ChunkShuffleSampler(dataset)}
    if workers:
        loader_args.update({"persistent_workers": True, "prefetch_factor": 4})
    loader = DataLoader(**loader_args)
    preparation_elapsed = max(0.0, time.monotonic() - preparation_started)

    time_budget = max(0.1, float(config.get("minutes", 20)) * 60)
    max_examples = max(0, int(config.get("max_examples", 1000000)))
    eval_every = max(50, int(config.get("eval_every", 1000)))
    patience = max(1, int(config.get("patience", 8)))
    min_delta = max(0.0, float(config.get("min_delta", 0.0005)))
    target_score = max(0.0, min(1.0, float(config.get("target_score", 0.9))))
    threshold = max(0.0, min(1.0, float(config.get("pass_threshold", 0.55))))
    checkpoint_path = Path(config.get("output", "brainlab-current.json"))
    best_path = checkpoint_path.with_name(checkpoint_path.stem + "-best" + checkpoint_path.suffix)
    autosave_path = Path(config.get("autosave", checkpoint_path.with_name("autosave-brain.json")))
    initial_step = int(data.get("t", 0) or 0)
    started = time.monotonic()
    last_checkpoint = started
    epoch = updates = examples_seen = since_eval = 0
    loss_sum = loss_weight = ema_loss = 0.0
    # Keep per-step loss statistics on the GPU; calling .item() every batch
    # forces a CUDA synchronization and leaves the GPU idle between steps.
    pending_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    pending_weight_sum = torch.zeros((), device=device, dtype=torch.float32)
    pending_examples = 0
    ema_loss_tensor = None
    best_val = float("inf")
    best_score = -1.0
    best_fallback_loss = float("inf")
    no_improve = 0
    last_eval_rows = []
    drilled_prompts: set[str] = set()
    stop_reason = ""
    runtime_model.train()
    callback({"type": "log", "text": f"Устройство: {device}" + (f" · {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "")})
    trainable_parameters = sum(parameter.numel() for parameter in runtime_model.params.values())
    callback({"type": "log", "text": f"Архитектура: {data['architecture']} · параметры {trainable_parameters:,} · batch {loader_args['batch_size']} · лимит {config.get('minutes',20)} мин."})
    callback({"type": "log", "text": f"Датасет: {stats['records']:,} записей · train {stats['train_records']:,} · val {stats['validation_records']:,} · examples ≈ {stats['train_examples']:,} · OOV до расширения {oov_before:.1%} · битых строк {stats['malformed_lines']:,}"})
    try:
        # Keep an older best checkpoint safe but prevent it from being mistaken for
        # the best result of this new run.
        if best_path.exists():
            backup_path = best_path.with_name(best_path.stem + "-previous" + best_path.suffix)
            suffix_index = 1
            while backup_path.exists():
                backup_path = best_path.with_name(best_path.stem + f"-previous-{suffix_index}" + best_path.suffix)
                suffix_index += 1
            best_path.replace(backup_path)
            callback({"type": "log", "text": f"Предыдущий BEST сохранён отдельно: {backup_path.name}"})
        # Keep the Python-list checkpoint intact until every preparation step succeeds.
        for key in runtime_model.keys:
            data[key] = None
        data["m"], data["vAdam"] = {}, {}
        while not stop_event.is_set() and time.monotonic() - started < time_budget and (not max_examples or examples_seen < max_examples):
            epoch += 1
            epoch_count = 0
            for inputs, targets, weights in loader:
                if stop_event.is_set():
                    stop_reason = "user"
                    break
                if time.monotonic() - started >= time_budget:
                    stop_reason = "budget"
                    break
                if max_examples and examples_seen >= max_examples:
                    stop_reason = "max_examples"
                    break
                if max_examples and examples_seen + len(targets) > max_examples:
                    keep = max_examples - examples_seen
                    inputs, targets, weights = inputs[:keep], targets[:keep], weights[:keep]
                inputs = inputs.to(device=device, dtype=torch.long, non_blocking=True)
                targets = targets.to(device=device, dtype=torch.long, non_blocking=True)
                weights = weights.to(device=device, dtype=torch.float32, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if amp_dtype:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = runtime_model(inputs)
                        each = F.cross_entropy(logits.float(), targets, reduction="none")
                        loss = (each * weights).sum() / weights.sum().clamp_min(1e-6)
                else:
                    logits = runtime_model(inputs)
                    each = F.cross_entropy(logits, targets, reduction="none")
                    loss = (each * weights).sum() / weights.sum().clamp_min(1e-6)
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(runtime_model.parameters(), 5.0, foreach=device.type in {"cpu", "cuda"})
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                n = int(targets.shape[0])
                examples_seen += n
                epoch_count += n
                since_eval += n
                updates += 1
                detached_loss = loss.detach()
                batch_weight = weights.sum()
                pending_loss_sum.add_(detached_loss * batch_weight)
                pending_weight_sum.add_(batch_weight)
                pending_examples += n
                if ema_loss_tensor is None:
                    ema_loss_tensor = detached_loss
                else:
                    ema_loss_tensor = ema_loss_tensor + (detached_loss - ema_loss_tensor) * min(1.0, n / max(1, examples_seen))
                now = time.monotonic()
                if since_eval >= eval_every or now - last_checkpoint >= 60:
                    if pending_examples:
                        loss_sum += float(pending_loss_sum.item())
                        loss_weight += float(pending_weight_sum.item())
                        pending_loss_sum.zero_()
                        pending_weight_sum.zero_()
                        pending_examples = 0
                    ema_loss = float(ema_loss_tensor.item()) if ema_loss_tensor is not None else 0.0
                    val_loss = evaluate_model(runtime_model, val_sample, device)
                    case_result = None
                    if mode == "smart" and cases:
                        old_vocab = brain["vocab"]
                        runtime = RuntimeFromModel(runtime_model, old_vocab, device)
                        runtime.system_prompt = brain.get("settings", {}).get("systemPrompt", "")
                        case_result = run_cases(runtime, cases, threshold)
                        last_eval_rows = case_result["results"]
                        if config.get("drill", False):
                            probability = max(0.05, min(0.60, float(config.get("drill_probability", 0.20))))
                            for row in case_result["results"]:
                                prompt = row["prompt"]
                                if not row["pass"] and prompt not in drilled_prompts and random.random() < probability:
                                    drill_record = normalize_record({"type": "qa", "user": prompt, "assistant": row["expected"], "weight": 1.5})
                                    if drill_record:
                                        dataset.records.append(drill_record)
                                        drilled_prompts.add(prompt)
                                        callback({"type": "log", "text": f"SMART DRILL: эталон добавлен в дообучение: {prompt[:72]}"})
                    mean_loss = loss_sum / max(1, loss_weight)
                    metric = case_result["avg"] if case_result else (1.0 / (1.0 + val_loss) if val_loss is not None else -mean_loss)
                    improved = (
                        (bool(case_result) and metric > best_score + min_delta)
                        or (not case_result and val_loss is not None and val_loss < best_val - min_delta)
                        or (not case_result and val_loss is None and mean_loss < best_fallback_loss - min_delta)
                    )
                    if improved:
                        if case_result:
                            best_score = metric
                        elif val_loss is not None:
                            best_val = val_loss
                        else:
                            best_fallback_loss = mean_loss
                        no_improve = 0
                    else:
                        no_improve += 1
                    # Save a resumable current checkpoint at every evaluation, not only on improvements.
                    _save_checkpoint(brain, runtime_model, optimizer, checkpoint_path, updates, mean_loss, val_loss, lr)
                    copy_brain_file(checkpoint_path, autosave_path)
                    if improved:
                        copy_brain_file(checkpoint_path, best_path)
                    _release_exported_weights(brain, runtime_model)
                    progress_elapsed = max(1e-6, time.monotonic() - started)
                    callback({"type": "progress", "examples": examples_seen, "updates": updates, "epoch": epoch,
                              "speed": examples_seen / progress_elapsed, "elapsed": progress_elapsed, "train_loss": mean_loss,
                              "ema": ema_loss, "val_loss": val_loss, "lr": lr, "best_val": best_val,
                              "best_score": best_score, "no_improve": no_improve, "device": str(device)})
                    if config.get("adaptive_lr") and no_improve >= max(2, patience // 2):
                        lr = max(1e-6, lr * 0.7)
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                        no_improve = 0
                        callback({"type": "log", "text": f"Плато: learning rate снижен до {lr:.6g}"})
                    if mode != "manual" and config.get("early_stop", True) and no_improve >= patience:
                        stop_reason = "patience"
                        break
                    if mode == "smart" and case_result and case_result["avg"] >= target_score:
                        stop_reason = "target_score"
                        break
                    since_eval = 0
                    last_checkpoint = now
            if stop_reason:
                break
            if epoch_count == 0:
                raise RuntimeError("Датасет не выдал train-примеров. Проверь формат файлов и разбиение.")
    except KeyboardInterrupt:
        stop_reason = "interrupt"
    except Exception:
        # Restore Python-list weights and optimizer moments before the GUI receives the error.
        if pending_examples:
            loss_sum += float(pending_loss_sum.item())
            loss_weight += float(pending_weight_sum.item())
            pending_loss_sum.zero_()
            pending_weight_sum.zero_()
            pending_examples = 0
        current_loss = loss_sum / max(1, loss_weight)
        _save_checkpoint(brain, runtime_model, optimizer, checkpoint_path, updates, current_loss, None, lr)
        copy_brain_file(checkpoint_path, autosave_path)
        raise

    if not stop_reason:
        if stop_event.is_set():
            stop_reason = "user"
        elif max_examples and examples_seen >= max_examples:
            stop_reason = "max_examples"
        else:
            stop_reason = "budget"
    if pending_examples:
        loss_sum += float(pending_loss_sum.item())
        loss_weight += float(pending_weight_sum.item())
        pending_loss_sum.zero_()
        pending_weight_sum.zero_()
        pending_examples = 0
    mean_loss = loss_sum / max(1, loss_weight)
    val_loss = evaluate_model(runtime_model, val_sample, device)
    _save_checkpoint(brain, runtime_model, optimizer, checkpoint_path, updates, mean_loss, val_loss, lr)
    copy_brain_file(checkpoint_path, autosave_path)
    elapsed = max(1e-6, time.monotonic() - started)
    callback({"type": "finished", "reason": stop_reason, "examples": examples_seen, "updates": updates,
              "epoch": epoch, "speed": examples_seen / elapsed, "elapsed": elapsed,
              "train_loss": mean_loss, "val_loss": val_loss, "best_val": best_val,
              "preparation_elapsed": preparation_elapsed, "total_elapsed": max(1e-6, time.monotonic() - preparation_started),
              "best_score": best_score, "output": str(checkpoint_path), "best_output": str(best_path)})
    return brain


class RuntimeFromModel(BrainRuntime):
    def __init__(self, model: TorchBrainModel, vocab: list[str], device: torch.device):
        self.device = device
        self.model = model.eval()
        self.vocab = vocab
        self.token_to_id = {token: i for i, token in enumerate(vocab)}
        self.system_prompt = ""


def train_correction(brain: dict[str, Any], prompt: str, answer: str, updates: int = 8, learning_rate: float = 0.0002,
                     device_name: str = "cpu") -> tuple[bool, str]:
    record = normalize_record({"type": "qa", "user": prompt, "assistant": answer})
    if not record:
        return False, "Пустая коррекция"
    # Correction runs against the current vocabulary. Unknown words map to <unk>;
    # the Brain JSON is not mutated until the candidate update has passed its loss guard.
    device = choose_device(device_name)
    model = TorchBrainModel(brain["model"], device)
    opt = _optimizer_for(brain, model, device, learning_rate)
    examples = list(make_examples(record, {t: i for i, t in enumerate(brain["vocab"])}, int(brain["model"]["contextSize"])))
    model.train()
    before = None
    x = torch.tensor([v[0] for v in examples], dtype=torch.long, device=device)
    y = torch.tensor([v[1] for v in examples], dtype=torch.long, device=device)
    with torch.no_grad():
        before = float(F.cross_entropy(model(x), y).item())
    for _ in range(max(4, min(32, int(updates)))):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=device.type in {"cpu", "cuda"})
        opt.step()
    model.eval()
    with torch.no_grad():
        after = float(F.cross_entropy(model(x), y).item())
    if not math.isfinite(after) or after > before * 1.15:
        return False, f"Коррекция отменена: loss вырос с {before:.4f} до {after:.4f}"
    export_runtime(brain, model, opt, max(4, min(32, int(updates))), after, None, learning_rate)
    return True, f"Коррекция применена: loss {before:.4f} → {after:.4f}"


def analyze_text(text: str) -> dict[str, Any]:
    tokens = tokenize(text)
    words = [token for token in tokens if re.fullmatch(r"[a-zа-яё0-9]+", token, re.IGNORECASE)]
    low = text.lower()
    negations = [word for word in ("не", "ни", "нет", "никогда", "ничего", "никак", "нельзя") if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", low)]
    intents = []
    if "?" in text or any(x in low for x in ("что такое", "кто такой", "почему", "зачем", "как ", "сколько", "где ", "когда")):
        intents.append("question")
    if any(x in low for x in ("пожалуйста", "можешь", "помоги", "сделай", "расскажи", "объясни", "напиши")):
        intents.append("request")
    if any(x in low for x in ("привет", "здравствуй", "добрый день", "доброе утро")):
        intents.append("greeting")
    if any(x in low for x in ("спасибо", "благодарю")):
        intents.append("thanks")
    positive = ("хорош", "отлич", "люблю", "спасибо", "класс", "здорово", "рад")
    negative = ("плох", "ужас", "ненавиж", "бесит", "туп", "ошиб", "сломал", "не работает")
    sentiment = sum(low.count(x) for x in positive) - sum(low.count(x) for x in negative)
    colloquial_terms = ("бля", "блин", "хз", "чё", "че", "кароч", "короч", "лол", "кек", "имхо", "изи", "жесть")
    colloquial = [term for term in colloquial_terms if term in low]
    sarcasm_terms = ("ага, конечно", "ну да", "как же", "прекрасно просто", "гениально")
    sarcasm = any(term in low for term in sarcasm_terms) or ('"' in text and "!" in text)
    stop = {"это", "как", "что", "кто", "где", "когда", "почему", "зачем", "или", "для", "при", "под", "над",
            "так", "вот", "там", "тут", "его", "ее", "они", "она", "оно", "мы", "вы", "мне", "тебя", "меня",
            "the", "and", "for", "with", "that", "this"}
    salient = [(word, count) for word, count in Counter(w for w in words if len(w) > 2 and w not in stop).most_common(12)]
    return {
        "tokens": len(tokens), "words": len(words), "negations": negations, "intents": intents,
        "sentiment": "positive" if sentiment > 0 else "negative" if sentiment < 0 else "neutral",
        "sentiment_score": sentiment, "colloquial": colloquial, "possible_sarcasm": sarcasm,
        "salient_words": salient,
    }


def preference_self_test() -> dict[str, Any]:
    checks = []
    profile = {"preferences": {}, "pending": {}}
    preference_update(profile, "Отвечай короче")
    checks.append(("одного сигнала недостаточно", profile["preferences"].get("verbosity") is None))
    preference_update(profile, "Отвечай короче")
    checks.append(("два сигнала включают краткость", profile["preferences"].get("verbosity") == "short"))
    preference_update(profile, "Теперь отвечай подробнее")
    checks.append(("один конфликтующий сигнал не переключает профиль", profile["preferences"].get("verbosity") == "short"))
    preference_update(profile, "Расскажи подробнее, пожалуйста")
    checks.append(("два сигнала переключают подробность", profile["preferences"].get("verbosity") == "detailed"))
    preference_update(profile, "Без эмодзи")
    checks.append(("один сигнал об эмодзи не активирует настройку", profile["preferences"].get("emoji") is None))
    preference_update(profile, "Не используй эмодзи")
    checks.append(("два сигнала отключают эмодзи", profile["preferences"].get("emoji") == "none"))
    return {"passed": sum(ok for _, ok in checks), "total": len(checks), "checks": checks}


def preference_update(profile: dict[str, Any], message: str) -> bool:
    low = message.lower().replace("ё", "е")
    signals: dict[str, str] = {}
    if re.search(r"(отвечай|пиши|говори|делай).{0,35}(короче|кратко|сжато)|(слишком длинно|много текста|сократи ответ|покороче)", low):
        signals["verbosity"] = "short"
    elif re.search(r"(отвечай|пиши|объясняй|расскажи).{0,35}(подробнее|развернуто|детальнее)|(добавь деталей|не хватает подробност)", low):
        signals["verbosity"] = "detailed"
    if re.search(r"(без эмодзи|без смайлик|не используй эмодзи|не ставь эмодзи)", low):
        signals["emoji"] = "none"
    elif re.search(r"(добавляй эмодзи|используй эмодзи|с эмодзи|со смайликами)", low):
        signals["emoji"] = "some"

    changed = False
    prefs = profile.setdefault("preferences", {})
    pending = profile.setdefault("pending", {})
    for field, desired in signals.items():
        if prefs.get(field, "normal") == desired:
            continue
        item = pending.get(field, {})
        if isinstance(item, dict) and item.get("value") == desired:
            item["count"] = min(2, int(item.get("count", 0)) + 1)
        else:
            item = {"value": desired, "count": 1}
        if item["count"] >= 2:
            prefs[field] = desired
            pending.pop(field, None)
            changed = True
        else:
            pending[field] = item
    return changed


def apply_preferences(prompt: str, profile: dict[str, Any]) -> str:
    prefs = profile.get("preferences", {})
    if prefs.get("verbosity") == "short":
        prompt += "\nОтвечай кратко, без лишних вступлений."
    elif prefs.get("verbosity") == "detailed":
        prompt += "\nОбъясняй подробнее, добавляй полезные детали."
    if prefs.get("emoji") == "none":
        prompt += "\nНе используй эмодзи."
    elif prefs.get("emoji") == "some":
        prompt += "\nИногда добавляй уместные эмодзи."
    return prompt


def strip_emoji(text: str) -> str:
    return "".join(ch for ch in text if not (ord(ch) >= 0x1F000 or 0x2600 <= ord(ch) <= 0x27BF))
