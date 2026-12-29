#!/usr/bin/env python3
"""PyTorch compute engine for ScratchAiLearnAddition Transformer v4 (Brain format v5).

Export a Brain v5 JSON from Brain Lab, train it against a local dataset folder,
then import the generated JSON back into the HTML app.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch
from torch import nn
from brain_engine import validate_brain as validate_shared_brain
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

try:
    import ijson  # type: ignore
except ImportError:
    ijson = None

SUPPORTED = {".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt"}
SPECIAL = ("<pad>", "<unk>", "<eos>", "<user>", "<assistant>")
TOKEN_RE = re.compile(r"<user>|<assistant>|[a-zа-яё0-9]+|[^\s\w]|_", re.IGNORECASE | re.UNICODE)
TEXT_HEADERS = {
    "text", "sentence", "content", "body", "joke", "jokes", "joke_text", "text_ru",
    "anecdote", "anekdot", "story", "quote", "текст", "анекдот", "шутка", "шутки", "содержание",
}
QUESTION_HEADERS = {"q", "question", "user", "prompt", "input", "instruction", "вопрос"}
ANSWER_HEADERS = {"a", "answer", "assistant", "response", "output", "completion", "ответ"}


def tokenize(text: Any) -> list[str]:
    raw = str(text or "").lower()
    raw = re.sub(r"<(pad|unk|eos|user|assistant)>", lambda match: "‹" + match.group(1) + "›", raw)
    return TOKEN_RE.findall(raw)


def dialogue_weight(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(number) or number <= 0:
        return 1.0
    return max(0.25, min(5.0, number))


def _first_string(item: dict[str, Any], keys: Iterable[str]) -> Optional[str]:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str):
            return value
    return None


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

    text = _first_string(item, ("text", "sentence"))
    has_pair = any(item.get(k) for k in ("user", "prompt", "q", "question"))
    if (raw_type in {"text", "sentence", "fact", "plain"} or (text and not has_pair)) and text:
        text = text.strip()[:10000]
        return {"type": "text", "text": text, "weight": weight, "category": "text"} if text else None

    user = _first_string(item, ("user", "prompt", "input", "q", "question"))
    assistant = _first_string(item, ("assistant", "response", "output", "a", "answer"))
    if not user or not assistant or not user.strip() or not assistant.strip():
        return None
    user, assistant = user.strip()[:10000], assistant.strip()[:10000]
    is_edge = raw_type == "edge" or category in {"edge", "insult", "profanity", "provocation"}
    kind = "edge" if is_edge else "qa"
    return {"type": kind, "user": user, "assistant": assistant, "weight": weight, "category": category or kind}


def is_validation_record(record: dict[str, Any]) -> bool:
    body = record.get("text", "") if record["type"] == "text" else record.get("user", "") + "\u241f" + record.get("assistant", "")
    source = unicodedata.normalize("NFKC", record.get("type", "qa") + "\0" + body).strip().lower()
    # Match the browser's FNV-1a hash over JavaScript UTF-16 code units.
    encoded = source.encode("utf-16-le", errors="surrogatepass")
    value = 2166136261
    for offset in range(0, len(encoded), 2):
        unit = encoded[offset] | (encoded[offset + 1] << 8)
        value ^= unit
        value = (value * 16777619) & 0xFFFFFFFF
    return (value % 100) < 10


def record_tokens(record: dict[str, Any]) -> list[str]:
    if record["type"] == "text":
        return ["<assistant>", *tokenize(record["text"]), "<eos>"]
    return ["<user>", *tokenize(record["user"]), "<assistant>", *tokenize(record["assistant"]), "<eos>"]


def examples_from_record(record: dict[str, Any], token_to_id: dict[str, int], context: int):
    tokens = record_tokens(record)
    ids = [token_to_id.get(token, 1) for token in tokens]
    assistant_id = token_to_id.get("<assistant>")
    if assistant_id is None:
        raise ValueError("В словаре мозга нет токена <assistant>")
    start = len(ids) - 1 - ids[::-1].index(assistant_id) + 1
    weight = record["weight"]
    for target_index in range(start, len(ids)):
        row = ids[max(0, target_index - context):target_index]
        if len(row) < context:
            row = [0] * (context - len(row)) + row
        yield row, ids[target_index], weight


def _iter_json_items(path: Path) -> Iterator[Any]:
    if ijson is None:
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            records = data.get("records", data.get("dialogs"))
            if isinstance(records, list):
                yield from records
            else:
                raise ValueError(f"{path.name}: ожидается JSON-массив или поле records/dialogs")
        else:
            raise ValueError(f"{path.name}: неподдерживаемая структура JSON")
        return

    with path.open("rb") as stream:
        array_prefix = None
        for prefix, event, _value in ijson.parse(stream):
            if event == "start_array" and prefix in ("", "records", "dialogs"):
                array_prefix = "item" if prefix == "" else prefix + ".item"
                break
    if array_prefix is None:
        raise ValueError(f"{path.name}: ожидается JSON-массив или поле records/dialogs")
    with path.open("rb") as stream:
        yield from ijson.items(stream, array_prefix)


def _dictreader_records(path: Path) -> Iterator[Any]:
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
            normalized = {str(k or "").strip().lower().lstrip("\ufeff"): v for k, v in row.items() if k}
            text_key = next((k for k in normalized if k in TEXT_HEADERS), None)
            q_key = next((k for k in normalized if k in QUESTION_HEADERS), None)
            a_key = next((k for k in normalized if k in ANSWER_HEADERS), None)
            if text_key:
                yield {
                    "type": normalized.get("type", "text"), "text": normalized.get(text_key),
                    "category": normalized.get("category", "text"),
                    "weight": normalized.get("weight", normalized.get("priority", 1)),
                    "relevance": normalized.get("relevance"),
                }
            elif q_key and a_key:
                yield {
                    "type": normalized.get("type", "qa"), "user": normalized.get(q_key),
                    "assistant": normalized.get(a_key), "category": normalized.get("category", "qa"),
                    "weight": normalized.get("weight", normalized.get("priority", 1)),
                    "relevance": normalized.get("relevance"),
                }
            elif len([v for v in normalized.values() if v and str(v).strip()]) == 1:
                value = next(str(v).strip() for v in normalized.values() if v and str(v).strip())
                yield {"type": "text", "text": value}


def iter_records(path: Path, byte_range: Optional[tuple[int, int]] = None) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson", ".txt"}:
        size = path.stat().st_size
        start, end = byte_range or (0, size)
        with path.open("rb") as stream:
            if start > 0:
                stream.seek(start - 1)
                if stream.read(1) != b"\\n":
                    stream.readline()
            else:
                stream.seek(0)
            while stream.tell() < end:
                raw = stream.readline()
                if not raw:
                    break
                if suffix == ".txt":
                    raw_text = raw.decode("utf-8", errors="replace").strip("\r\n\ufeff ")
                    candidate = {"type": "text", "text": raw_text}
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
        for candidate in _dictreader_records(path):
            record = normalize_record(candidate)
            if record:
                yield record
        return

    if suffix == ".json":
        for candidate in _iter_json_items(path):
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
        raise FileNotFoundError(f"Не найдена папка или файл датасета: {value}")
    paths = sorted(p for p in value.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not paths:
        raise ValueError("В выбранной папке нет CSV, TSV, TXT, JSONL, NDJSON или JSON файлов")
    if len(paths) > 1000:
        raise ValueError("Слишком много файлов: максимум 1000")
    return paths


def scan_dataset(paths: list[Path], token_to_id: dict[str, int], context: int, max_validation_examples: int = 2048):
    stats = {"records": 0, "train_records": 0, "validation_records": 0, "examples": 0, "validation_examples": 0, "unknown": 0, "tokens": 0, "malformed_lines": 0}
    validation_sample: list[tuple[list[int], int, float]] = []
    rng = random.Random(0x51A7C0DE)
    for path in paths:
        print(f"[scan] {path.name}", flush=True)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            try:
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
                            continue
                        _consume_record(record, token_to_id, context, stats, validation_sample, max_validation_examples, rng)
            except OSError as exc:
                raise RuntimeError(f"Не удалось прочитать {path}: {exc}") from exc
        else:
            for record in iter_records(path):
                _consume_record(record, token_to_id, context, stats, validation_sample, max_validation_examples, rng)
    if not stats["train_records"]:
        raise ValueError("После разбивки train/validation не осталось обучающих записей")
    if not stats["examples"]:
        raise ValueError("Не удалось получить ни одного обучающего примера")
    return stats, validation_sample


def _consume_record(record, token_to_id, context, stats, validation_sample, max_validation_examples, rng):
    stats["records"] += 1
    validation = is_validation_record(record)
    stats["validation_records" if validation else "train_records"] += 1
    tokens = record_tokens(record)
    stats["tokens"] += len(tokens)
    stats["unknown"] += sum(1 for token in tokens if token not in token_to_id)
    if validation:
        for example in examples_from_record(record, token_to_id, context):
            stats["validation_examples"] += 1
            if len(validation_sample) < max_validation_examples:
                validation_sample.append(example)
            else:
                pick = rng.randrange(stats["validation_examples"])
                if pick < max_validation_examples:
                    validation_sample[pick] = example
    else:
        assistant_id = token_to_id.get("<assistant>", 4)
        ids = [token_to_id.get(token, 1) for token in tokens]
        start = len(ids) - 1 - ids[::-1].index(assistant_id) + 1
        stats["examples"] += max(0, len(ids) - start)


class BrainExampleStream(IterableDataset):
    def __init__(self, paths: list[Path], token_to_id: dict[str, int], context: int, shuffle_buffer: int = 4096):
        super().__init__()
        self.paths = [str(p) for p in paths]
        self.token_to_id = token_to_id
        self.context = context
        self.shuffle_buffer = max(256, shuffle_buffer)
        self._epoch = 0

    def __iter__(self):
        info = get_worker_info()
        worker_id = info.id if info else 0
        worker_count = info.num_workers if info else 1
        self._epoch += 1
        rng = random.Random((torch.initial_seed() + worker_id * 7919 + self._epoch * 104729) & 0xFFFFFFFF)
        paths = [Path(p) for p in self.paths]
        selected: list[tuple[Path, Optional[tuple[int, int]]]] = []
        if worker_count <= 1:
            selected = [(p, None) for p in paths]
        elif len(paths) >= worker_count:
            selected = [(p, None) for p in paths[worker_id::worker_count]]
        else:
            for path in paths:
                if path.suffix.lower() in {".jsonl", ".ndjson", ".txt"}:
                    size = path.stat().st_size
                    start = size * worker_id // worker_count
                    end = size * (worker_id + 1) // worker_count
                    selected.append((path, (start, end)))
                elif worker_id == 0:
                    selected.append((path, None))

        buffer: list[tuple[list[int], int, float]] = []
        for path, byte_range in selected:
            for record in iter_records(path, byte_range):
                if is_validation_record(record):
                    continue
                for example in examples_from_record(record, self.token_to_id, self.context):
                    if len(buffer) < self.shuffle_buffer:
                        buffer.append(example)
                    else:
                        index = rng.randrange(len(buffer))
                        yield buffer[index]
                        buffer[index] = example
        rng.shuffle(buffer)
        yield from buffer


def collate_examples(batch):
    inputs = torch.tensor([item[0] for item in batch], dtype=torch.long)
    targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
    weights = torch.tensor([item[2] for item in batch], dtype=torch.float32)
    return inputs, targets, weights


class QueryStateTransformerV4(nn.Module):
    """Tensorized counterpart of Brain v5's transformer-mh-v1 forward pass."""
    def __init__(self, model_data: dict[str, Any], device: torch.device):
        super().__init__()
        self.heads = int(model_data["heads"])
        self.layers = int(model_data["layerCount"])
        self.context = int(model_data["contextSize"])
        self.embedding = int(model_data["embeddingSize"])
        self.hidden = int(model_data["hiddenSize"])
        self.vocab = int(model_data["vocabSize"])
        self.head_dim = self.embedding // self.heads
        keys = ["embeddings", "positionEmbeddings"]
        for layer in range(self.layers):
            suffix = str(layer)
            keys += ["Wq" + suffix, "Wk" + suffix, "Wv" + suffix, "Wo" + suffix]
            keys += ["Wff1_" + suffix, "bff1_" + suffix, "Wff2_" + suffix, "bff2_" + suffix]
        keys += ["Wout", "bout"]
        self.parameter_keys = keys
        self.params = nn.ParameterDict({
            key: nn.Parameter(torch.tensor(model_data[key], dtype=torch.float32, device=device))
            for key in keys
        })

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        p = self.params
        batch, context = token_ids.shape
        x = F.embedding(token_ids, p["embeddings"]) + p["positionEmbeddings"].unsqueeze(0)
        active = token_ids.ne(0)
        empty_rows = ~active.any(dim=1)
        if empty_rows.any():
            active = active.clone()
            active[empty_rows, -1] = True

        query_state = x[:, -1, :]
        scale = 1.0 / math.sqrt(self.head_dim)
        for layer in range(self.layers):
            suffix = str(layer)
            q = (query_state @ p["Wq" + suffix]).view(batch, self.heads, self.head_dim)
            k = (x @ p["Wk" + suffix]).view(batch, context, self.heads, self.head_dim).permute(0, 2, 1, 3)
            v = (x @ p["Wv" + suffix]).view(batch, context, self.heads, self.head_dim).permute(0, 2, 1, 3)
            scores = (q.unsqueeze(2) * k).sum(dim=-1) * scale
            scores = scores.masked_fill(~active.unsqueeze(1), torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=-1)
            context_values = (attention.unsqueeze(-1) * v).sum(dim=2).reshape(batch, self.embedding)
            attention_out = context_values @ p["Wo" + suffix]
            hidden = torch.tanh(query_state + attention_out)
            ff1 = torch.tanh(hidden @ p["Wff1_" + suffix] + p["bff1_" + suffix])
            ff2 = ff1 @ p["Wff2_" + suffix] + p["bff2_" + suffix]
            query_state = torch.tanh(hidden + ff2)
        return query_state @ p["Wout"] + p["bout"]


def load_optimizer_state(brain_model, model, optimizer, device):
    moments = brain_model.get("m", {})
    variances = brain_model.get("vAdam", {})
    step = max(0, int(brain_model.get("t", 0) or 0))
    for key, parameter in model.params.items():
        if key not in moments or key not in variances:
            continue
        try:
            exp_avg = torch.as_tensor(moments[key], dtype=torch.float32, device=device)
            exp_avg_sq = torch.as_tensor(variances[key], dtype=torch.float32, device=device)
            if exp_avg.shape == parameter.shape and exp_avg_sq.shape == parameter.shape:
                optimizer.state[parameter] = {
                    "step": torch.tensor(float(step)),
                    "exp_avg": exp_avg.clone(),
                    "exp_avg_sq": exp_avg_sq.clone(),
                }
        except (TypeError, ValueError, RuntimeError):
            continue


def _zeros_like_shape(value):
    if value and isinstance(value[0], list):
        return [[0.0] * len(row) for row in value]
    return [0.0] * len(value)


def export_model_to_brain(brain, model, optimizer, updates, loss, val_loss, learning_rate):
    model_data = brain["model"]
    for key, parameter in model.params.items():
        model_data[key] = parameter.detach().to(device="cpu", dtype=torch.float32).tolist()
    moments, variances, steps = {}, {}, []
    for key, parameter in model.params.items():
        state = optimizer.state.get(parameter)
        if not state:
            moments[key] = _zeros_like_shape(model_data[key])
            variances[key] = _zeros_like_shape(model_data[key])
            continue
        moments[key] = state["exp_avg"].detach().cpu().tolist()
        variances[key] = state["exp_avg_sq"].detach().cpu().tolist()
        steps.append(int(state["step"].item()))
    model_data["m"], model_data["vAdam"] = moments, variances
    model_data["t"] = max(steps, default=int(model_data.get("t", 0) or 0))
    training = brain.setdefault("training", {})
    training["steps"] = int(training.get("steps", 0) or 0) + updates
    training["learningRate"] = learning_rate
    training["trainLoss"] = loss
    training["loss"] = loss
    if val_loss is not None:
        training["validationLoss"] = val_loss


def save_brain(path: Path, brain):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(brain, stream, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


@torch.no_grad()
def evaluate(model, examples, device, batch_size=256):
    if not examples:
        return None
    model.eval()
    total_loss, total_count = 0.0, 0
    for offset in range(0, len(examples), batch_size):
        part = examples[offset:offset + batch_size]
        inputs = torch.tensor([x[0] for x in part], dtype=torch.long, device=device)
        targets = torch.tensor([x[1] for x in part], dtype=torch.long, device=device)
        total_loss += float(F.cross_entropy(model(inputs), targets, reduction="sum").item())
        total_count += len(part)
    model.train()
    return total_loss / max(1, total_count)


def validate_brain(brain):
    validate_shared_brain(brain)
    if brain.get("format") != "ScratchAiLearnAddition.Brain" or brain.get("formatVersion") != 5:
        raise ValueError("Нужен Brain v5 (Transformer v4), экспортированный из Brain Lab")
    model = brain.get("model")
    if not isinstance(model, dict) or model.get("architecture") != "transformer-mh-v1":
        raise ValueError("Этот Python-движок пока обучает только Transformer v4")
    vocab = brain.get("vocab")
    if not isinstance(vocab, list) or len(vocab) != int(model.get("vocabSize", -1)):
        raise ValueError("Размер словаря не совпадает с vocabSize")
    for token in SPECIAL:
        if token not in vocab:
            raise ValueError(f"В словаре мозга отсутствует специальный токен {token}")
    context, embedding = int(model.get("contextSize", 0)), int(model.get("embeddingSize", 0))
    heads, layers = int(model.get("heads", 0)), int(model.get("layerCount", 0))
    if not (1 <= layers <= 4 and 1 <= heads <= 8 and embedding % heads == 0 and 1 <= context <= 64):
        raise ValueError("Некорректные размеры Transformer v4")

    keys = ["embeddings", "positionEmbeddings"]
    for layer in range(layers):
        suffix = str(layer)
        keys += ["Wq" + suffix, "Wk" + suffix, "Wv" + suffix, "Wo" + suffix]
        keys += ["Wff1_" + suffix, "bff1_" + suffix, "Wff2_" + suffix, "bff2_" + suffix]
    keys += ["Wout", "bout"]
    for key in keys:
        if key not in model or not isinstance(model[key], list):
            raise ValueError(f"В мозге отсутствует параметр {key}")
    if len(model["embeddings"]) != len(vocab):
        raise ValueError("Матрица embeddings не соответствует словарю")
    if len(model["positionEmbeddings"]) != context:
        raise ValueError("Матрица positionEmbeddings не соответствует contextSize")
    if len(model["Wout"]) != embedding or any(len(row) != len(vocab) for row in model["Wout"]):
        raise ValueError("Матрица Wout имеет неверную форму")


def choose_paths(args):
    brain_path = Path(args.brain).expanduser() if args.brain else None
    data_path = Path(args.data).expanduser() if args.data else None
    if brain_path is None or data_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception as exc:
            raise RuntimeError("Укажи --brain и --data (tkinter недоступен)") from exc
        root = tk.Tk()
        root.withdraw()
        if brain_path is None:
            selected = filedialog.askopenfilename(title="Выбери экспортированный Brain v5 JSON", filetypes=[("Brain JSON", "*.json"), ("Все файлы", "*.*")])
            if not selected:
                raise SystemExit("Файл мозга не выбран")
            brain_path = Path(selected)
        if data_path is None:
            selected = filedialog.askdirectory(title="Выбери папку датасета")
            if not selected:
                raise SystemExit("Папка датасета не выбрана")
            data_path = Path(selected)
        root.destroy()
    return brain_path, data_path


def main():
    parser = argparse.ArgumentParser(description="PyTorch compute engine for ScratchAiLearnAddition Transformer v4")
    parser.add_argument("--brain", help="Путь к экспортированному Brain v5 JSON")
    parser.add_argument("--data", help="Путь к датасету или папке с датасетами")
    parser.add_argument("--output", help="Куда сохранить обученный мозг")
    parser.add_argument("--minutes", type=float, default=40, help="Время обучения в минутах (по умолчанию 40)")
    parser.add_argument("--batch-size", type=int, default=256, help="Размер batch (по умолчанию 256)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--loader-workers", type=int, default=2, help="Фоновые читатели датасета; 0 отключает")
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-updates", type=int, default=0, help="Лимит обновлений Adam; 0 = по времени")
    parser.add_argument("--no-amp", action="store_true", help="Отключить mixed precision на CUDA")
    args = parser.parse_args()

    brain_path, data_path = choose_paths(args)
    if not brain_path.is_file():
        raise FileNotFoundError(f"Не найден файл мозга: {brain_path}")
    paths = collect_dataset_paths(data_path)
    output_path = Path(args.output).expanduser() if args.output else brain_path.with_name(brain_path.stem + "-python-trained.json")

    print("Загружаю мозг…", flush=True)
    with brain_path.open("r", encoding="utf-8-sig") as stream:
        brain = json.load(stream)
    validate_brain(brain)
    model_data, vocab = brain["model"], brain["vocab"]
    token_to_id = {token: index for index, token in enumerate(vocab)}
    context = int(model_data["contextSize"])

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA выбрана, но PyTorch её не видит. Установи CUDA-сборку PyTorch.")
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS недоступен на этом устройстве")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    print(f"Устройство: {device}" + (f" · {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""), flush=True)
    print(f"Модель: {model_data['vocabSize']:,} токенов · emb {model_data['embeddingSize']} · hidden {model_data['hiddenSize']} · heads {model_data['heads']} · blocks {model_data['layerCount']} · context {context}", flush=True)
    print(f"Файлов датасета: {len(paths)} · общий размер: {sum(p.stat().st_size for p in paths) / (1024**3):.2f} GiB", flush=True)

    preparation_started = time.monotonic()
    stats, validation_sample = scan_dataset(paths, token_to_id, context)
    oov = stats["unknown"] / max(1, stats["tokens"])
    print(
        f"Сканирование готово: {stats['records']:,} записей · train {stats['train_records']:,} · validation {stats['validation_records']:,} · "
        f"обучающих примеров ≈ {stats['examples']:,} · неизвестные токены {oov:.1%} · битые JSONL-строки {stats['malformed_lines']:,}",
        flush=True,
    )
    print(f"Validation-примеров в контрольной выборке: {len(validation_sample):,}", flush=True)

    model = QueryStateTransformerV4(model_data, device)
    learning_rate = float(args.learning_rate or brain.get("training", {}).get("learningRate", 0.001) or 0.001)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-8, foreach=True)
    load_optimizer_state(model_data, model, optimizer, device)
    amp_dtype, scaler = None, None
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if amp_dtype == torch.float16:
            scaler = torch.amp.GradScaler("cuda")
        print(f"Mixed precision: {str(amp_dtype).replace('torch.', '')}", flush=True)

    dataset = BrainExampleStream(paths, token_to_id, context, args.shuffle_buffer)
    loader_workers = max(0, min(int(args.loader_workers), max(0, (os.cpu_count() or 2) - 1)))
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": max(1, min(args.batch_size, 2048)),
        "num_workers": loader_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
        "collate_fn": collate_examples,
    }
    if loader_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(**loader_kwargs)
    preparation_elapsed = max(0.0, time.monotonic() - preparation_started)

    initial_updates = int(model_data.get("t", 0) or 0)
    start = time.monotonic()
    deadline = start + max(0.1, args.minutes * 60)
    last_report = last_checkpoint = start
    updates = examples_seen = loss_count = epoch = 0
    loss_sum = ema_loss = 0.0
    pending_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    pending_weight_sum = torch.zeros((), device=device, dtype=torch.float32)
    ema_loss_tensor = None
    best_val = math.inf
    best_path = output_path.with_name(output_path.stem + "-best" + output_path.suffix)
    model.train()

    print(f"Старт обучения: пакет {loader_kwargs['batch_size']} · лимит {args.minutes:g} мин · сохраняю в {output_path}", flush=True)
    try:
        # Do not let a previous run's best checkpoint masquerade as this run's result.
        if best_path.exists():
            backup_path = best_path.with_name(best_path.stem + "-previous" + best_path.suffix)
            suffix_index = 1
            while backup_path.exists():
                backup_path = best_path.with_name(best_path.stem + f"-previous-{suffix_index}" + best_path.suffix)
                suffix_index += 1
            best_path.replace(backup_path)
            print(f"[checkpoint] предыдущий BEST сохранён отдельно: {backup_path.name}", flush=True)
        # Preserve the exported weights until preparation is complete.
        for key in model.parameter_keys:
            model_data[key] = None
        model_data["m"], model_data["vAdam"] = {}, {}
        while time.monotonic() < deadline:
            epoch += 1
            epoch_examples = 0
            for inputs, targets, weights in loader:
                now = time.monotonic()
                if now >= deadline or (args.max_updates > 0 and updates >= args.max_updates):
                    break
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                weights = weights.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if amp_dtype is not None:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(inputs)
                        per_example = F.cross_entropy(logits.float(), targets, reduction="none")
                        loss = (per_example * weights).sum() / weights.sum().clamp_min(1e-6)
                else:
                    logits = model(inputs)
                    per_example = F.cross_entropy(logits, targets, reduction="none")
                    loss = (per_example * weights).sum() / weights.sum().clamp_min(1e-6)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.clamp_(-5.0, 5.0)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                batch_count = int(targets.shape[0])
                examples_seen += batch_count
                epoch_examples += batch_count
                updates += 1
                detached_loss = loss.detach()
                batch_weight = weights.sum()
                pending_loss_sum.add_(detached_loss * batch_weight)
                pending_weight_sum.add_(batch_weight)
                if ema_loss_tensor is None:
                    ema_loss_tensor = detached_loss
                else:
                    ema_loss_tensor = ema_loss_tensor + (detached_loss - ema_loss_tensor) * min(1.0, batch_count / max(1, examples_seen))

                now = time.monotonic()
                if now - last_report >= 5.0:
                    if pending_weight_sum.item() > 0:
                        loss_sum += float(pending_loss_sum.item())
                        loss_count += float(pending_weight_sum.item())
                        pending_loss_sum.zero_()
                        pending_weight_sum.zero_()
                    ema_loss = float(ema_loss_tensor.item()) if ema_loss_tensor is not None else 0.0
                    elapsed = max(1e-6, now - start)
                    print(
                        f"{examples_seen:,} examples · {examples_seen / elapsed:.1f} прим/с · update {initial_updates + updates:,} · "
                        f"loss {loss_sum / max(1, loss_count):.4f} · EMA {ema_loss:.4f} · epoch {epoch} · {elapsed / 60:.1f} мин",
                        flush=True,
                    )
                    last_report = now

                if now - last_checkpoint >= 60.0:
                    if pending_weight_sum.item() > 0:
                        loss_sum += float(pending_loss_sum.item())
                        loss_count += float(pending_weight_sum.item())
                        pending_loss_sum.zero_()
                        pending_weight_sum.zero_()
                    mean_loss = loss_sum / max(1, loss_count)
                    val_loss = evaluate(model, validation_sample, device)
                    export_model_to_brain(brain, model, optimizer, updates, mean_loss, val_loss, learning_rate)
                    save_brain(output_path, brain)
                    if val_loss is not None and val_loss < best_val:
                        best_val = val_loss
                        save_brain(best_path, brain)
                    print(f"[checkpoint] сохранено · train {mean_loss:.4f}" + (f" · val {val_loss:.4f}" if val_loss is not None else ""), flush=True)
                    last_checkpoint = time.monotonic()

            if epoch_examples == 0:
                raise RuntimeError("Источник данных не выдал обучающих примеров. Проверь формат и train/validation-разделение.")
            if time.monotonic() >= deadline or (args.max_updates > 0 and updates >= args.max_updates):
                break

    except KeyboardInterrupt:
        print("\nОстановка по Ctrl+C — сохраняю текущее состояние…", flush=True)
    except Exception:
        try:
            if pending_weight_sum.item() > 0:
                loss_sum += float(pending_loss_sum.item())
                loss_count += float(pending_weight_sum.item())
            emergency_loss = loss_sum / max(1, loss_count)
            export_model_to_brain(brain, model, optimizer, updates, emergency_loss, None, learning_rate)
            save_brain(output_path, brain)
        except Exception as checkpoint_error:
            print(f"[checkpoint error] Не удалось сохранить аварийный checkpoint: {checkpoint_error}", flush=True)
        raise

    if pending_weight_sum.item() > 0:
        loss_sum += float(pending_loss_sum.item())
        loss_count += float(pending_weight_sum.item())
        pending_loss_sum.zero_()
        pending_weight_sum.zero_()
    mean_loss = loss_sum / max(1, loss_count)
    val_loss = evaluate(model, validation_sample, device)
    export_model_to_brain(brain, model, optimizer, updates, mean_loss, val_loss, learning_rate)
    save_brain(output_path, brain)
    if val_loss is not None and val_loss < best_val:
        best_val = val_loss
        save_brain(best_path, brain)
    if best_val < math.inf:
        print(f"Лучший checkpoint: {best_path} · val {best_val:.4f}", flush=True)

    elapsed = max(1e-6, time.monotonic() - start)
    print("\nГОТОВО", flush=True)
    print(f"Обработано примеров: {examples_seen:,}", flush=True)
    print(f"Обновлений Adam: {updates:,}", flush=True)
    print(f"Скорость: {examples_seen / elapsed:.1f} прим/с", flush=True)
    print(f"Train loss: {mean_loss:.5f}" + (f" · validation loss: {val_loss:.5f}" if val_loss is not None else ""), flush=True)
    print(f"Время подготовки: {preparation_elapsed:.2f} с", flush=True)
    print(f"Время обучения: {elapsed:.2f} с", flush=True)
    print(f"Общее время: {preparation_elapsed + elapsed:.2f} с", flush=True)
    print(f"Файл мозга: {output_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr, flush=True)
        raise
