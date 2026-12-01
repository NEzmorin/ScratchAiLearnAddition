"""Memory-bounded readers and BrainLabsAi-compatible next-token batches."""
from __future__ import annotations

import csv
import gzip
import heapq
import json
import random
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator, TextIO

SPECIAL_TOKENS = ("<pad>", "<unk>", "<eos>", "<user>", "<assistant>")
MAX_TEXT_CHARS = 12_000

QUESTION_KEYS = ("question", "user", "prompt", "input", "instruction", "q", "вопрос")
ANSWER_KEYS = ("answer", "assistant", "response", "output", "completion", "a", "ответ")
TEXT_KEYS = ("text", "sentence", "content", "body", "message", "joke", "anecdote", "story", "текст")


def tokenize(text: str) -> list[str]:
    """Match the browser tokenizer for normal Unicode text."""
    source = str(text or "").lower()
    result: list[str] = []
    i = 0
    while i < len(source):
        if source.startswith("<user>", i):
            result.append("<user>")
            i += 6
            continue
        if source.startswith("<assistant>", i):
            result.append("<assistant>")
            i += 11
            continue
        category = unicodedata.category(source[i])
        if source[i].isspace():
            i += 1
        elif category[0] in {"L", "N"}:
            start = i
            i += 1
            while i < len(source) and unicodedata.category(source[i])[0] in {"L", "N"}:
                i += 1
            result.append(source[start:i])
        else:
            result.append(source[i])
            i += 1
    return result


def _first(item: dict, names: tuple[str, ...]):
    for name in names:
        value = item.get(name)
        if value is not None:
            return value
    return None


def _safe_weight(value: object) -> float:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        weight = 1.0
    if not (weight > 0.0):
        return 1.0
    return min(5.0, max(0.25, weight))


def normalize_item(item: object) -> dict | None:
    """Convert one dataset row into {type, user, assistant} or {type, text}.

    The Den4ikAI corpus uses question/answer/relevance. Rows with relevance=0
    are intentionally skipped: those are shuffled negative pairs, not examples
    of a correct answer for a next-token language-model objective.
    """
    if isinstance(item, str):
        text = item.strip()
        return {"type": "text", "text": text[:MAX_TEXT_CHARS], "weight": 1.0} if text else None
    if not isinstance(item, dict):
        return None

    relevance = item.get("relevance")
    if relevance is not None:
        try:
            if float(relevance) <= 0:
                return None
        except (TypeError, ValueError):
            pass

    question = _first(item, QUESTION_KEYS)
    answer = _first(item, ANSWER_KEYS)
    if isinstance(question, str) and isinstance(answer, str):
        question, answer = question.strip(), answer.strip()
        if question and answer:
            return {
                "type": "qa",
                "user": question[:MAX_TEXT_CHARS],
                "assistant": answer[:MAX_TEXT_CHARS],
                "weight": _safe_weight(_first(item, ("weight", "priority", "importance"))),
            }

    text = _first(item, TEXT_KEYS)
    if isinstance(text, str) and text.strip():
        return {
            "type": "text",
            "text": text.strip()[:MAX_TEXT_CHARS],
            "weight": _safe_weight(_first(item, ("weight", "priority", "importance"))),
        }

    # Some conversational corpora store alternating turns in "sample".
    sample = item.get("sample")
    if isinstance(sample, list) and len(sample) >= 2:
        # The caller expands this through normalize_many().
        return {"type": "sample", "sample": [str(x).strip() for x in sample if str(x).strip()]}

    messages = item.get("messages")
    if isinstance(messages, list) and len(messages) >= 2:
        turns: list[tuple[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or message.get("from") or "").lower()
            content = message.get("content") or message.get("text") or message.get("value")
            if isinstance(content, str) and content.strip():
                turns.append((role, content.strip()))
        for index, (role, content) in enumerate(turns):
            if role in {"assistant", "bot", "gpt"} and index > 0:
                previous_role, previous_text = turns[index - 1]
                if previous_role in {"user", "human"}:
                    return {
                        "type": "qa", "user": previous_text[:MAX_TEXT_CHARS],
                        "assistant": content[:MAX_TEXT_CHARS], "weight": 1.0,
                    }

    return None


def normalize_many(item: object) -> Iterator[dict]:
    normalized = normalize_item(item)
    if normalized is None:
        return
    if normalized.get("type") == "sample":
        sample = normalized["sample"]
        for index in range(0, len(sample) - 1, 2):
            user, assistant = sample[index], sample[index + 1]
            if user and assistant:
                yield {"type": "qa", "user": user[:MAX_TEXT_CHARS],
                       "assistant": assistant[:MAX_TEXT_CHARS], "weight": 1.0}
    else:
        yield normalized


def _open_text(path: Path) -> TextIO:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace", newline="")
    return path.open("r", encoding="utf-8-sig", errors="replace", newline="")


JSON_COLLECTION_KEYS = ("records", "data", "examples", "items", "entries", "samples")
JSON_WRAPPER_KEYS = ("dataset", "corpus", "training_data", "trainingData")


def _json_items(document: object) -> Iterator[object]:
    """Unwrap common dataset exports while accepting plain JSON arrays and rows."""
    if isinstance(document, list):
        yield from document
        return
    if not isinstance(document, dict):
        yield document
        return

    for key in JSON_COLLECTION_KEYS:
        value = document.get(key)
        if isinstance(value, list):
            yield from value
            return

    for key in JSON_WRAPPER_KEYS:
        value = document.get(key)
        if isinstance(value, (dict, list)):
            yield from _json_items(value)
            return

    if normalize_item(document) is not None:
        yield document


def _iter_jsonl(handle: TextIO, source: Path) -> Iterator[object]:
    for line_number, line in enumerate(handle, 1):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{source.name}, строка {line_number}: неверный JSON. "
                "Для больших потоковых файлов используй JSONL — один JSON-объект на строку."
            ) from exc


def iter_records(path: str | Path, *, max_records: int = 0) -> Iterator[dict]:
    """Read JSON databases (arrays/records wrappers), JSONL, CSV, TSV and TXT."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    lower = source.name.lower()
    emitted = 0

    with _open_text(source) as handle:
        if lower.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
            delimiter = "\t" if ".tsv" in lower else ","
            for item in csv.DictReader(handle, delimiter=delimiter):
                for record in normalize_many(item):
                    yield record
                    emitted += 1
                    if max_records and emitted >= max_records:
                        return
            return

        if lower.endswith((".json", ".json.gz")):
            try:
                document = json.load(handle)
            except json.JSONDecodeError:
                handle.seek(0)
                raw_items: Iterable[object] = _iter_jsonl(handle, source)
            else:
                raw_items = _json_items(document)
        elif lower.endswith((".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz")):
            raw_items = _iter_jsonl(handle, source)
        else:
            raw_items = (line.strip() for line in handle if line.strip())

        for item in raw_items:
            for record in normalize_many(item):
                yield record
                emitted += 1
                if max_records and emitted >= max_records:
                    return


def iter_corpus_records(paths: Iterable[str | Path], *, max_records: int = 0) -> Iterator[dict]:
    emitted = 0
    for path in paths:
        remaining = max_records - emitted if max_records else 0
        for record in iter_records(path, max_records=remaining):
            yield record
            emitted += 1
            if max_records and emitted >= max_records:
                return


def record_text(record: dict) -> str:
    if record["type"] == "text":
        return record["text"]
    return record["user"] + " " + record["assistant"]


class BoundedTokenCounter:
    """Space-saving token counts with a periodically rebuilt bounded heap."""
    def __init__(self, capacity: int = 50_000) -> None:
        self.capacity = max(100, int(capacity))
        self.counts: dict[str, int] = {}
        self.heap: list[tuple[int, int, str]] = []
        self.serial = 0

    def _push(self, token: str, count: int) -> None:
        self.serial += 1
        heapq.heappush(self.heap, (count, self.serial, token))

    def _rebuild(self) -> None:
        self.heap = []
        for token, count in self.counts.items():
            self._push(token, count)

    def add(self, token: str) -> None:
        current = self.counts.get(token)
        if current is not None:
            current += 1
            self.counts[token] = current
            self._push(token, current)
        elif len(self.counts) < self.capacity:
            self.counts[token] = 1
            self._push(token, 1)
        else:
            while self.heap:
                count, _, candidate = heapq.heappop(self.heap)
                if self.counts.get(candidate) == count:
                    del self.counts[candidate]
                    self.counts[token] = count + 1
                    self._push(token, count + 1)
                    break
        # Lazy stale heap entries are bounded instead of growing with corpus size.
        if len(self.heap) > self.capacity * 3:
            self._rebuild()


def build_vocab(
    paths: Iterable[str | Path],
    *,
    max_vocab: int = 1200,
    max_records: int = 0,
    progress=None,
) -> tuple[list[str], int]:
    """Build a fixed Brain v1 vocabulary in a streaming pass."""
    max_vocab = min(1200, max(5, int(max_vocab)))
    counter = BoundedTokenCounter()
    records = 0
    paths = [Path(p) for p in paths]
    total_bytes = sum(p.stat().st_size for p in paths)
    processed_bytes = 0

    for path in paths:
        before = records
        for record in iter_records(path):
            records += 1
            for token in tokenize(record_text(record)):
                if token not in SPECIAL_TOKENS:
                    counter.add(token)
            if max_records and records >= max_records:
                break
            if progress and records % 5000 == 0:
                progress(records, processed_bytes, total_bytes)
        processed_bytes += path.stat().st_size
        if max_records and records >= max_records:
            break
        if records == before and not path.stat().st_size:
            continue

    if records == 0:
        raise ValueError("Не найдено подходящих записей. Проверь формат и названия полей.")
    ranked = sorted(counter.counts.items(), key=lambda pair: (-pair[1], pair[0]))
    vocab = list(SPECIAL_TOKENS)
    vocab.extend(token for token, _ in ranked[: max_vocab - len(vocab)])
    if progress:
        progress(records, total_bytes, total_bytes)
    return vocab, records


def _record_ids(record: dict, vocab_map: dict[str, int]) -> list[int]:
    unknown = vocab_map["<unk>"]
    if record["type"] == "text":
        tokens = ["<assistant>", *tokenize(record["text"]), "<eos>"]
    else:
        tokens = ["<user>", *tokenize(record["user"]),
                  "<assistant>", *tokenize(record["assistant"]), "<eos>"]
    return [vocab_map.get(token, unknown) for token in tokens]


def examples_for_record(record: dict, vocab_map: dict[str, int], context_size: int):
    ids = _record_ids(record, vocab_map)
    assistant_id = vocab_map["<assistant>"]
    try:
        target_start = len(ids) - 1 - ids[::-1].index(assistant_id) + 1
    except ValueError:
        return
    weight = float(record.get("weight", 1.0))
    for target_index in range(target_start, len(ids)):
        left = target_index - context_size
        window = ids[max(0, left):target_index]
        if len(window) < context_size:
            window = [0] * (context_size - len(window)) + window
        yield window, ids[target_index], weight


def _shuffle_records(records: Iterator[dict], buffer_size: int, rng: random.Random):
    buffer: list[dict] = []
    size = max(1, int(buffer_size))
    for record in records:
        if len(buffer) < size:
            buffer.append(record)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = record
    while buffer:
        index = rng.randrange(len(buffer))
        yield buffer.pop(index)


def iter_batches(
    paths: Iterable[str | Path],
    vocab: list[str],
    context_size: int,
    batch_size: int,
    *,
    seed: int = 42,
    shuffle_buffer: int = 4096,
    max_records: int = 0,
):
    """Yield bounded in-memory batches: token inputs, targets and row weights."""
    vocab_map = {token: index for index, token in enumerate(vocab)}
    rng = random.Random(seed)
    records = iter_corpus_records(paths, max_records=max_records)
    xs: list[list[int]] = []
    ys: list[int] = []
    weights: list[float] = []

    for record in _shuffle_records(records, shuffle_buffer, rng):
        for x, y, weight in examples_for_record(record, vocab_map, context_size):
            xs.append(x)
            ys.append(y)
            weights.append(weight)
            if len(xs) >= batch_size:
                yield xs, ys, weights
                xs, ys, weights = [], [], []
    if xs:
        yield xs, ys, weights


def preview_records(path: str | Path, limit: int = 8) -> list[dict]:
    return list(iter_records(path, max_records=max(1, int(limit))))
