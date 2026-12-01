"""Streaming dataset normalization and tokenization for BrainLabsAi v1."""
from __future__ import annotations

import heapq
import json
import random
import unicodedata
from pathlib import Path
from typing import Iterator

SPECIAL_TOKENS = ("<pad>", "<unk>", "<eos>", "<user>", "<assistant>")
MAX_RECORD_TEXT = 10_000


def tokenize(text: str) -> list[str]:
    """Match BrainLabsAi's JS tokenizer for ordinary Unicode text."""
    source = str(text or "").lower()
    tokens: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        if source.startswith("<user>", i):
            tokens.append("<user>")
            i += len("<user>")
            continue
        if source.startswith("<assistant>", i):
            tokens.append("<assistant>")
            i += len("<assistant>")
            continue
        char = source[i]
        category = unicodedata.category(char)
        if char.isspace():
            i += 1
        elif category[0] in {"L", "N"}:
            start = i
            i += 1
            while i < n and unicodedata.category(source[i])[0] in {"L", "N"}:
                i += 1
            tokens.append(source[start:i])
        else:
            # BrainLabsAi keeps punctuation/symbols as individual tokens.
            tokens.append(char)
            i += 1
    return tokens


def _first_present(item: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return None


def normalize_item(item: object, include_irrelevant: bool = False) -> dict | None:
    """Normalize one object using the same fields as BrainLabsAi.normalizeItem."""
    if isinstance(item, str):
        text = item.strip()
        return {"type": "text", "text": text[:MAX_RECORD_TEXT],
                "weight": 1.0, "category": "text"} if text else None
    if not isinstance(item, dict):
        return None

    raw_type = str(item.get("type") or item.get("kind") or "").strip().lower()
    category = str(item.get("category") or raw_type or "").strip().lower()
    raw_weight = _first_present(item, ("weight", "priority", "importance"))
    try:
        weight = float(raw_weight)
    except (TypeError, ValueError):
        weight = 1.0
    if weight <= 0:
        weight = 1.0
    weight = max(0.25, min(5.0, weight))

    relevance = item.get("relevance")
    try:
        relevance_value = float(relevance) if relevance is not None else None
    except (TypeError, ValueError):
        relevance_value = None
    if relevance_value is not None and relevance_value <= 0 and not include_irrelevant:
        # The dataset card describes relevance=0 rows as shuffled/negative pairs.
        # They should not be learned as correct assistant responses by default.
        return None
    if relevance_value is not None and relevance_value <= 0 and include_irrelevant:
        weight = min(weight, 0.25)
        category = "negative"

    raw_text = item.get("text")
    if not isinstance(raw_text, str):
        raw_text = item.get("sentence")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    has_pair = bool(item.get("user") or item.get("prompt") or item.get("q") or item.get("question"))

    if (raw_type in {"text", "sentence", "fact", "plain"} or (text and not has_pair)) and text:
        return {"type": "text", "text": text[:MAX_RECORD_TEXT],
                "weight": weight, "category": "text"}

    user = _first_present(item, ("user", "prompt", "input", "q", "question"))
    assistant = _first_present(item, ("assistant", "response", "output", "a", "answer"))
    if not isinstance(user, str) or not isinstance(assistant, str):
        return None
    user, assistant = user.strip(), assistant.strip()
    if not user or not assistant:
        return None

    edge = raw_type == "edge" or category in {
        "edge", "insult", "profanity", "provocation"
    }
    record_type = "edge" if edge else "qa"
    return {
        "type": record_type,
        "user": user[:MAX_RECORD_TEXT],
        "assistant": assistant[:MAX_RECORD_TEXT],
        "weight": weight,
        "category": category or ("edge" if edge else "qa"),
    }


def iter_records(
    path: str | Path,
    *,
    include_irrelevant: bool = False,
    max_records: int = 0,
) -> Iterator[dict]:
    """Read TXT or line-oriented JSONL/NDJSON without loading the corpus."""
    source = Path(path)
    suffix = source.suffix.lower()
    emitted = 0
    with source.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            if suffix in {".jsonl", ".ndjson", ".json"}:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}. "
                        "This reader expects JSONL (one JSON value per line), not a JSON array."
                    ) from exc
            else:
                item = line

            candidates = item if isinstance(item, list) else [item]
            for candidate in candidates:
                record = normalize_item(candidate, include_irrelevant=include_irrelevant)
                if record is None:
                    continue
                yield record
                emitted += 1
                if max_records and emitted >= max_records:
                    return


def record_text(record: dict) -> str:
    if record["type"] == "text":
        return record.get("text", "")
    return record.get("user", "") + " " + record.get("assistant", "")


class _SpaceSaving:
    """Bounded-memory approximate heavy-hitter counter."""
    def __init__(self, capacity: int = 80_000) -> None:
        self.capacity = capacity
        self.counts: dict[str, int] = {}
        self.heap: list[tuple[int, int, str]] = []
        self.serial = 0

    def add(self, token: str) -> None:
        if token in self.counts:
            self.counts[token] += 1
            self.serial += 1
            heapq.heappush(self.heap, (self.counts[token], self.serial, token))
            return
        if len(self.counts) < self.capacity:
            self.counts[token] = 1
            self.serial += 1
            heapq.heappush(self.heap, (1, self.serial, token))
            return
        while self.heap:
            count, _, old_token = heapq.heappop(self.heap)
            if self.counts.get(old_token) == count:
                del self.counts[old_token]
                self.counts[token] = count + 1
                self.serial += 1
                heapq.heappush(self.heap, (count + 1, self.serial, token))
                return


def build_vocab(
    path: str | Path,
    *,
    max_vocab: int = 1200,
    max_records: int = 0,
    include_irrelevant: bool = False,
    counter_capacity: int = 80_000,
) -> list[str]:
    """Build the reserved-token + most-common-token vocabulary in one pass."""
    counter = _SpaceSaving(counter_capacity)
    records = 0
    for record in iter_records(
        path, include_irrelevant=include_irrelevant, max_records=max_records
    ):
        records += 1
        for token in tokenize(record_text(record)):
            if token not in SPECIAL_TOKENS:
                counter.add(token)
    if records == 0:
        raise ValueError("No usable records found. Check the file format and fields.")
    ranked = sorted(counter.counts.items(), key=lambda pair: (-pair[1], pair[0]))
    vocab = list(SPECIAL_TOKENS)
    vocab.extend(token for token, _ in ranked[: max(0, max_vocab - len(vocab))])
    print(f"Vocabulary pass: {records:,} records, {len(vocab):,} tokens")
    return vocab


def _record_token_ids(record: dict, vocab_map: dict[str, int]) -> list[int]:
    if record["type"] == "text":
        tokens = ["<assistant>", *tokenize(record["text"]), "<eos>"]
    else:
        tokens = [
            "<user>", *tokenize(record["user"]),
            "<assistant>", *tokenize(record["assistant"]), "<eos>",
        ]
    unknown = vocab_map["<unk>"]
    return [vocab_map.get(token, unknown) for token in tokens]


def _examples_for_record(
    record: dict, vocab_map: dict[str, int], context_size: int
):
    ids = _record_token_ids(record, vocab_map)
    assistant_id = vocab_map["<assistant>"]
    start = len(ids) - 1 - ids[::-1].index(assistant_id) + 1
    for target_index in range(start, len(ids)):
        left = target_index - context_size
        inputs = [0] * max(0, -left)
        if left < 0:
            inputs.extend(ids[0:target_index])
        else:
            inputs.extend(ids[left:target_index])
        if len(inputs) > context_size:
            inputs = inputs[-context_size:]
        if len(inputs) < context_size:
            inputs = [0] * (context_size - len(inputs)) + inputs
        yield inputs, ids[target_index]


def _shuffled_records(
    records: Iterator[dict], buffer_size: int, rng: random.Random
) -> Iterator[dict]:
    if buffer_size <= 1:
        yield from records
        return
    buffer: list[dict] = []
    for record in records:
        if len(buffer) < buffer_size:
            buffer.append(record)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = record
    while buffer:
        index = rng.randrange(len(buffer))
        yield buffer.pop(index)


def iter_batches(
    path: str | Path,
    vocab: list[str],
    context_size: int,
    batch_size: int,
    *,
    seed: int = 42,
    shuffle_buffer: int = 512,
    max_records: int = 0,
    include_irrelevant: bool = False,
):
    """Stream context/next-token batches; only a bounded record buffer is kept."""
    vocab_map = {token: index for index, token in enumerate(vocab)}
    rng = random.Random(seed)
    records = iter_records(
        path, include_irrelevant=include_irrelevant, max_records=max_records
    )
    xs: list[list[int]] = []
    ys: list[int] = []
    for record in _shuffled_records(records, shuffle_buffer, rng):
        weight = float(record.get("weight", 1.0))
        repeats = int(weight)
        if rng.random() < weight - repeats:
            repeats += 1
        for _ in range(repeats):
            for inputs, target in _examples_for_record(record, vocab_map, context_size):
                xs.append(inputs)
                ys.append(target)
                if len(xs) >= batch_size:
                    yield xs, ys
                    xs, ys = [], []
    if xs:
        yield xs, ys
