"""Dataset preflight and vocabulary preparation for NON'S MiniGPT.

The scan is streaming: it keeps token counters and a bounded set of record
fingerprints, not the corpus text itself.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Callable

from brain_engine import SPECIAL, detokenize, iter_records, normalize_record, record_tokens, tokenize, validation_record

Progress = Callable[[dict], None] | None
DEDUP_FINGERPRINT_LIMIT = 1_000_000


def record_fingerprint(record: dict) -> bytes:
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(payload.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def _line_issues(path: Path) -> tuple[int, int, int]:
    """Count blank text lines, malformed JSONL and structurally invalid JSONL lines."""
    suffix = path.suffix.lower()
    if suffix not in {".jsonl", ".ndjson", ".txt"}:
        return 0, 0, 0
    empty = malformed = invalid = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                empty += 1
                continue
            if suffix == ".txt":
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if normalize_record(raw) is None:
                invalid += 1
    return empty, malformed, invalid


def _quantile(histogram: Counter[int], fraction: float) -> int:
    total = sum(histogram.values())
    if not total:
        return 0
    target = max(1, int((total - 1) * fraction) + 1)
    cumulative = 0
    for value in sorted(histogram):
        cumulative += histogram[value]
        if cumulative >= target:
            return value
    return max(histogram)


def apply_length_policy(record: dict, context_size: int, mode: str):
    """Yield records according to the selected long-record policy."""
    if mode not in {"keep", "split", "drop"}:
        raise ValueError("Неизвестный режим обработки длинных записей.")
    tokens = record_tokens(record)
    if len(tokens) <= context_size or mode == "keep":
        yield record
        return
    if mode == "drop":
        return
    if record.get("type") == "text":
        body = tokenize(record.get("text", ""))
        capacity = max(1, context_size - 2)
        for start in range(0, len(body), capacity):
            chunk = body[start:start + capacity]
            if chunk:
                yield {**record, "text": detokenize(chunk)}
        return
    question = tokenize(record.get("user", ""))
    answer = tokenize(record.get("assistant", ""))
    capacity = context_size - len(question) - 3
    if capacity < 1:
        return
    for start in range(0, len(answer), capacity):
        chunk = answer[start:start + capacity]
        if chunk:
            yield {**record, "assistant": detokenize(chunk)}


def prepare_dataset(paths: list[Path], vocab_limit: int = 12000,
                    context_size: int = 128, progress: Progress = None,
                    length_mode: str = "keep"):
    """Scan, audit and build a train-only vocabulary in one pass."""
    if context_size < 2:
        raise ValueError("context_size должен быть не меньше 2.")
    if vocab_limit < len(SPECIAL) + 1:
        raise ValueError("vocab_limit должен вмещать специальные токены и хотя бы один обычный токен.")

    all_counts: Counter[str] = Counter()
    train_counts: Counter[str] = Counter()
    lengths: Counter[int] = Counter()
    types: Counter[str] = Counter()
    seen: set[bytes] = set()
    duplicates = 0
    dedup_capped = False
    total_records = 0
    unique_records = 0
    validation_records = 0
    total_tokens = 0
    over_context = 0
    long_text = 0
    long_qa = 0
    empty_lines = malformed_lines = invalid_lines = 0

    for path in paths:
        empty, malformed, invalid = _line_issues(path)
        empty_lines += empty
        malformed_lines += malformed
        invalid_lines += invalid
        for source_record in iter_records(path):
            total_records += 1
            source_fingerprint = record_fingerprint(source_record)
            if len(seen) < DEDUP_FINGERPRINT_LIMIT:
                if source_fingerprint in seen:
                    duplicates += 1
                    continue
                seen.add(source_fingerprint)
            else:
                dedup_capped = True

            # Report long records only once: duplicate source rows are excluded
            # from every downstream statistic, not just from training.
            source_length = len(record_tokens(source_record))
            if source_length > context_size:
                over_context += 1
                if source_record.get("type") == "text":
                    long_text += 1
                else:
                    long_qa += 1
            if source_length > context_size and length_mode == "drop":
                continue
            source_is_validation = validation_record(source_record)
            for record in apply_length_policy(source_record, context_size, length_mode):
                unique_records += 1
                tokens = record_tokens(record)
                length = len(tokens)
                lengths[length] += 1
                total_tokens += length
                types[record.get("type", "unknown")] += 1
                all_counts.update(tokens)
                if source_is_validation:
                    validation_records += 1
                else:
                    train_counts.update(tokens)

        if progress:
            progress({"phase": "Проверка датасета", "file": path.name,
                      "records_scanned": total_records})

    if total_records == 0:
        raise ValueError("В выбранных файлах не найдено ни одной корректной записи.")

    fallback_all_train = validation_records == unique_records
    if fallback_all_train:
        train_counts = all_counts.copy()
        validation_records = 0

    vocab = list(SPECIAL)
    ordinary_counts = [(token, count) for token, count in train_counts.items()
                       if token not in SPECIAL]
    ordinary_counts.sort(key=lambda item: (-item[1], item[0]))
    vocab.extend(token for token, _ in ordinary_counts[:max(0, vocab_limit - len(SPECIAL))])
    if len(vocab) < len(SPECIAL) + 1:
        raise ValueError("В датасете слишком мало уникальных токенов для обучения.")

    known = set(vocab)
    train_token_total = sum(train_counts.values())
    unknown_tokens = sum(count for token, count in train_counts.items() if token not in known)
    sorted_lengths = sorted(lengths)
    report = {
        "records": total_records,
        "train_records": unique_records - validation_records,
        "unique_records": unique_records,
        "validation_records": validation_records,
        "vocab_size": len(vocab),
        "tokens": total_tokens,
        "train_tokens": train_token_total,
        "unknown_tokens": unknown_tokens,
        "unknown_ratio": unknown_tokens / max(1, train_token_total),
        "empty_lines": empty_lines,
        "malformed_lines": malformed_lines,
        "invalid_lines": invalid_lines,
        "duplicates": duplicates,
        "dedup_scan_capped": dedup_capped,
        "unique_records_scanned": len(seen),
        "over_context": over_context,
        "long_text_records": long_text,
        "long_qa_records": long_qa,
        "min_tokens": min(lengths) if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
        "mean_tokens": total_tokens / max(1, total_records),
        "median_tokens": _quantile(lengths, 0.50),
        "p90_tokens": _quantile(lengths, 0.90),
        "p95_tokens": _quantile(lengths, 0.95),
        "types": dict(types),
        "fallback_all_train": fallback_all_train,
        "context_size": context_size,
        "notes": [],
    }
    report["length_mode"] = length_mode
    if over_context:
        descriptions = {
            "keep": "исходные записи сохранены; длинные тексты подаются скользящими окнами",
            "split": "длинные записи разделены на фрагменты; вопрос в Q&A сохраняется целиком",
            "drop": "длинные записи исключены целиком",
        }
        report["notes"].append(
            f"{over_context} исходных записей длиннее окна {context_size}; режим: {descriptions[length_mode]}."
        )
    if long_qa:
        report["notes"].append(
            f"{long_qa} пар Q&A длиннее окна. В обучающих примерах вопрос сохраняется целиком, если сам вопрос помещается в контекст."
        )
    if duplicates:
        report["notes"].append(
            f"Найдено {duplicates} точных повторов; повторные записи пропускаются в обучающем потоке."
        )
    if dedup_capped:
        report["notes"].append(
            f"Проверка повторов ограничена первыми {DEDUP_FINGERPRINT_LIMIT:,} уникальными записями для контроля памяти."
        )
    if fallback_all_train:
        report["notes"].append(
            "Корпус слишком мал для хеш-разделения: все записи оставлены в train, отдельная validation-выборка недоступна."
        )
    return vocab, report


def inspect_dataset(paths: list[Path], vocab_limit: int = 12000,
                    context_size: int = 128, length_mode: str = "keep") -> dict:
    """Return the same audit report used by the trainer, without retaining its vocabulary."""
    _vocab, report = prepare_dataset(paths, vocab_limit, context_size, length_mode=length_mode)
    return report
