"""Streaming corpus reader and character vocabulary utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


TEXT_KEYS = ("text", "content", "prompt", "response", "question", "answer",
             "user", "assistant", "input", "output", "instruction")


def _extract_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                role = str(item.get("role", item.get("from", ""))).strip()
                body = item.get("content", item.get("text", item.get("value", "")))
                if isinstance(body, str) and body.strip():
                    parts.append(f"{role}: {body.strip()}" if role else body.strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return "\n".join(parts)
    if isinstance(value, dict):
        # Prefer structured conversation fields where present.
        for key in ("messages", "conversation", "dialog", "dialogs", "turns"):
            if key in value:
                extracted = _extract_text(value[key])
                if extracted:
                    return extracted
        parts = []
        for key in TEXT_KEYS:
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if parts:
            return "\n".join(parts)
        # Fallback: longest non-empty string field, excluding metadata.
        candidates = [v.strip() for k, v in value.items()
                      if isinstance(v, str) and v.strip()
                      and k.lower() not in {"id", "source", "url", "license"}]
        return max(candidates, key=len, default="")
    return ""


def iter_texts(path: str | Path) -> Iterator[str]:
    """Yield records one at a time; supports line-oriented TXT and JSONL/NDJSON."""
    source = Path(path)
    suffix = source.suffix.lower()
    with source.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            if suffix in {".jsonl", ".ndjson"} or suffix == ".json":
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}; .json input must be JSONL "
                        "for this starter."
                    ) from exc
                text = _extract_text(record)
            else:
                text = line
            if text:
                yield text


def build_vocab(path: str | Path, max_chars: int = 12000) -> dict[str, int]:
    counts: dict[str, int] = {}
    for text in iter_texts(path):
        for char in text:
            counts[char] = counts.get(char, 0) + 1
    # Keep the most frequent characters; reserve 0 for unknown.
    frequent = sorted(counts, key=counts.get, reverse=True)[:max(1, max_chars - 1)]
    return {"<unk>": 0, **{char: index + 1 for index, char in enumerate(frequent)}}
