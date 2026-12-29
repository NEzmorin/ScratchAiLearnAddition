"""Streaming trainer for NON'S MiniGPT v1.0.

Dataset records are streamed from disk. Checkpoints are written atomically and
never overwrite the user's source dataset or legacy Brain JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch.utils.data import IterableDataset, DataLoader

from brain_engine import SPECIAL, collect_dataset_paths, detokenize, iter_records, record_tokens, validation_record, tokenize
from non_mini_gpt import MiniGPTConfig, NonMiniGPT, expand_context, next_token_loss
from dataset_preprocessor import apply_length_policy, prepare_dataset, record_fingerprint

Progress = Callable[[dict], None]


def _dataset_fingerprint(paths: list[Path], context: int, vocab_limit: int, version: int = 2, length_mode: str = "keep") -> str:
    digest = hashlib.sha256()
    if version == 1:
        digest.update(f"v1|{context}|{vocab_limit}".encode())
    else:
        digest.update(f"v2|{context}|{vocab_limit}|dedupe=1|qa-prefix=1|length={length_mode}".encode())
    for path in paths:
        stat = path.stat()
        digest.update(str(path.resolve()).encode("utf-8", "surrogatepass"))
        digest.update(f"|{stat.st_size}|{stat.st_mtime_ns}".encode())
        # Sample both ends so a same-size replacement is less likely to reuse a checkpoint.
        with path.open("rb") as stream:
            digest.update(stream.read(65536))
            if stat.st_size > 65536:
                stream.seek(max(0, stat.st_size - 65536))
                digest.update(stream.read(65536))
    return digest.hexdigest()


def _record_tokens(record: dict) -> list[str]:
    return record_tokens(record)


def _build_vocab(paths: list[Path], vocab_limit: int, context: int = 128,
                progress: Progress | None = None, length_mode: str = "keep"):
    return prepare_dataset(paths, vocab_limit, context, progress, length_mode=length_mode)


def _record_examples(record: dict, token_to_id: dict[str, int], context: int):
    """Yield fixed-width next-token examples without losing a fitting Q&A question.

    Plain text uses the ordinary rolling context. For Q&A, every answer target
    keeps the complete question prefix whenever that prefix fits; only older
    answer tokens roll out of the window.
    """
    weight = float(record.get("weight", 1.0))
    if record.get("type") == "text":
        ids = [token_to_id.get(token, 1) for token in record_tokens(record)]
        # Text records begin with <assistant>; predict the first content token onward.
        for target_pos in range(1, len(ids)):
            history = ids[max(0, target_pos - context):target_pos]
            row = [0] * (context - len(history)) + history
            yield (torch.tensor(row, dtype=torch.long),
                   torch.tensor(ids[target_pos], dtype=torch.long),
                   torch.tensor(weight, dtype=torch.float32))
        return

    user_id = token_to_id.get("<user>", 3)
    assistant_id = token_to_id.get("<assistant>", 4)
    eos_id = token_to_id.get("<eos>", 2)
    question = [token_to_id.get(token, 1) for token in tokenize(record.get("user", ""))]
    answer = [token_to_id.get(token, 1) for token in tokenize(record.get("assistant", ""))]
    prefix = [user_id, *question, assistant_id]
    targets = [*answer, eos_id]
    for target_pos, target_id in enumerate(targets):
        if len(prefix) >= context:
            history = prefix[-context:]
        else:
            answer_history_size = context - len(prefix)
            previous_answer = targets[:target_pos]
            history = prefix + (previous_answer[-answer_history_size:] if answer_history_size else [])
        row = [0] * (context - len(history)) + history
        yield (torch.tensor(row, dtype=torch.long),
               torch.tensor(target_id, dtype=torch.long),
               torch.tensor(weight, dtype=torch.float32))


class _TokenExampleStream(IterableDataset):
    def __init__(self, paths: list[Path], token_to_id: dict[str, int], context: int,
                 validation: bool | None, max_examples: int = 0, seed: int = 0,
                 length_mode: str = "keep"):
        super().__init__()
        self.paths = paths
        self.token_to_id = token_to_id
        self.context = context
        self.validation = validation
        self.max_examples = max_examples
        self.seed = seed
        self.length_mode = length_mode

    def __iter__(self):
        emitted = 0
        rng = random.Random(self.seed)
        buffer = []
        seen_records: set[bytes] = set()
        # Shuffle files and small example windows without loading corpus files into RAM.
        paths = list(self.paths)
        if not self.validation:
            rng.shuffle(paths)
        for path in paths:
            for record in iter_records(path):
                if self.validation is not None and validation_record(record) != self.validation:
                    continue
                fingerprint = record_fingerprint(record)
                if len(seen_records) < 1_000_000:
                    if fingerprint in seen_records:
                        continue
                    seen_records.add(fingerprint)

                for prepared_record in apply_length_policy(record, self.context, self.length_mode):
                    for example in _record_examples(prepared_record, self.token_to_id, self.context):
                        buffer.append(example)
                        if len(buffer) >= 4096:
                            rng.shuffle(buffer)
                            for item in buffer:
                                yield item
                                emitted += 1
                                if self.max_examples and emitted >= self.max_examples:
                                    return
                            buffer.clear()
        if buffer:
            rng.shuffle(buffer)
            for item in buffer:
                yield item
                emitted += 1
                if self.max_examples and emitted >= self.max_examples:
                    return


def _atomic_torch_save(payload: dict, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=str(destination.parent))
    os.close(fd)
    try:
        torch.save(payload, temporary)
        with open(temporary, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise



def _finite_tree(value) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all().item())
    if isinstance(value, dict):
        return all(_finite_tree(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_tree(item) for item in value)
    return True

def _make_payload(model, optimizer, config, vocab, state, fingerprint):
    return {
        "format": "NON'S MiniGPT",
        "format_version": 1,
        "config": config,
        "vocab": vocab,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "state": state,
        "dataset_fingerprint": fingerprint,
        "torch_version": torch.__version__,
    }


def load_checkpoint(path: Path, device: torch.device):
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict) or payload.get("format") != "NON'S MiniGPT":
        raise ValueError("Файл не является контрольной точкой NON'S MiniGPT.")
    config = MiniGPTConfig(**payload["config"])
    model = NonMiniGPT(config).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


@torch.no_grad()
def _evaluate(model, loader, device, max_batches: int = 128):
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    batches = 0
    for inputs, targets, weights in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True)
        logits = model.forward_last(inputs)
        losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        total_loss += float((losses * weights).sum().item())
        total_weight += float(weights.sum().item())
        batches += 1
        if batches >= max_batches:
            break
    model.train()
    return total_loss / max(total_weight, 1e-8), batches


def _build_generation_probes(paths: list[Path], context: int, length_mode: str,
                            max_samples: int = 24, seed: int = 20261228) -> list[dict]:
    """Build a stable-size reservoir of held-out Q&A prompts and reference answers."""
    max_samples = max(1, min(int(max_samples), 256))
    rng = random.Random(seed)
    probes: list[dict] = []
    seen: set[bytes] = set()
    candidates = 0
    for path in paths:
        for record in iter_records(path):
            if record.get("type") != "qa" or not validation_record(record):
                continue
            fingerprint = record_fingerprint(record)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            for prepared in apply_length_policy(record, context, length_mode):
                if prepared.get("type") != "qa":
                    continue
                question = str(prepared.get("user", "")).strip()
                answer = str(prepared.get("assistant", "")).strip()
                if not question or not answer:
                    continue
                item = {"question": question, "reference": answer}
                candidates += 1
                if len(probes) < max_samples:
                    probes.append(item)
                else:
                    slot = rng.randrange(candidates)
                    if slot < max_samples:
                        probes[slot] = item
    return probes


@torch.no_grad()
def _evaluate_generation_quality(model, probes: list[dict], vocab: list[str],
                                 device: torch.device, max_new_tokens: int = 24,
                                 seed: int = 1337) -> dict:
    """Score generated answers against held-out references with fixed sampling seeds.

    The score is a practical regression signal, not a substitute for human review:
    70% token F1 against the reference, 20% non-repetition, and 10% non-empty output.
    """
    if not probes:
        return {"score": float("nan"), "reference_f1": float("nan"),
                "repeat_rate": float("nan"), "empty_rate": float("nan"), "samples": 0}
    token_to_id = {token: index for index, token in enumerate(vocab)}
    user_id = token_to_id.get("<user>", 3)
    assistant_id = token_to_id.get("<assistant>", 4)
    reference_scores = []
    repeat_rates = []
    empty_count = 0
    was_training = model.training
    model.eval()
    try:
        for index, probe in enumerate(probes):
            question_ids = [token_to_id.get(token, 1) for token in tokenize(probe["question"])]
            prompt = [user_id, *question_ids, assistant_id]
            prompt = prompt[-model.config.context_size:]
            input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
            # Restore the same RNG state for each fixed prompt on every epoch.
            cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(seed + index)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + index)
                output = model.generate(
                    input_ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40,
                    repetition_penalty=1.12, repetition_window=32,
                    no_repeat_ngram_size=3, top_p=0.92,
                )
            generated_ids = output[0, input_ids.shape[1]:].tolist()
            generated_tokens = [vocab[token_id] for token_id in generated_ids
                                if 0 <= token_id < len(vocab) and vocab[token_id] not in SPECIAL]
            reference_tokens = tokenize(probe["reference"])
            if not generated_tokens:
                empty_count += 1
            generated_counts = Counter(generated_tokens)
            reference_counts = Counter(reference_tokens)
            overlap = sum((generated_counts & reference_counts).values())
            precision = overlap / max(1, len(generated_tokens))
            recall = overlap / max(1, len(reference_tokens))
            reference_scores.append((2 * precision * recall / (precision + recall))
                                    if precision + recall else 0.0)
            trigrams = [tuple(generated_tokens[i:i + 3])
                        for i in range(max(0, len(generated_tokens) - 2))]
            repeat_rates.append(
                (len(trigrams) - len(set(trigrams))) / len(trigrams) if trigrams else 0.0
            )
    finally:
        model.train(was_training)
    reference_f1 = sum(reference_scores) / len(reference_scores)
    repeat_rate = sum(repeat_rates) / len(repeat_rates)
    empty_rate = empty_count / len(probes)
    score = 100.0 * (0.70 * reference_f1 + 0.20 * (1.0 - repeat_rate)
                     + 0.10 * (1.0 - empty_rate))
    return {"score": score, "reference_f1": reference_f1 * 100.0,
            "repeat_rate": repeat_rate * 100.0, "empty_rate": empty_rate * 100.0,
            "samples": len(probes)}


def train_minigpt(dataset: str | Path, output_dir: str | Path, settings: dict,
                  stop_event, emit: Progress, resume: bool = False):
    started = time.monotonic()
    paths = collect_dataset_paths(Path(dataset))
    context = int(settings.get("context_size", 128))
    vocab_limit = int(settings.get("vocab_size", 12000))
    batch_size = int(settings.get("batch_size", 256))
    minutes = max(0.1, float(settings.get("minutes", 40)))
    max_examples = max(0, int(settings.get("max_examples", 3_000_000)))
    epochs = max(1, int(settings.get("epochs", 40)))
    fishing_enabled = bool(settings.get("fishing_enabled", False))
    fishing_patience = max(1, int(settings.get("fishing_patience", 3)))
    fishing_min_delta = max(0.0, float(settings.get("fishing_min_delta", 0.001)))
    fishing_quality_min_delta = max(
        0.0, float(settings.get("fishing_quality_min_delta", max(0.25, fishing_min_delta * 100.0)))
    )
    fishing_sample_count = max(1, min(int(settings.get("fishing_samples", 24)), 256))
    learning_rate = float(settings.get("learning_rate", 0.002))
    if not 1e-6 <= learning_rate <= 0.1:
        raise ValueError("Learning rate должен быть от 0.000001 до 0.1.")
    if not 2 <= context <= 1024 or not 5 <= vocab_limit <= 12000:
        raise ValueError("Недопустимый размер контекста или словаря.")
    if not 1 <= batch_size <= 1024:
        raise ValueError("Batch size должен быть от 1 до 1024.")

    device_name = str(settings.get("device", "auto"))
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA выбрана, но PyTorch не видит совместимую видеокарту.")
    device = torch.device("cuda" if device_name in {"auto", "cuda"} and torch.cuda.is_available() else "cpu")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / "LAST.pt", output / "BEST.pt"
    length_mode = str(settings.get("length_mode", "keep"))
    if length_mode not in {"keep", "split", "drop"}:
        raise ValueError("Недопустимый режим обработки длинных записей.")
    fingerprint = _dataset_fingerprint(paths, context, vocab_limit, length_mode=length_mode)
    context_migrated_from = None

    if not resume:
        # A fresh run must never present an old BEST/LAST as its own result.
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for old_path in (best_path, last_path):
            if old_path.exists():
                archive = output / f"{old_path.stem}.previous.{stamp}{old_path.suffix}"
                suffix = 1
                while archive.exists():
                    archive = output / f"{old_path.stem}.previous.{stamp}.{suffix}{old_path.suffix}"
                    suffix += 1
                os.replace(old_path, archive)

    if resume:
        checkpoint_path = Path(settings.get("checkpoint_path") or last_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Не найдена контрольная точка: {checkpoint_path}")
        model, payload = load_checkpoint(checkpoint_path, device)
        old_context = model.config.context_size
        stored_fingerprint = payload.get("dataset_fingerprint")
        same_dataset = stored_fingerprint == fingerprint or stored_fingerprint == _dataset_fingerprint(
            paths, old_context, vocab_limit, version=2, length_mode=length_mode
        )
        if not same_dataset and length_mode == "keep":
            same_dataset = stored_fingerprint == _dataset_fingerprint(
                paths, old_context, vocab_limit, version=1
            )
        vocab = payload["vocab"]
        state = dict(payload.get("state", {}))
        if not same_dataset:
            # Fine-tuning on a different corpus: keep model weights, vocabulary
            # and optimizer moments, but start a fresh data/validation schedule.
            _new_vocab, new_corpus_stats = _build_vocab(
                paths, vocab_limit, context, emit, length_mode
            )
            state = {
                "epoch": 0,
                "examples_seen": 0,
                "best_val_loss": math.inf,
                "train_losses": [],
                "val_losses": [],
                "elapsed_before": 0.0,
                "elapsed_total": 0.0,
                "fallback_all_train": bool(new_corpus_stats.get("fallback_all_train", False)),
                "finetuned_from": checkpoint_path.name,
            }
            emit({"phase": "Дообучение на новом датасете",
                  "checkpoint": checkpoint_path.name,
                  "vocab_size": len(vocab),
                  "new_dataset_records": new_corpus_stats.get("records", 0)})
        if old_context != context:
            # Preserve learned weights; optimizer moments reset because the
            # positional embedding shape changed.
            model = expand_context(model, context).to(device)
            context_migrated_from = old_context
            state = {
                "epoch": 0,
                "examples_seen": 0,
                "best_val_loss": math.inf,
                "train_losses": [],
                "val_losses": [],
                "elapsed_before": 0.0,
                "elapsed_total": 0.0,
                "fallback_all_train": bool(state.get("fallback_all_train", False)),
                "context_migrated_from": old_context,
            }
        config = model.config
    else:
        vocab, corpus_stats = _build_vocab(paths, vocab_limit, context, emit, length_mode)
        embedding_size = int(settings.get("embedding_size", 64))
        heads = int(settings.get("heads", 4))
        layers = int(settings.get("layers", 2))
        ff_size = int(settings.get("ff_size", 128))
        if not 1 <= heads <= 8 or not 1 <= layers <= 8:
            raise ValueError("Число голов и слоёв должно быть от 1 до 8.")
        if not 16 <= embedding_size <= 128 or embedding_size % heads:
            raise ValueError("Размер скрытого слоя должен быть от 16 до 128 и делиться на число голов.")
        if not embedding_size <= ff_size <= 512:
            raise ValueError("Размер FFN должен быть не меньше hidden size и не больше 512.")
        config = MiniGPTConfig(vocab_size=len(vocab), context_size=context,
                               embedding_size=embedding_size, heads=heads,
                               layers=layers, ff_size=ff_size)
        model = NonMiniGPT(config).to(device)
        state = {"epoch": 0, "examples_seen": 0, "best_val_loss": math.inf,
                 "train_losses": [], "val_losses": [], "elapsed_before": 0.0,
                 "fallback_all_train": bool(corpus_stats.get("fallback_all_train", False))}
        emit({"phase": "Подготовка завершена", **corpus_stats,
              "parameters": model.parameter_count(), "device": str(device)})

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    if resume and context_migrated_from is None and payload.get("optimizer"):
        optimizer.load_state_dict(payload["optimizer"])
        # The optimizer moments are restored, but the learning-rate field remains
        # an explicit control in the UI and can be changed for the resumed run.
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
    use_amp = bool(settings.get("mixed_precision", True)) and device.type == "cuda"
    amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    if resume:
        state["elapsed_before"] = float(state.get("elapsed_total", 0.0))
    # The vocabulary and fallback policy are persisted so resumed runs keep
    # the exact same split even for tiny datasets.
    train_validation_filter = None if state.get("fallback_all_train", False) else False
    train_stream = _TokenExampleStream(paths, {t: i for i, t in enumerate(vocab)},
                                       config.context_size, train_validation_filter, max_examples, length_mode=length_mode)
    train_loader = DataLoader(train_stream, batch_size=batch_size, num_workers=0,
                              pin_memory=device.type == "cuda")
    # When a tiny corpus falls back to all-train, do not evaluate on records
    # that were also used for training. Report validation as unavailable.
    val_loader = None
    if train_validation_filter is not None:
        val_stream = _TokenExampleStream(paths, {t: i for i, t in enumerate(vocab)},
                                         config.context_size, True, 8192, length_mode=length_mode)
        val_loader = DataLoader(val_stream, batch_size=batch_size, num_workers=0,
                                pin_memory=device.type == "cuda")
    total_budget = minutes * 60.0
    preparation_seconds = time.monotonic() - started
    training_started = time.monotonic()
    emit({"phase": "Подготовка завершена", "preparation_seconds": preparation_seconds,
          "device": str(device), "parameters": model.parameter_count(),
          "vocab_size": len(vocab), "context_migrated_from": context_migrated_from})
    stop_reason = "completed"
    best_val = float(state.get("best_val_loss", math.inf))
    total_examples = int(state.get("examples_seen", 0))
    train_history = list(state.get("train_losses", []))
    val_history = list(state.get("val_losses", []))
    fishing_metric_version = int(state.get("fishing_metric_version", 0))
    fishing_bad_checks = int(state.get("fishing_bad_checks", 0)) if fishing_metric_version == 1 else 0
    fishing_best_quality = float(state.get("fishing_best_quality", -math.inf)) if fishing_metric_version == 1 else -math.inf
    fishing_quality_history = list(state.get("fishing_quality_history", [])) if fishing_metric_version == 1 else []
    generation_probes = (
        _build_generation_probes(paths, config.context_size, length_mode, fishing_sample_count)
        if fishing_enabled and val_loader is not None else []
    )
    if fishing_enabled and not generation_probes:
        emit({"phase": "Ловля недоступна",
              "message": "В контрольной выборке нет подходящих Q&A-записей для проверки генерации."})
        fishing_enabled = False
    model.train()

    for epoch in range(int(state.get("epoch", 0)), epochs):
        train_stream.seed = epoch
        train_stream.max_examples = max(0, max_examples - total_examples) if max_examples else 0
        if max_examples and train_stream.max_examples == 0:
            stop_reason = "example_limit"
            break
        if stop_event.is_set():
            stop_reason = "stopped"
            break
        epoch_loss_sum = 0.0
        epoch_weight = 0.0
        epoch_examples = 0
        last_report = time.monotonic()
        try:
            for inputs, targets, weights in train_loader:
                elapsed = float(state.get("elapsed_before", 0.0)) + time.monotonic() - training_started
                if stop_event.is_set():
                    stop_reason = "stopped"
                    break
                if elapsed >= total_budget:
                    stop_reason = "time_limit"
                    break
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                weights = weights.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=use_amp):
                    logits = model.forward_last(inputs)
                    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
                    loss = (losses * weights).sum() / weights.sum().clamp_min(1e-8)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Получен NaN/Inf loss; обучение остановлено без сохранения BEST.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                batch_weight = float(weights.sum().item())
                epoch_loss_sum += float((loss.detach() * weights.sum()).item())
                epoch_weight += batch_weight
                count = int(inputs.shape[0])
                epoch_examples += count
                total_examples += count
                now = time.monotonic()
                if now - last_report >= 0.5:
                    elapsed = float(state.get("elapsed_before", 0.0)) + now - training_started
                    emit({"phase": "Обучение", "epoch": epoch + 1, "epochs": epochs,
                          "examples_seen": total_examples, "epoch_examples": epoch_examples,
                          "speed": total_examples / max(elapsed, 1e-6),
                          "train_loss": epoch_loss_sum / max(epoch_weight, 1e-8),
                          "elapsed": elapsed, "budget": total_budget,
                          "learning_rate": optimizer.param_groups[0]["lr"],
                          "device": str(device)})
                    last_report = now
                if max_examples and total_examples >= max_examples:
                    stop_reason = "example_limit"
                    break
        except Exception:
            # Save a recovery point only when both weights and optimizer state
            # are finite. LAST is replaced atomically; BEST is never touched here.
            try:
                if _finite_tree(model.state_dict()) and _finite_tree(optimizer.state_dict()):
                    emergency_state = dict(state)
                    emergency_state.update({
                        "epoch": epoch,
                        "examples_seen": total_examples,
                        "elapsed_total": float(state.get("elapsed_before", 0.0))
                                         + time.monotonic() - training_started,
                        "fallback_all_train": train_validation_filter is None,
                    })
                    _atomic_torch_save(
                        _make_payload(model, optimizer, model.config_dict(), vocab,
                                      emergency_state, fingerprint), last_path
                    )
            except Exception:
                pass
            raise
        if epoch_examples:
            train_loss = epoch_loss_sum / max(epoch_weight, 1e-8)
            train_history.append(train_loss)
            val_loss, val_batches = _evaluate(model, val_loader, device) if val_loader is not None else (float("nan"), 0)
            if not val_batches:
                # Do not disguise training loss as validation loss on tiny corpora.
                val_loss = float("nan")
            val_history.append(val_loss)
            generation_quality = (
                _evaluate_generation_quality(model, generation_probes, vocab, device)
                if fishing_enabled else None
            )
            if generation_quality is not None:
                fishing_quality_history.append(float(generation_quality["score"]))
            elapsed_total = float(state.get("elapsed_before", 0.0)) + time.monotonic() - training_started
            if math.isfinite(val_loss):
                if val_loss < best_val:
                    best_val = val_loss
            if fishing_enabled and generation_quality is not None:
                current_quality = float(generation_quality["score"])
                if current_quality > fishing_best_quality:
                    fishing_best_quality = current_quality
                    fishing_bad_checks = 0
                elif current_quality < fishing_best_quality - fishing_quality_min_delta:
                    fishing_bad_checks += 1
                else:
                    # A flat result is not a regression. Only consecutive,
                    # meaningful drops should trigger the fishing stop.
                    fishing_bad_checks = 0
            next_state = {"epoch": epoch + 1, "examples_seen": total_examples,
                          "best_val_loss": best_val, "train_losses": train_history,
                          "val_losses": val_history, "elapsed_total": elapsed_total,
                          "fallback_all_train": train_validation_filter is None,
                          "fishing_bad_checks": fishing_bad_checks,
                          "fishing_metric_version": 1,
                          "fishing_best_quality": fishing_best_quality,
                          "fishing_quality_history": fishing_quality_history}
            # Keep fine-tuning/context migration provenance across every epoch.
            for metadata_key in ("finetuned_from", "context_migrated_from"):
                if state.get(metadata_key) is not None:
                    next_state[metadata_key] = state[metadata_key]
            if context_migrated_from is not None:
                next_state["context_migrated_from"] = context_migrated_from
            state = next_state
            payload = _make_payload(model, optimizer, model.config_dict(), vocab, state, fingerprint)
            _atomic_torch_save(payload, last_path)
            is_best_checkpoint = (
                generation_quality is not None
                and math.isfinite(float(generation_quality["score"]))
                and float(generation_quality["score"]) >= fishing_best_quality
            ) if fishing_enabled else (math.isfinite(val_loss) and val_loss <= best_val)
            if is_best_checkpoint:
                _atomic_torch_save(_make_payload(model, optimizer, model.config_dict(),
                                                  vocab, state, fingerprint), best_path)
            emit({"phase": "Эпоха завершена", "epoch": epoch + 1, "epochs": epochs,
                  "examples_seen": total_examples, "train_loss": train_loss,
                  "val_loss": val_loss, "elapsed": elapsed_total, "budget": total_budget,
                  "speed": total_examples / max(elapsed_total, 1e-6),
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "train_losses": train_history[-300:], "val_losses": val_history[-300:],
                  "fishing_bad_checks": fishing_bad_checks,
                  "fishing_patience": fishing_patience if fishing_enabled else 0,
                  "fishing_quality": generation_quality,
                  "fishing_quality_history": fishing_quality_history[-300:],
                  "fishing_best_quality": fishing_best_quality})
            if fishing_enabled and fishing_bad_checks >= fishing_patience:
                stop_reason = "fishing_quality_degradation"
                emit({"phase": "Ловля завершена",
                      "message": f"Качество генерации не улучшалось {fishing_bad_checks} контрольных проверок подряд. LAST и лучший BEST сохранены.",
                      "fishing_bad_checks": fishing_bad_checks,
                      "fishing_best_quality": fishing_best_quality})
        if stop_reason != "completed":
            break
        if max_examples and total_examples >= max_examples:
            stop_reason = "example_limit"
            break
        if float(state.get("elapsed_before", 0.0)) + time.monotonic() - training_started >= total_budget:
            stop_reason = "time_limit"
            break

    # Always persist LAST, including a deliberate stop between epochs.
    elapsed_total = float(state.get("elapsed_before", 0.0)) + time.monotonic() - training_started
    state.update({"examples_seen": total_examples, "elapsed_total": elapsed_total})
    _atomic_torch_save(_make_payload(model, optimizer, model.config_dict(), vocab, state, fingerprint), last_path)
    return {"status": stop_reason, "device": str(device), "examples_seen": total_examples,
            "elapsed": elapsed_total, "preparation_seconds": preparation_seconds,
            "best_val_loss": best_val, "last_checkpoint": str(last_path),
            "best_checkpoint": str(best_path) if best_path.exists() else None,
            "train_losses": train_history, "val_losses": val_history,
            "fishing_best_quality": fishing_best_quality,
            "fishing_quality_history": fishing_quality_history,
            "parameters": model.parameter_count(), "vocab_size": len(vocab)}


def needs_clarification(prompt: str) -> bool:
    """Catch a small set of clearly context-dependent prompts in single-turn mode."""
    normalized = re.sub(r"\s+", " ", str(prompt).strip().lower().replace("ё", "е"))
    patterns = (
        r"^(?:что|как|почему|зачем|где|когда)\s+(?:это|так|он|она|они|его|ее|там|тут)\??$",
        r"^(?:сделай|исправь|объясни|расскажи|покажи)\s+(?:это|так|его|ее|там|тут)\.?$",
        r"^(?:а|и)\s*(?:почему|как|что|где)\??$",
    )
    return any(re.fullmatch(pattern, normalized) for pattern in patterns)


def generate_reply(checkpoint: str | Path, prompt: str, max_new_tokens: int = 64,
                   temperature: float = 0.8, top_k: int = 40,
                   repetition_penalty: float = 1.12, repetition_window: int = 32,
                   no_repeat_ngram_size: int = 3, top_p: float = 0.92,
                   system_prompt: str = "", candidate_count: int = 1):
    """Generate a reply with an optional instruction prefix.

    This compact model has no dedicated system-token channel, so the instruction
    is placed at the start of the user context. It is trimmed before the actual
    question if the context window is too small.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_checkpoint(Path(checkpoint), device)
    vocab = payload["vocab"]
    token_to_id = {token: index for index, token in enumerate(vocab)}
    user_id = token_to_id.get("<user>", 3)
    assistant_id = token_to_id.get("<assistant>", 4)
    question_ids = [token_to_id.get(t, 1) for t in tokenize(prompt)]
    instruction_ids = [token_to_id.get(t, 1) for t in tokenize(system_prompt.strip())]
    # Keep the question intact; use any remaining context for the base instruction.
    available_instruction = max(0, model.config.context_size - len(question_ids) - 2)
    if available_instruction and instruction_ids:
        instruction_ids = instruction_ids[-available_instruction:]
    else:
        instruction_ids = []
    ids = [user_id, *instruction_ids, *question_ids, assistant_id]
    input_ids = torch.tensor([ids[-model.config.context_size:]], dtype=torch.long, device=device)
    prompt_length = input_ids.shape[1]
    candidate_count = max(1, min(7, int(candidate_count)))
    max_rounds = 3 if candidate_count > 1 else 1
    candidates = []
    inverse = vocab
    selected_round = 1
    for round_index in range(max_rounds):
        round_candidates = []
        for candidate_index in range(candidate_count):
            output, generation_confidence = model.generate(
                input_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
                repetition_penalty=repetition_penalty, repetition_window=repetition_window,
                no_repeat_ngram_size=no_repeat_ngram_size, top_p=top_p,
                return_confidence=True,
            )
            generated_ids = output[0].tolist()[prompt_length:]
            generated_tokens = [inverse[int(token_id)] for token_id in generated_ids
                                if 0 <= int(token_id) < len(inverse) and inverse[int(token_id)] not in SPECIAL]
            answer = detokenize(generated_tokens).strip()
            trigrams = [tuple(generated_tokens[i:i + 3])
                        for i in range(max(0, len(generated_tokens) - 2))]
            repeat_rate = ((len(trigrams) - len(set(trigrams))) / len(trigrams)
                           if trigrams else 0.0)
            confidence = max(0.0, min(1.0, float(generation_confidence)))
            has_text = bool(answer and any(char.isalnum() for char in answer))
            score = 70.0 * confidence + 20.0 * (1.0 - repeat_rate) + (10.0 if has_text else 0.0)
            item = {
                "candidate": len(candidates) + len(round_candidates) + 1,
                "round": round_index + 1,
                "text": answer,
                "confidence": confidence,
                "repeat_rate": repeat_rate,
                "score": score,
                "acceptable": bool(has_text and repeat_rate <= 0.20 and score >= 45.0),
            }
            round_candidates.append(item)
        candidates.extend(round_candidates)
        accepted = [item for item in round_candidates if item["acceptable"]]
        if accepted:
            selected_round = round_index + 1
            break
        selected_round = round_index + 1

    accepted_candidates = [item for item in candidates if item["acceptable"]]
    ranking_pool = accepted_candidates or candidates
    best = max(ranking_pool, key=lambda item: (item["score"], item["confidence"], len(item["text"])))
    payload["_generation_confidence"] = best["confidence"]
    payload["_smart_generation"] = {
        "enabled": candidate_count > 1,
        "candidate_count": candidate_count,
        "generated_count": len(candidates),
        "attempts": selected_round,
        "selected_candidate": best["candidate"],
        "score": best["score"],
        "accepted": bool(accepted_candidates),
        "candidates": candidates,
    }
    return best["text"], model, payload
