"""GPU trainer that imports/exports the ScratchAiLearnAddition Brain v1 format."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from dataset import build_vocab, iter_batches
from model import BrainMLP

BRAIN_FORMAT = "ScratchAiLearnAddition.Brain"
PARAMETERS = {
    "embeddings": "embedding.weight",
    "W1": "fc1.weight",
    "b1": "fc1.bias",
    "W2": "fc2.weight",
    "b2": "fc2.bias",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Non's BrainLabsAi-compatible MLP on the NVIDIA GPU."
    )
    parser.add_argument("--data", required=True, help="TXT, JSONL or NDJSON corpus")
    parser.add_argument("--out", default="Trainer/checkpoints")
    parser.add_argument("--epochs", type=int, default=1, help="Total target epochs")
    parser.add_argument("--context", type=int, default=12)
    parser.add_argument("--embedding", type=int, default=48)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--vocab-limit", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Learning rate; defaults to imported Brain rate or 0.001")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Maximum additional steps in this run; 0 means unlimited")
    parser.add_argument("--max-records", type=int, default=0,
                        help="Optional record limit for a small test run")
    parser.add_argument("--shuffle-buffer", type=int, default=512)
    parser.add_argument("--include-irrelevant", action="store_true",
                        help="Also train on relevance=0 rows (not recommended)")
    parser.add_argument("--import-brain", default="",
                        help="Initialize from BrainLabsAi JSON exported by the browser")
    parser.add_argument("--resume", default="",
                        help="Resume this trainer's .pt checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def _check_config(vocab: list[str], context: int, embedding: int, hidden: int) -> None:
    if not 5 <= len(vocab) <= 1200:
        raise ValueError(f"BrainLabsAi supports 5..1200 tokens, got {len(vocab)}")
    if not 1 <= context <= 12:
        raise ValueError(f"BrainLabsAi supports context size 1..12, got {context}")
    if not 1 <= embedding <= 48:
        raise ValueError(f"BrainLabsAi supports embedding size 1..48, got {embedding}")
    if not 1 <= hidden <= 128:
        raise ValueError(f"BrainLabsAi supports hidden size 1..128, got {hidden}")
    if vocab[:5] != ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>"]:
        raise ValueError("Vocabulary is missing or reorders BrainLabsAi special tokens")


def _load_brain_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        brain = json.load(handle)
    if brain.get("format") != BRAIN_FORMAT or brain.get("formatVersion") != 1:
        raise ValueError("Expected ScratchAiLearnAddition.Brain JSON format version 1")
    if not isinstance(brain.get("vocab"), list) or not isinstance(brain.get("model"), dict):
        raise ValueError("Brain JSON does not contain vocab/model")
    model = brain["model"]
    _check_config(
        brain["vocab"], int(model["contextSize"]),
        int(model["embeddingSize"]), int(model["hiddenSize"]),
    )
    if int(model.get("vocabSize", -1)) != len(brain["vocab"]):
        raise ValueError("Brain JSON vocabSize does not match vocab length")
    return brain


def _load_brain_weights(
    brain: dict[str, Any], model: BrainMLP, optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    source = brain["model"]
    mapping = {
        "embeddings": model.embedding.weight,
        "W1": model.fc1.weight,
        "b1": model.fc1.bias,
        "W2": model.fc2.weight,
        "b2": model.fc2.bias,
    }
    moments = source.get("m") or {}
    variances = source.get("vAdam") or {}
    step = int(source.get("t") or 0)
    with torch.no_grad():
        for key, parameter in mapping.items():
            value = torch.as_tensor(source[key], dtype=parameter.dtype, device=device)
            if tuple(value.shape) != tuple(parameter.shape):
                raise ValueError(
                    f"Brain parameter {key} shape {tuple(value.shape)} "
                    f"does not match {tuple(parameter.shape)}"
                )
            parameter.copy_(value)
            if key in moments and key in variances:
                exp_avg = torch.as_tensor(moments[key], dtype=parameter.dtype, device=device)
                exp_avg_sq = torch.as_tensor(variances[key], dtype=parameter.dtype, device=device)
                if exp_avg.shape != parameter.shape or exp_avg_sq.shape != parameter.shape:
                    raise ValueError(f"Brain Adam state shape mismatch for {key}")
                optimizer.state[parameter] = {
                    "step": torch.tensor(float(step)),
                    "exp_avg": exp_avg.clone(),
                    "exp_avg_sq": exp_avg_sq.clone(),
                }
    return int((brain.get("training") or {}).get("steps", step))


def _as_list(tensor: torch.Tensor):
    return tensor.detach().cpu().tolist()


def _export_brain(
    path: Path,
    model: BrainMLP,
    optimizer: torch.optim.Optimizer,
    vocab: list[str],
    steps: int,
    last_loss: float,
    learning_rate: float,
) -> None:
    params = {
        "embeddings": model.embedding.weight,
        "W1": model.fc1.weight,
        "b1": model.fc1.bias,
        "W2": model.fc2.weight,
        "b2": model.fc2.bias,
    }
    weights: dict[str, Any] = {}
    first_moment: dict[str, Any] = {}
    second_moment: dict[str, Any] = {}
    adam_step = 0
    for key, parameter in params.items():
        weights[key] = _as_list(parameter)
        state = optimizer.state.get(parameter, {})
        exp_avg = state.get("exp_avg", torch.zeros_like(parameter))
        exp_avg_sq = state.get("exp_avg_sq", torch.zeros_like(parameter))
        first_moment[key] = _as_list(exp_avg)
        second_moment[key] = _as_list(exp_avg_sq)
        raw_step = state.get("step", 0)
        if torch.is_tensor(raw_step):
            raw_step = raw_step.item()
        adam_step = max(adam_step, int(raw_step))

    config = {
        "contextSize": model.context_size,
        "embeddingSize": model.embedding_size,
        "hiddenSize": model.hidden_size,
        "vocabSize": model.vocab_size,
    }
    brain_model = {
        "version": 1,
        **config,
        **weights,
        "m": first_moment,
        "vAdam": second_moment,
        "t": adam_step,
    }
    brain = {
        "format": BRAIN_FORMAT,
        "formatVersion": 1,
        "vocab": vocab,
        "contextSize": model.context_size,
        "model": brain_model,
        "training": {
            "steps": int(steps),
            "loss": float(last_loss),
            "trainLoss": float(last_loss),
            "validationLoss": 0.0,
            "learningRate": float(learning_rate),
        },
        "settings": {"systemPrompt": ""},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(brain, handle, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def _save_checkpoint(
    path: Path,
    model: BrainMLP,
    optimizer: torch.optim.Optimizer,
    vocab: list[str],
    config: dict[str, int],
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    last_loss: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "vocab": vocab,
        "config": config,
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "last_loss": last_loss,
        "seed": args.seed,
        "data_path": str(Path(args.data).resolve()),
        "data_size": Path(args.data).stat().st_size,
        "include_irrelevant": args.include_irrelevant,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.log_every < 1:
        raise SystemExit("epochs, batch-size and log-every must be positive")
    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"Dataset file not found: {data_path}")
    if args.resume and args.import_brain:
        raise SystemExit("Use either --resume or --import-brain, not both")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True

    checkpoint = None
    imported_brain = None
    if args.resume:
        # Only load .pt checkpoints created by this local trainer.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        vocab = checkpoint["vocab"]
        config = checkpoint["config"]
        args.context = int(config["context"])
        args.embedding = int(config["embedding"])
        args.hidden = int(config["hidden"])
    elif args.import_brain:
        imported_brain = _load_brain_json(args.import_brain)
        vocab = imported_brain["vocab"]
        model_config = imported_brain["model"]
        args.context = int(model_config["contextSize"])
        args.embedding = int(model_config["embeddingSize"])
        args.hidden = int(model_config["hiddenSize"])
        config = {
            "context": args.context, "embedding": args.embedding,
            "hidden": args.hidden, "vocab_size": len(vocab),
        }
    else:
        print("Building vocabulary in a streaming pass...")
        vocab = build_vocab(
            data_path,
            max_vocab=args.vocab_limit,
            max_records=args.max_records,
            include_irrelevant=args.include_irrelevant,
        )
        config = {
            "context": args.context, "embedding": args.embedding,
            "hidden": args.hidden, "vocab_size": len(vocab),
        }

    _check_config(vocab, args.context, args.embedding, args.hidden)
    if len(vocab) != int(config["vocab_size"]):
        raise SystemExit("Checkpoint vocabulary size and model config do not match")

    model = BrainMLP(
        len(vocab), args.context, args.embedding, args.hidden
    ).to(device)
    if args.learning_rate is None:
        imported_lr = (imported_brain or {}).get("training", {}).get("learningRate")
        try:
            imported_lr = float(imported_lr)
        except (TypeError, ValueError):
            imported_lr = 0.001
        args.learning_rate = imported_lr if imported_lr > 0 else 0.001

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8
    )

    start_epoch = 0
    skip_steps = 0
    global_step = 0
    last_loss = 0.0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # The checkpoint optimizer state is authoritative for the resumed run.
        args.learning_rate = float(optimizer.param_groups[0]["lr"])
        start_epoch = int(checkpoint.get("epoch", 0))
        skip_steps = int(checkpoint.get("step_in_epoch", 0))
        global_step = int(checkpoint.get("global_step", 0))
        last_loss = float(checkpoint.get("last_loss", 0.0))
        old_size = checkpoint.get("data_size")
        if old_size is not None and int(old_size) != data_path.stat().st_size:
            raise SystemExit("Dataset file size changed since checkpoint; refusing an unsafe resume.")
        print(f"Resumed checkpoint: epoch {start_epoch + 1}, step {global_step:,}")
    elif imported_brain is not None:
        global_step = _load_brain_weights(imported_brain, model, optimizer, device)
        print(f"Imported BrainLabsAi JSON: {len(vocab):,} tokens, {global_step:,} steps")

    if args.batch_size > 1:
        print(
            "Note: batch_size > 1 changes BrainLabsAi's original per-example Adam "
            "update granularity. Use --batch-size 1 for closest optimizer-step "
            "continuity with browser training."
        )

    output = Path(args.out)
    checkpoint_path = output / "latest.pt"
    export_path = output / "nons-brain-trained.json"
    run_steps = 0
    completed_any_batch = False

    for epoch in range(start_epoch, args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs} starting...")
        epoch_batches = iter_batches(
            data_path, vocab, args.context, args.batch_size,
            seed=args.seed + epoch,
            shuffle_buffer=args.shuffle_buffer,
            max_records=args.max_records,
            include_irrelevant=args.include_irrelevant,
        )
        step_in_epoch = 0
        epoch_loss = 0.0
        epoch_count = 0
        for batch_index, (x_rows, y_rows) in enumerate(epoch_batches):
            if batch_index < (skip_steps if epoch == start_epoch else 0):
                continue
            x = torch.tensor(x_rows, dtype=torch.long).to(device, non_blocking=True)
            y = torch.tensor(y_rows, dtype=torch.long).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            # BrainLabsAi clamps each individual gradient element to [-5, 5].
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.clamp_(-5.0, 5.0)
            optimizer.step()

            last_loss = float(loss.detach().item())
            epoch_loss += last_loss
            epoch_count += 1
            global_step += 1
            run_steps += 1
            step_in_epoch = batch_index + 1
            completed_any_batch = True

            if global_step % args.log_every == 0:
                average = epoch_loss / max(1, epoch_count)
                print(
                    f"epoch={epoch + 1} step={global_step:,} "
                    f"batch_loss={last_loss:.4f} epoch_avg={average:.4f}"
                )
            if args.max_steps and run_steps >= args.max_steps:
                break

        # If max_steps stopped the iterator, this is a resumable mid-epoch save.
        iterator_exhausted = run_steps < args.max_steps if args.max_steps else True
        if args.max_steps and run_steps >= args.max_steps:
            next_epoch, next_step = epoch, step_in_epoch
        else:
            next_epoch, next_step = epoch + 1, 0

        if epoch_count == 0 and not completed_any_batch:
            raise SystemExit(
                "No training examples were produced. Verify the JSONL fields and relevance labels."
            )

        _save_checkpoint(
            checkpoint_path, model, optimizer, vocab, config,
            next_epoch, next_step, global_step, last_loss, args,
        )
        _export_brain(
            export_path, model, optimizer, vocab, global_step,
            last_loss, args.learning_rate,
        )
        average = epoch_loss / max(1, epoch_count)
        print(f"Saved PyTorch checkpoint: {checkpoint_path}")
        print(f"Exported BrainLabsAi JSON: {export_path}")
        if args.max_steps and run_steps >= args.max_steps:
            print(f"Reached this run's step limit ({args.max_steps}).")
            break
        if not iterator_exhausted and epoch_count == 0:
            break

    if not completed_any_batch:
        print("No new batches were trained. Existing checkpoint/export were left unchanged.")


if __name__ == "__main__":
    main()
