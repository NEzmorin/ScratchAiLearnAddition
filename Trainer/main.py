"""Command-line trainer for the Non's experimental character MLP."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import build_vocab, iter_texts
from model import ContextMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Non's context MLP.")
    parser.add_argument("--data", required=True, help="TXT, JSONL or NDJSON corpus")
    parser.add_argument("--out", default="Trainer/checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--embedding", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means no limit")
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--resume", default="", help="Checkpoint path to resume")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def batches(path: str, vocab: dict[str, int], context: int, batch_size: int,
            device: torch.device):
    """Yield random context/next-character batches from each streamed record."""
    rng = random.Random(42)
    unk = vocab["<unk>"]
    for text in iter_texts(path):
        ids = [vocab.get(char, unk) for char in text]
        if len(ids) <= context:
            continue
        # Random windows per record; bounded memory to the current record.
        windows = min(max(1, len(ids) - context), max(batch_size * 4, 256))
        starts = [rng.randrange(0, len(ids) - context) for _ in range(windows)]
        for offset in range(0, len(starts), batch_size):
            selected = starts[offset:offset + batch_size]
            x = torch.tensor([ids[s:s + context] for s in selected],
                             dtype=torch.long, device=device)
            y = torch.tensor([ids[s + context] for s in selected],
                             dtype=torch.long, device=device)
            yield x, y


def main() -> None:
    args = parse_args()
    if args.context < 1 or args.batch_size < 1 or args.epochs < 1:
        raise SystemExit("context, batch-size and epochs must be positive")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("Building character vocabulary (streaming pass)...")
    vocab = build_vocab(args.data, args.max_chars)
    print(f"Vocabulary: {len(vocab)} characters")
    model = ContextMLP(len(vocab), args.context, args.embedding, args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_epoch = 0
    global_step = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("vocab") != vocab:
            raise SystemExit("Checkpoint vocabulary differs from current dataset.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0))
        global_step = int(checkpoint.get("step", 0))
        print(f"Resumed at epoch {start_epoch}, step {global_step}")

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        count = 0
        for x, y in batches(args.data, vocab, args.context, args.batch_size, device):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            count += 1
            global_step += 1
            if global_step % 50 == 0:
                print(f"epoch={epoch + 1} step={global_step} loss={running / count:.4f}")
            if args.max_steps and global_step >= args.max_steps:
                break

        if count == 0:
            raise SystemExit("No usable text records found. Check the dataset schema.")
        checkpoint_path = output / "latest.pt"
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "vocab": vocab,
            "config": {
                "context": args.context, "embedding": args.embedding,
                "hidden": args.hidden, "vocab_size": len(vocab),
            },
            "epoch": epoch + 1,
            "step": global_step,
        }, checkpoint_path)
        print(f"epoch={epoch + 1} average_loss={running / count:.4f}")
        print(f"Saved: {checkpoint_path}")
        if args.max_steps and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
