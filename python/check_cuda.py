#!/usr/bin/env python3
"""CUDA/AMP smoke test for the local NON'S MiniGPT environment."""
from __future__ import annotations

import sys

import torch

from non_mini_gpt import MiniGPTConfig, NonMiniGPT


def main() -> int:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("CUDA не обнаружена. Brain Labs сможет работать на CPU, но GPU-обучение недоступно.")
        return 2

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU: {props.name}")
    print(f"VRAM: {props.total_memory / (1024 ** 3):.2f} GiB")
    print(f"Compute capability: {props.major}.{props.minor}")

    config = MiniGPTConfig(vocab_size=512, context_size=64)
    model = NonMiniGPT(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    inputs = torch.randint(1, config.vocab_size, (32, config.context_size), device=device)
    targets = torch.randint(1, config.vocab_size, (32,), device=device)

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model.forward_last(inputs)
        loss = torch.nn.functional.cross_entropy(logits, targets)
    if not torch.isfinite(loss):
        raise RuntimeError("CUDA smoke test produced non-finite loss.")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()

    if not all(torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise RuntimeError("CUDA smoke test produced non-finite model weights.")
    print(f"CUDA + FP16 + backward: OK (loss={float(loss.item()):.5f})")
    print("Окружение готово к локальному smoke-training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
