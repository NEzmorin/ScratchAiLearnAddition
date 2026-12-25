# NON'S MiniGPT v1.0 — implementation plan

## Goal
Build a compact GPT-style autoregressive decoder that demonstrably beats the previous Brain model on a fixed evaluation set, while remaining exportable to a later Scratch/TurboWarp runtime.

## Frozen initial target
- Vocabulary: up to 12,000 tokens (measure the real corpus).
- Context: 64 tokens.
- Embedding: 32.
- Attention heads: 4.
- Decoder blocks: 2.
- FFN width: 64.
- Tied token embedding/output projection.
- Batch-size benchmark candidates: 128, 256, 512, 1024.
- Target parameter budget: below 450,000.
- GPU mixed precision only after numerical and speed tests.

These are initial benchmark settings, not a promise of 15–20 second full-corpus training.

## Architecture
A true causal decoder: all positions are represented at every layer, each attention head is masked against future positions, and every position predicts the next token. Input token embeddings are tied to the output projection.

## Work stages
1. Keep the existing Brain engine and old model as the baseline.
2. Correct data parsing, reserved-token handling, checkpoint safety, and Eval scoring.
3. Add deterministic tests for model shape, causal masking, tied weights, loss masking, and parameter count.
4. Integrate MiniGPT training, checkpoint save/resume, validation, and generation into the shared engine.
5. Benchmark data preparation separately from GPU training; sweep batch sizes and AMP modes.
6. Compare old model and MiniGPT on identical datasets, token budgets, and held-out Eval cases.
7. Only then design the Scratch/TurboWarp inference/export format.

## Audit ledger
Initial findings are being rechecked against the current branch before being called bugs. Some earlier observations are already handled in the current code, including weighted validation loss and avoiding per-batch CUDA host synchronization in the shared engine. Do not treat historical observations as current defects without verification.

## Acceptance criteria
- All CPU tests pass.
- CUDA smoke test passes on the target GPU when run locally.
- No checkpoint corruption after a simulated preparation or training exception.
- No train/validation leakage for exact duplicate records.
- Eval accounts for token order and repeated words.
- Parameter count is measured from the instantiated model.
- Benchmark reports preprocessing time, training time, tokens/sec, examples/sec, validation time, and checkpoint time separately.
- New model is not declared better unless it wins on the same held-out test set.
