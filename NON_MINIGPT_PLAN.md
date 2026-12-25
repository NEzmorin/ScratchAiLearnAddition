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

## Implementation status

### Added
- `python/non_mini_gpt.py`: causal multi-head decoder, tied embeddings/output weights, next-token loss, fixed-length sequence packing, and generation that blocks structural role tokens.
- `python/test_non_mini_gpt.py`: CPU tests for forward shape, causal masking, tied weights, padding-target masking, record boundaries, and parameter budget.
- CI now runs the MiniGPT test module.

### Corrected in the shared engine
- Literal role/special-token strings inside user data are escaped before tokenization.
- String/boolean false relevance values are filtered consistently; invalid relevance strings are not silently accepted.
- Ambiguous multi-column CSV rows are skipped instead of being silently re-labelled as plain text.
- Eval uses token multiplicities and sequence order, not only unique-word sets.
- Model weights remain in the Brain JSON while dataset/cache preparation runs; an injected preparation failure cannot leave the original brain without its weights.
- Brain validation rejects non-finite parameters.
- Previous best checkpoints are archived before a new training run, so the UI cannot mistake an old result for the new run's best.
- Train loss aggregation uses example weights correctly; preparation and training time are reported separately.

### Corrected in the legacy v4 CLI
- Relevance parsing, special-token escaping, CSV fallback, and per-epoch shuffle seeding.
- Full shared Brain tensor-shape and finite-value validation.
- JSON weights are retained until loader preparation is complete.
- Weighted loss aggregation no longer forces a CUDA host synchronization every batch.
- Unexpected training exceptions attempt an emergency checkpoint.
- Preparation and training times are reported separately.

### Implemented in the Python desktop branch
- `python/mini_gpt_engine.py`: streamed corpus scan and training examples, deterministic content-hash validation split, small-corpus all-train fallback, bounded shuffle buffer, weighted next-token loss, time/example/epoch limits, CUDA AMP option, gradient clipping, train/validation loss, atomic BEST/LAST checkpoints, stale-checkpoint archival and finite-state emergency LAST recovery after unexpected batch errors.
- Resume restores model, optimizer moments, epoch, counters, vocabulary and dataset fingerprint. The selected learning rate is applied after optimizer restore.
- `python/studio_app.py` and `python/main.py`: native PySide6 desktop studio with Brain, Data, Training and Test tabs, empty time ring with adjacent time text, CUDA/CPU selector, live metrics, loss chart, checkpoint inspection, generation and safe stop.
- `python/test_mini_gpt_engine.py` and `python/test_studio_app.py`: CPU training/checkpoint and GUI smoke coverage.
- CI workflow now compiles the Python project and runs legacy engine tests, MiniGPT model tests, trainer tests, and both desktop UI smoke tests on Linux and Windows.
- `python/check_cuda.py`: local CUDA + FP16 + backward smoke test for the target GPU.

### Still to verify or build
- Run the full Linux and Windows CI suite against the final latest branch head after emergency recovery, the CUDA check script, and final UI adjustments.
- Install the selected CUDA-enabled PyTorch build and run a real smoke training on the user's RTX 5060; CI is CPU-only.
- Benchmark batch sizes and AMP modes on the target GPU, reporting preprocessing and training separately.
- Compare MiniGPT with the old model on the same held-out records and token budget; no quality win is claimed yet.
- Design and implement an explicit MiniGPT-to-Scratch/TurboWarp inference/export format. The existing extension does not currently execute this GPT architecture.

## Remaining audit items
- MiniGPT checkpoint fingerprints combine resolved path, size, modification time and the first/last 64 KiB of each dataset file; this is a sampled fingerprint, not a full-file cryptographic digest. A middle-only edit that preserves size and modification time could theoretically evade detection.
- The legacy shared-engine cache still relies on path/size/mtime plus metadata rather than a full content digest. A full digest must be designed without an excessive extra pass over multi-gigabyte corpora.
- MiniGPT falls back to training on all records if a tiny corpus hashes entirely into validation. If a small corpus has no validation records but does have training records, validation loss is reported as unavailable rather than being misrepresented as training loss.
- The old shared engine and legacy v4 CLI still have separate data-loading implementations. The next integration stage should consolidate them or formally retire the old CLI path to prevent future drift.

## Audit ledger
Historical findings are rechecked against current code before being called defects. Some observations from the earlier audit were already fixed before this branch (for example, weighted validation loss and reduced CUDA synchronization in the shared engine). The current implementation deliberately keeps the old model as a baseline.

## Acceptance criteria
- All CPU tests pass.
- CUDA smoke test passes on the target GPU when run locally.
- No checkpoint corruption after a simulated preparation or training exception.
- No train/validation leakage for exact duplicate records.
- Eval accounts for token order and repeated words.
- Parameter count is measured from the instantiated model.
- Benchmark reports preprocessing time, training time, tokens/sec, examples/sec, validation time, and checkpoint time separately.
- New model is not declared better unless it wins on the same held-out test set.
