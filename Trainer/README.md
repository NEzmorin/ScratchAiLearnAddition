# Non's Studio — Python GPU Trainer

A separate Windows desktop trainer for the existing BrainLabsAi **Brain v1** model. The old HTML trainer and `main` branch are not modified.

## Features

- Native dark PySide6 desktop UI: training, datasets, model import/export and logs.
- PyTorch CUDA training. CUDA is required by default; no silent CPU fallback.
- Imports BrainLabsAi `ScratchAiLearnAddition.Brain` v1 JSON and exports the same format.
- Streaming JSONL, NDJSON, CSV, TSV, TXT and gzip line-oriented readers.
- Recognizes question/answer, user/assistant, prompt/response, Russian aliases, text records and common messages arrays.
- Skips `relevance <= 0` by default; shuffled negative pairs must not be learned as correct answers.
- Checkpoints include model, Adam state, vocabulary, dataset signature and exact batch cursor. Manual stop and step-limited runs can resume.
- Pause, continue, stop, periodic checkpointing and Brain JSON export.

## Model compatibility

Preserves BrainLabsAi Brain v1 parameter shapes and limits: vocabulary 5–1200; context 1–12; embedding 1–48; hidden 1–128. This is a next-token MLP, not a Transformer. Batch size above one changes optimizer update granularity compared with the browser's one-example Adam updates. Start at 256 for throughput; use 1 for closest optimizer-step continuity.

## Windows setup (Python 3.14)

The setup script creates isolated `Trainer/.venv`, installs the CUDA 12.8 PyTorch wheel, installs PySide6, then runs a real CUDA matrix test. PyTorch Windows supports Python 3.10–3.14, and CUDA 12.8 wheels are published for CPython 3.14 on Windows.

From repository root, run PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\Trainer\setup.ps1
```

If asked, paste the full path to Python 3.14 `python.exe`. This does not uninstall or alter other Python versions. If automatic CUDA install fails, use https://pytorch.org/get-started/locally/ and choose Windows / Pip / Python / CUDA 12.8 (or newer compatible CUDA). Do not install CPU-only PyTorch.

## Launch

```powershell
.\Trainer\.venv\Scripts\python.exe .\Trainer\main.py
```

Or run `main.py` from VS Code using interpreter `Trainer/.venv/Scripts/python.exe`.

## First test

1. Open **Datasets**, add a small JSONL file and click **Check format and examples**.
2. Open **Training**, keep CUDA required, set batch size 64–256, epochs 1, max steps 100.
3. Start and confirm backend shows CUDA / NVIDIA GPU.
4. Check `Trainer/checkpoints/latest.pt` and `nons-brain-trained.json` are created.
5. Import exported JSON into BrainLabsAi and test prompts.

For infinite training, set **Epochs = 0** and **Step limit = 0**. Stop to finish; the trainer writes a resumable checkpoint and Brain JSON. If stopped mid-epoch, Resume restores the exact next batch.

## Den4ikAI/russian_dialogues

Expected format is JSONL (one JSON object per line). Rows with `question`, `answer`, `relevance` are supported. `relevance=0` is skipped by default. Vocabulary building streams the file and keeps a bounded token counter; training uses a bounded shuffle buffer and batches rather than loading the corpus into RAM. A regular JSON array is not JSONL.

## Tests

```powershell
.\Trainer\.venv\Scripts\python.exe -m unittest discover -s .\Trainer -p "test_*.py"
```

## Current limitations

- First desktop implementation: run it on the target PC before calling it production-ready.
- Validation/held-out evaluation and generated-response quality tests are not yet integrated. Training loss alone does not prove conversational quality.
- Resume requires same dataset paths, sizes and modification times.
- GUI shows CUDA availability and allocated PyTorch VRAM, not NVIDIA utilization percentage yet.
- Mini-batch optimizer behavior differs from the HTML Smart trainer and will not reproduce its exact loss curve.
