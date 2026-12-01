# Non's PyTorch Trainer (starter)

This folder is a separate Python training path. It does not replace or modify `Models/BrainLabsAi.html`.

## What this starter does

- Reads TXT and JSONL corpora line by line (does not load the whole source file into RAM).
- Extracts common text fields and chat-style `messages` arrays.
- Builds a character vocabulary in a first streaming pass.
- Trains a small context-window MLP language model with PyTorch.
- Uses CUDA automatically when available and saves resumable checkpoints.

> This is a new baseline trainer, not yet a byte-for-byte port of the browser model. The dataset's exact schema and compatibility with the existing model export still need to be verified.

## Setup (Windows PowerShell)

From the repository root:

```powershell
py -3.14 -m venv Trainer/.venv
Trainer/.venv/Scripts/python.exe -m pip install --upgrade pip
Trainer/.venv/Scripts/python.exe -m pip install -r Trainer/requirements.txt
```

If the Python launcher is unavailable, use the full path to Python 3.14 to create the environment.

Install the PyTorch build recommended by the official selector at https://pytorch.org/get-started/locally/ for Windows + Pip + Python + CUDA. Then verify:

```powershell
Trainer/.venv/Scripts/python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Train

```powershell
Trainer/.venv/Scripts/python.exe Trainer/main.py --data path/to/dataset.jsonl --out Trainer/checkpoints --epochs 1
```

Useful options: `--context`, `--embedding`, `--hidden`, `--batch-size`, `--learning-rate`, `--max-steps`, and `--resume`.

Start with a small sample and modest batch size. GPU speed depends on the model, batch size, data throughput, and hardware; benchmark before choosing settings for a full corpus.
