# Non's GPU Trainer

This is a separate Python training path for Non's. It leaves `Models/BrainLabsAi.html` unchanged.

## Compatibility with BrainLabsAi

The trainer now mirrors the browser model's **Brain v1** architecture:

- token vocabulary with the reserved IDs `<pad>`, `<unk>`, `<eos>`, `<user>`, `<assistant>`;
- context size up to 12, embedding size up to 48, hidden size up to 128, vocabulary up to 1200;
- token embedding -> flattened context -> tanh hidden layer -> vocabulary logits;
- the same per-token training objective: predict assistant-response tokens and EOS from the preceding context.

The Python trainer can import a Brain JSON exported by the browser and exports a new `ScratchAiLearnAddition.Brain` JSON after training. That JSON is intended to be loaded by the existing BrainLabsAi import control.

## Dataset formats

- `.jsonl` / `.ndjson`: one JSON object per line;
- `.txt`: one text record per line.

The Hugging Face `Den4ikAI/russian_dialogues` dataset uses `question`, `answer`, and `relevance`. Rows with `relevance=0` are excluded by default because the dataset card describes them as shuffled/negative pairs. Use `--include-irrelevant` only for experiments; those pairs receive a low weight.

The vocabulary pass and training pass stream records from disk. A bounded shuffle buffer is used rather than loading the full 1.4 GB corpus into RAM. The vocabulary candidate counter is bounded too, so very rare tokens may be approximated when the corpus has an unusually large number of unique tokens.

## Install on Windows

Create a virtual environment with the Python version supported by the current PyTorch Windows wheel:

```powershell
py -3.14 -m venv Trainer/.venv
Trainer/.venv/Scripts/python.exe -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch build using the official selector for **Windows + Pip + Python + CUDA**:

https://pytorch.org/get-started/locally/

Then verify CUDA:

```powershell
Trainer/.venv/Scripts/python.exe -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

Do not assume that the NVIDIA driver's reported CUDA version is the PyTorch wheel version. Use the install command produced by the official selector. `requirements.txt` intentionally does not pin a PyTorch wheel because the correct CUDA wheel depends on the current PyTorch release.

## Run smoke tests

\`\`\`powershell
Trainer/.venv/Scripts/python.exe -m unittest discover -s Trainer -p test_*.py
\`\`\`

## Train

First test on a small slice:

```powershell
Trainer/.venv/Scripts/python.exe Trainer/main.py --data "D:\\Data\\dialogs.jsonl" --max-records 5000 --max-steps 100 --out Trainer/checkpoints
```

Then run the full dataset (remove both test limits):

```powershell
Trainer/.venv/Scripts/python.exe Trainer/main.py --data "D:\\Data\\dialogs.jsonl" --epochs 1 --batch-size 256 --out Trainer/checkpoints
```

## Import and continue from the browser model

1. In BrainLabsAi, export/download the current brain JSON.
2. Pass that file to `--import-brain`:

```powershell
Trainer/.venv/Scripts/python.exe Trainer/main.py --data "D:\\Data\\dialogs.jsonl" --import-brain "D:\\Data\\nons-brain-trained.json" --epochs 1 --out Trainer/checkpoints
```

## Resume Python training

```powershell
Trainer/.venv/Scripts/python.exe Trainer/main.py --data "D:\\Data\\dialogs.jsonl" --resume Trainer/checkpoints/latest.pt --epochs 2 --out Trainer/checkpoints
```

The resume checkpoint stores model weights, Adam moments, vocabulary, epoch/batch position and dataset file size. Keep the same dataset file and training options when resuming.

## Use the exported model in BrainLabsAi

After a training save, import:

`Trainer/checkpoints/nons-brain-trained.json`

in the existing BrainLabsAi page. It uses the browser app's native Brain v1 JSON schema, including parameter matrices and Adam state.

The implementation is a compatibility-oriented first release. Validate on a small sample and compare output quality before committing to a multi-million-row run. Training speed depends on data parsing, batch size, model dimensions and GPU; benchmark on your machine rather than assuming a fixed speedup.
