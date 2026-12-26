# ScratchAiLearnAddition

Universal trainable language-model extension for TurboWarp.

## Current version
**AI Trainer extension v1.2.1** — Brain v4 deep-MLP support with Brain v1/v2 loading compatibility, model-size guard and reusable MLP v3 inference buffers. The browser trainer also supports experimental Transformer Brain v3 and optional WebGPU training for MLP v3.

## Files
- `extensions/ai-trainer.js` — standalone TurboWarp custom extension.

## Load in TurboWarp
1. Open the TurboWarp editor.
2. Open **Add Extension** and choose **Custom Extension**.
3. Load the raw JavaScript file from this repository:
   `https://raw.githubusercontent.com/NEzmorin/ScratchAiLearnAddition/main/extensions/ai-trainer.js`
4. The extension adds the **AI Trainer** block palette.

## First training run
1. Use **add text for training** several times.
2. Run **prepare data context (4)**.
3. Run **create model embedding (32) hidden (128) layers (3)**.
4. Run **train model steps (100) learning rate (0.01)** repeatedly.
5. Check **training loss**, **training examples**, **model status**.
6. Use **predict next token** or **generate tokens** to test it.
7. Save weights with **export brain JSON** or **download brain file**.

## Model design
- Word-and-punctuation tokenizer (lowercased).
- Fixed vocabulary built during data preparation.
- Context window of 1–64 tokens for newly created MLP v3 models (legacy Brain v1/v2 retain their original 1–12 context format).
- Trainable token embeddings.
- New Brain v3 MLP architecture (format v4) with 2–6 configurable tanh hidden layers.
- Brain v1 single-hidden-layer and Brain v2 two-hidden-layer models remain loadable and trainable without changing their existing architecture.
- Softmax next-token output.
- Backpropagation and Adam optimizer.
- The TurboWarp extension's training block performs sequential Adam updates; the browser trainer has a separate mini-batch path.
- Conversational reply sampling masks padding/unknown/role tokens, samples from the top 20 candidates and applies a mild repeat penalty.

This is a small educational neural language model, not a modern large language model. A low training loss does not guarantee coherent answers or generalization. Generation quality depends heavily on corpus size, diversity, vocabulary and model capacity.

## Experimental thinking mode

The standalone browser trainer includes a Chat mode called **Размышление**. It samples candidate continuations and ranks them using model likelihood plus heuristic checks for topical overlap, directness, answer length, repetition and a narrow set of explicit internal contradictions. A concept scoring at least 90% is selected directly without generating new final drafts; when all concepts are below 70%, more candidates are generated and no final answer is created from the weak set. These are heuristic scores, not a trained semantic critic or fact-checker, and they cannot establish factual correctness.

## User preference memory

The browser Chat tab has a separate local preference profile. Repeated explicit requests can enable shorter or more detailed answers and emoji preferences. The profile is stored in browser local storage, is not included in brain JSON, and never changes neural weights or optimizer state. A preference requires two confirmations and can be cleared from the Chat tab.

## Adaptive learning from corrections

The browser trainer has an opt-in **Адаптивное обучение на исправлениях** setting in the Chat tab. When enabled, clicking **В датасет** on an explicit answer correction performs a small guarded online update of the weights (4–32 updates), then autosaves locally. It supports MLP v1/v2/v3 and works independently of fast/thinking generation mode. Transformer v3 is not supported by the TurboWarp extension. Ordinary chat messages do not trigger training. The update is rolled back if values become non-finite or the correction loss deteriorates substantially. This small update can overfit one correction; use the regular dataset trainer and held-out tests as well.

## Intelligence regression tests

The Eval tab offers a built-in categorized test pack, a six-check self-test for preference memory, and a local comparison history across model runs. See [Models/README.md](Models/README.md) for coverage and scoring limitations.

## Brain format
JSON format identifier: `ScratchAiLearnAddition.Brain`.
- Version 1: legacy single-hidden-layer MLP.
- Version 2: two-hidden-layer MLP (`W1/b1`, `Wmid/bmid`) with output head (`W2/b2`).
- Version 3: experimental causal Transformer used by the browser trainer; not supported by the TurboWarp extension.
- Version 4: configurable deep MLP v3 with 2–6 hidden layers.
- Version 5: experimental multi-head, multi-block Transformer v4; supported by the browser trainer and optional PyTorch engine, not by the TurboWarp extension.
Brain JSON includes vocabulary, model weights, Adam optimizer state and basic training metrics.

## Important limits
- Text input: up to 20,000 characters per call.
- Total raw text: up to 500,000 characters.
- Vocabulary: up to 12,000 tokens.
- Prepared examples: up to 50,000.
- Train command: up to 2,000 examples per call.
- New MLP v3 limits: embedding up to 256, hidden width up to 512, context up to 64, and 2–6 hidden layers. Large configurations can require substantial memory and may run slowly in TurboWarp.

## Compatibility
The extension is independent of any chat interface or specific AI brand. It loads Brain v1, v2 and v4 MLP files and exports new models as format v4. Transformer Brain v3 (format v3) and Transformer v4 (format v5) are not supported by the TurboWarp extension; Transformer v4 can be trained by the browser trainer or optional Python engine.

## Browser trainer

`Models/BrainLabsAi.html` is the standalone Brain Lab trainer. CPU is the default device. Legacy MLP v1/v2 use the CPU Web Worker kernel; new MLP v3 uses mini-batch gradient accumulation with one Adam update per batch. An optional **Устройство: GPU (WebGPU)** switch selects an experimental WebGPU backend for MLP v3. The GPU backend performs forward, backpropagation and Adam updates in compute shaders, using GPU micro-batches of up to four examples per update. If WebGPU is missing or fails, training falls back to CPU. Actual GPU speed depends on browser and adapter and has not been validated on all hardware. New browser-created models default to MLP v3 with 2–6 hidden layers and a 3,000,000-parameter cap; the model UI supports vocabulary up to 12,000, embedding 256, hidden width 512 and context 64, subject to that parameter cap. Transformer v3 remains a one-head, one-block experiment. Transformer v4 adds adjustable 1–8 attention heads, 1–4 blocks, FFN width and context up to 64; Transformer v3 still uses the sequential CPU fallback; Transformer v4 now uses batch gradient accumulation and a dedicated CPU Web Worker pool (up to four workers, leaving one logical thread for the UI). WebGPU training is still limited to MLP v3.

### Large JSONL corpus import

Brain Lab's folder importer reads large JSONL/NDJSON files incrementally from disk using the browser File Streams API. The current limit is 2 GiB per file / 2 GiB total per scan. It does not materialize the whole corpus in memory; it scans for vocabulary statistics and then reopens the selected files to stream training examples on each epoch. The Den4ikAI/russian_dialogues schema (question, answer, relevance) is supported directly: rows with relevance = 0 are excluded, malformed JSONL lines are counted, and a deterministic ~10% content-hash validation split is held out from training. See Models/README.md for details and caveats.

## License
MIT


## Text understanding prototype

The browser Brain Lab includes an inspectable rule-based analyzer for negation, intent, sentiment cues, possible sarcasm, colloquial language and salient words. It is an experimental preprocessing/diagnostic layer, not a trained classifier, and it does not modify generated responses yet. See [Models/README.md](Models/README.md) for its current limits.


## Experimental Transformer Brain v3 and v4

The browser trainer offers Transformer Brain v3 (one causal attention head and one block) and Transformer v4 (multi-head attention with 1–4 blocks and adjustable FFN width). Transformer v4 is a compact query-state experiment: each block updates the final-position query while key/value memory is projected from the embedded context positions. It is not a full standard decoder that recomputes every token position at every block. Transformer v4 is saved as Brain format v5 and is not currently supported by the TurboWarp extension. MLP v3 remains the architecture that can be exported to and trained in the extension.

## Python desktop application

The `python/` directory now contains the standalone PySide6 + PyTorch Brain Lab desktop app. Start it with `python/run_windows.bat` after following the complete Windows setup in [python/README.md](python/README.md). The console-style UI includes Brain v1–v5 import/export, MLP and Transformer architectures, streaming corpus import, manual/auto/smart training, CUDA/CPU selection, checkpoints, chat, preference memory, text analysis and Eval. The old HTML app is still present as a compatibility/reference UI; the desktop app does not require it or a local web server. PyTorch must be installed separately using the official selector so the desired CUDA build is not replaced by a generic pip dependency.

## Native Python Brain Labs Studio

The repository includes a native Windows desktop application for NON'S MiniGPT v1.0.
It uses Python, PySide6 and PyTorch; it does not use HTML or a browser UI.

### Start in VS Code (Windows)

1. Open the repository folder in VS Code.
2. Open a terminal in the `python` directory.
3. Create and activate a virtual environment:
   `py -3.11 -m venv .venv`
   `\.venv\Scripts\Activate.ps1`
4. Install the desktop dependencies:
   `python -m pip install --upgrade pip`
   `python -m pip install -r requirements.txt`
5. Install the PyTorch build suitable for your CUDA driver from the official PyTorch installation selector. Then verify CUDA:
   `python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`
6. Run the local CUDA/FP16 smoke test:
   `python check_cuda.py`
   If CUDA is unavailable, the script reports it and exits with code 2; CPU mode in Brain Labs remains available.
7. Launch Brain Labs:
   `python main.py`

The app stores MiniGPT checkpoints under `%LOCALAPPDATA%\NONsBrainLabs\models`.
`LAST.pt` is the latest resumable checkpoint; `BEST.pt` is updated only when validation loss improves.
The legacy Brain JSON/autosave files are not overwritten by MiniGPT training.

### NON'S MiniGPT v1.0

- Causal multi-head Transformer decoder with tied token embedding/output weights.
- Initial configuration: 32-dimensional embeddings, 4 heads, 2 decoder blocks, context 64, vocabulary up to 12,000.
- Streaming dataset input for JSONL, NDJSON, JSON, CSV, TSV and TXT.
- CUDA mixed precision is optional; CPU mode remains available.
- Training reports preparation separately from training, tracks train/validation loss, and saves atomic checkpoints.
- The time ring represents elapsed time against the configured time budget; it is not the fraction of the dataset processed.

This is an experimental compact language model. GPU speed and response quality must be measured locally on the target machine; passing CI tests does not establish a performance or quality win over the previous model.