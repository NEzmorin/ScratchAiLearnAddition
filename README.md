# ScratchAiLearnAddition

Universal trainable language-model extension for TurboWarp.

## Current version
**AI Trainer extension v1.1.0** — Brain v2 format with Brain v1 loading compatibility. The browser trainer additionally supports experimental Transformer Brain v3.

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
3. Run **create model embedding (12) hidden (32)**.
4. Run **train model steps (100) learning rate (0.01)** repeatedly.
5. Check **training loss**, **training examples**, **model status**.
6. Use **predict next token** or **generate tokens** to test it.
7. Save weights with **export brain JSON** or **download brain file**.

## Model design
- Word-and-punctuation tokenizer (lowercased).
- Fixed vocabulary built during data preparation.
- Context window of 1–12 tokens.
- Trainable token embeddings.
- Two tanh hidden layers for newly created Brain v2 models.
- Brain v1 single-hidden-layer models remain loadable and trainable without changing their existing weights.
- Softmax next-token output.
- Backpropagation and Adam optimizer.
- Random one-example Adam updates.
- Conversational reply sampling masks padding/unknown/role tokens, samples from the top 20 candidates and applies a mild repeat penalty.

This is a small educational neural language model, not a modern large language model. A low training loss does not guarantee coherent answers or generalization. Generation quality depends heavily on corpus size, diversity, vocabulary and model capacity.

## Experimental thinking mode

The standalone browser trainer includes a Chat mode called **Размышление**. It samples several short candidate continuations, chooses a concept, generates two conditioned final drafts, and ranks them using model likelihood plus separate heuristic checks for topical keyword coverage, directness, answer length, repetition and a narrow set of explicit internal contradictions. The evaluator exposes its scores but is not a trained reasoning model, semantic critic or fact-checker; it cannot establish factual correctness.

## User preference memory

The browser Chat tab has a separate local preference profile. Repeated explicit requests can enable shorter or more detailed answers and emoji preferences. The profile is stored in browser local storage, is not included in brain JSON, and never changes neural weights or optimizer state. A preference requires two confirmations and can be cleared from the Chat tab.

## Adaptive learning from corrections

The browser trainer has an opt-in **Адаптивное обучение на исправлениях** setting in the Chat tab. When enabled, clicking **В датасет** on an explicit answer correction performs a small guarded online update of the weights (4–32 updates), then autosaves locally. It supports MLP v1/v2 and Transformer v3 and works independently of fast/thinking generation mode. Ordinary chat messages do not trigger training. The update is rolled back if values become non-finite or the correction loss deteriorates substantially. This small update can overfit one correction; use the regular dataset trainer and held-out tests as well.

## Intelligence regression tests

The Eval tab offers a built-in categorized test pack, a six-check self-test for preference memory, and a local comparison history across model runs. See [Models/README.md](Models/README.md) for coverage and scoring limitations.

## Brain format
JSON format identifier: `ScratchAiLearnAddition.Brain`.
- Version 1: legacy single-hidden-layer architecture.
- Version 2: two hidden layers (`W1/b1` and `Wmid/bmid`) with an output head (`W2/b2`).
Both versions include vocabulary, model weights, Adam optimizer state and basic training metrics.

## Important limits
- Text input: up to 20,000 characters per call.
- Total raw text: up to 500,000 characters.
- Vocabulary: up to 1,200 tokens.
- Prepared examples: up to 50,000.
- Train command: up to 2,000 optimizer steps per call.
- Model dimensions are capped to keep TurboWarp responsive.

## Compatibility
The extension is independent of any chat interface or specific AI brand. It loads Brain v1 and v2 files and exports new models as v2. External model formats are not automatically compatible; adapters/importers will be added separately when their formats are defined.

## Browser trainer

`Models/BrainLabsAi.html` is the standalone Brain Lab continuation trainer. It runs MLP training on the CPU using Web Workers and mini-batch gradient averaging; it does not use CUDA, WebGPU or a GPU backend. Its default worker setting leaves one logical CPU thread free for Windows and the interface, while the training tab allows manual worker, batch-size and pause adjustments. New browser-created models default to the two-layer MLP Brain v2, with a hard 330,000-parameter creation cap (the current supported maximum dimensions calculate to 302,768 parameters). The experimental one-head Transformer Brain v3 remains an optional choice and currently trains sequentially on one CPU thread.

### Large JSONL corpus import

Brain Lab's folder importer reads large JSONL/NDJSON files incrementally from disk using the browser File Streams API. The current limit is 2 GiB per file / 2 GiB total per scan. It does not materialize the whole corpus in memory; it scans for vocabulary statistics and then reopens the selected files to stream training examples on each epoch. The Den4ikAI/russian_dialogues schema (question, answer, relevance) is supported directly: rows with relevance = 0 are excluded, malformed JSONL lines are counted, and a deterministic ~10% content-hash validation split is held out from training. See Models/README.md for details and caveats.

## License
MIT


## Text understanding prototype

The browser Brain Lab includes an inspectable rule-based analyzer for negation, intent, sentiment cues, possible sarcasm, colloquial language and salient words. It is an experimental preprocessing/diagnostic layer, not a trained classifier, and it does not modify generated responses yet. See [Models/README.md](Models/README.md) for its current limits.


## Experimental Transformer Brain v3

The browser trainer defaults to two-layer MLP Brain v2 and also offers the experimental one-head causal Transformer Brain v3 with learned positional embeddings, residual connections and a feed-forward block. Existing Brain v1/v2 MLP models remain loadable and retain their old architecture. Brain v3 currently uses sequential CPU training; the existing Web Worker kernel remains for v1/v2. **TurboWarp extension support for Brain v3 is not included yet** and will be a separate porting/compatibility task.
