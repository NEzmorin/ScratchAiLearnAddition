# AI Trainer — Brain Lab

A browser-only continuation trainer for brains exported by the TurboWarp extension in `extensions/ai-trainer.js`.

## Open

Open `trainer.html` in a modern browser. It has no build step and no external dependencies. All selected files are processed locally in the browser.

## Workflow

1. Load a brain JSON exported by the AI Trainer extension (`ScratchAiLearnAddition.Brain`, version 1).
2. Import dialogue pairs as JSON or CSV. For a ready Russian starter corpus, the [Tiny-Russian-Dialogs dataset](https://huggingface.co/datasets/Fmluder/Tiny-Russian-Dialogs) provides 125,000 synthetic `q`/`a` pairs and is marked CC0-1.0. Download its CSV from the dataset's Files tab, then load it into Brain Lab. The trainer defaults to importing at most 5,000 pairs; change the limit before import to use more or fewer. Accepted JSON forms:
   - `[{"user":"Привет","assistant":"Привет!"}]`
   - `[{"prompt":"Hi","response":"Hello!"}]`
   - `{"dialogs":[{"input":"Hi","output":"Hello!"}]}`
CSV headers `q,a` or `question,answer` are supported; JSON accepts these forms:
   - `[{"user":"Привет","assistant":"Привет!"}]` The trainer reserves complete dialogue pairs for validation (10% when there are at least 10 dialogues).
4. Choose the number of optimizer steps, learning rate, and UI chunk size; start training.
5. Download `nons-brain-trained.json`. Load that file using the extension's **load brain JSON** block.

## Compatibility and limitations

- Keeps the loaded model architecture, vocabulary, embeddings, dense-layer weights, and Adam state. No model is recreated.
- Training uses the same one-example Adam update and the same fixed beta/epsilon values as the extension. Work is divided into small asynchronous chunks to keep the page responsive.
- The Tiny-Russian-Dialogs source is synthetic, has many templated/reused answers, and is not multi-turn conversation data. Treat it as a starter experiment, not as a high-quality general conversational corpus.
- The vocabulary is fixed. Unseen words map to `<unk>`; the UI reports the unknown-token rate. It does not silently expand the vocabulary.
- Dialogue training requires the existing vocabulary to contain the `<assistant>` marker. It reconstructs the same assistant-target examples as `prepareDialogs`.
- Validation is split by whole dialogue pairs, not by token examples. Small datasets (<10 pairs) have no held-out validation split.
- This is a tiny next-token MLP, not a Transformer. Faster browser training does not change the model's capacity or turn it into a general-purpose chatbot.
- The system prompt is stored in `settings.systemPrompt`. The current model has a very short context window, so the prompt can only influence generation to the extent its tokens fit and exist in the vocabulary.
- Always keep an untouched backup of the original brain before training.

## Files

- `trainer.html` — standalone trainer and test UI.
- `nons-mini.js` — separate greeting-response prototype; it is not the neural brain.
