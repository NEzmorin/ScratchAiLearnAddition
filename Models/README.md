# AI Trainer — Brain Lab

A browser-only continuation trainer for brains exported by the TurboWarp extension in `extensions/ai-trainer.js`.

## Open

Open `trainer.html` in a modern browser. It has no build step and no external dependencies. All selected files are processed locally in the browser.

## Workflow

1. You can import the CSV/TSV/JSON dialogue file **before or after** loading a brain. The file picker and JSON import are available immediately.
2. Load a brain JSON exported by the AI Trainer extension (`ScratchAiLearnAddition.Brain`, version 1).
3. Get dialogue pairs:
   - Recommended starter source: [Tiny-Russian-Dialogs on Hugging Face](https://huggingface.co/datasets/Fmluder/Tiny-Russian-Dialogs). Its card describes 125,000 Russian synthetic `q`/ `a` pairs and marks the dataset CC0-1.0.
   - Open the dataset page, choose **Files and versions**, and download the CSV file.
4. In Brain Lab, choose the CSV file. The default import limit is 5,000 pairs; change it before import to use more or fewer. CSV headers `q,a` and `question,answer` are supported. JSON is also supported:
   - `[{"user":"Привет","assistant":"Привет!"}]`
   - `[{"prompt":"Hi","response":"Hello!"}]`
   - `{"dialogs":[{"input":"Hi","output":"Hello!"}]}`
5. Click **Prepare examples**. The trainer reserves complete dialogue pairs for validation (10% when there are at least 10 dialogues).
6. Choose the number of optimizer steps, learning rate, and UI chunk size. Use **Ручной запуск** for one fixed run, or **Начать автообучение** to train in UI chunks and evaluate the held-out validation set at the configured interval. Auto mode stops after the configured number of checks without a meaningful validation-loss improvement, or when it reaches the step limit. It restores the best validation checkpoint at the end.
7. Auto mode periodically stores the complete brain JSON in browser IndexedDB. If the tab is closed or the browser is restarted, use **Восстановить автосохранение**, then re-import the dialogue file and prepare the dataset again to continue. Autosaves are local to that browser/profile and are not uploaded to GitHub or the cloud.
8. The trainer samples training examples by dialogue first, then by token within that dialogue, so long answers do not dominate solely because they contain more tokens.
9. After training, use **Download best checkpoint** to export `nons-best-checkpoint.json`, or **Restore best weights** to return to those weights. The ordinary **Download brain JSON** exports the current weights.
9. Load the selected JSON file using the extension's **load brain JSON** block.

## Compatibility and limitations

- Keeps the loaded model architecture, vocabulary, embeddings, dense-layer weights, and Adam state. No model is recreated.
- Training uses the same one-example Adam update and the same fixed beta/epsilon values as the extension. Work is divided into small asynchronous chunks to keep the page responsive.
- The Tiny-Russian-Dialogs source is synthetic, has many templated/reused answers, and is not multi-turn conversation data. Treat it as a starter experiment, not as a high-quality general conversational corpus.
- The vocabulary can be expanded from imported dialogues up to 1,200 tokens. New embedding rows and output-layer rows are initialized while existing weights and optimizer state are preserved; the UI reports the remaining unknown-token rate.
- Dialogue training requires the existing vocabulary to contain the `<assistant>` marker. It reconstructs the same assistant-target examples as `prepareDialogs`.
- Validation is split by whole dialogue pairs, not by token examples. Small datasets (<10 pairs) have no held-out validation split.
- This is still the original tiny next-token MLP, not a Transformer. These changes improve data balance, checkpoint selection and sampling, but they do not add attention or long-range memory and cannot guarantee coherent conversation.
- The system prompt is stored in `settings.systemPrompt`. The current model has a very short context window, so the prompt can only influence generation to the extent its tokens fit and exist in the vocabulary.
- Always keep an untouched backup of the original brain before training.

## Files

- `trainer.html` — standalone trainer and test UI with dialogue-balanced sampling, vocabulary expansion, best-validation checkpoint restore/export, top-K sampling and repetition penalty.
- `nons-mini.js` — separate greeting-response prototype; it is not the neural brain.
