# AI Trainer — Brain Lab

A browser-only continuation trainer for brains exported by the TurboWarp extension in `extensions/ai-trainer.js`.

## Open

Open `BrainLabsAi.html` in a modern browser. It has no build step and no external dependencies. All selected files are processed locally in the browser.

## Workflow

1. You can import the CSV/TSV/JSON dialogue file **before or after** loading a brain. The file picker and JSON import are available immediately.
2. Either load a brain JSON exported by the AI Trainer extension (`ScratchAiLearnAddition.Brain`, version 1 or 2), or import dialogs and click **Создать новый мозг с нуля**. The fresh brain initializes a new vocabulary from the imported dialogue corpus and random model weights; it does not reuse NON’S v0.2 weights. New brains use the experimental one-head causal Transformer and export Brain v3. Existing Brain v1/v2 files remain supported.
3. Get dialogue pairs:
   - Recommended starter source: [Tiny-Russian-Dialogs on Hugging Face](https://huggingface.co/datasets/Fmluder/Tiny-Russian-Dialogs). Its card describes 125,000 Russian synthetic `q`/ `a` pairs and marks the dataset CC0-1.0.
   - Open the dataset page, choose **Files and versions**, and download the CSV file.
4. In Brain Lab, choose the CSV file. The default import limit is 10,000 records; the UI limit is 125,000. CSV headers `q,a` and `question,answer` are supported. Mixed JSON can contain all three record types. JSON is also supported:
   - `[{"type":"text","text":"Собака — домашнее животное."}]`
   - `[{"type":"qa","user":"Что такое собака?","assistant":"Собака — домашнее животное."}]`
   - `[{"type":"edge","category":"insult","user":"Ты тупой бот!","assistant":"Похоже, я не попал в точку. Что исправить?","weight":3}]`
   - `[{"user":"Привет","assistant":"Привет!"}]`
   - `[{"prompt":"Hi","response":"Hello!"}]`
   - `{"dialogs":[{"input":"Hi","output":"Hello!"}]}`
5. Click **Prepare examples**. The trainer reports the text/Q&A/edge mix and makes a separate 10% validation split within each category (when that category has at least five records). The suggested corpus target is 45% standalone text, 45% Q&A, and 10% edge cases; the trainer reports the actual mix but does not silently rebalance a badly composed dataset.
6. Choose the learning rate, time budget (default 20 minutes), and maximum number of training examples (not Adam updates). Training now walks through dialogue groups in shuffled epochs instead of selecting random examples with replacement. A record weight from 0.25 to 5 changes how often that record's group appears in an epoch. This can change the effective mix, so keep edge-case weights moderate and inspect the category proportions. The time budget is an upper bound, not a forced delay; actual epochs completed depend on browser speed and model size. Use **Ручной запуск** for timed training, or **Начать автообучение** to also evaluate the held-out validation set and stop early when it stops improving. Auto mode restores the best validation checkpoint.
7. Auto mode periodically stores the complete brain JSON in browser IndexedDB. If the tab is closed or the browser is restarted, use **Восстановить автосохранение**, then re-import the dialogue file and prepare the dataset again to continue. Autosaves are local to that browser/profile and are not uploaded to GitHub or the cloud.
8. The trainer samples training examples by dialogue first, then by token within that dialogue, so long answers do not dominate solely because they contain more tokens.
9. After training, use **Download best checkpoint** to export `nons-best-checkpoint.json`, or **Restore best weights** to return to those weights. The ordinary **Download brain JSON** exports the current weights.
9. Load the selected JSON file using the extension's **load brain JSON** block.

## Mixed dataset format

The importer normalizes records into three types:

- `text`: `{ "type": "text", "text": "...", "weight": 1 }` — standalone Russian sentences or short factual passages. They train next-token continuation under the assistant marker; they are not question-answer pairs.
- `qa`: `{ "type": "qa", "user": "...", "assistant": "...", "weight": 1 }` — ordinary conversations and factual Q&A.
- `edge`: `{ "type": "edge", "category": "insult|profanity|provocation|nonsense|...", "user": "...", "assistant": "...", "weight": 2 }` — rare or difficult user situations with an appropriate target response.

`weight` is clamped to 0.25–5. CSV accepts `type`, `text`, `q`, `a`, `category`, and `weight` columns; the existing Tiny-Russian-Dialogs `q,a` file is treated as Q&A. A small reviewed smoke-test corpus is available at `DataBase/Nons-Mixed-Starter.json` (40 records: 18 text, 18 Q&A, 4 edge cases). It is only a format/demo seed, not enough data for a useful model.

The model predicts the next token in a sequence. New Brain v3 models use a compact causal self-attention block; older Brain v1/v2 models retain their original MLP architecture. Standalone `text` records teach continuation patterns, while Q&A and edge records teach assistant responses conditioned on a user message. The separate text analyzer is rule-based and is not a trained classification head.

## Experimental response modes

The Chat tab has two response modes. **Быстрый** uses the original single autoregressive generation pass. **Размышление** is an experimental multi-pass pipeline: it samples 2–5 short candidate continuations, ranks them by the model's average token log-probability plus simple repetition/length heuristics, then generates two final drafts conditioned on the selected candidate and ranks those drafts the same way. The selected candidate is injected into the prompt context (up to three tokens, depending on the model's context size). The UI exposes candidate texts and scores for inspection.

This is candidate generation and reranking, not a trained semantic critic or a guarantee of factual checking. The current network has a maximum 12-token context and no attention mechanism; it may ignore much of a long prompt, and a high score means the model considers a sequence locally probable—not that it is correct. The new mode does not change model weights or the Brain JSON format. More reliable planning will require a larger-context architecture and training examples specifically teaching plan generation and evaluation.

## Compatibility and limitations

- Continuing from a loaded brain keeps its architecture, vocabulary, embeddings, dense-layer weights, and Adam state. The new-brain option initializes a fresh Brain v2 model with two hidden layers. Legacy Brain v1 models remain loadable and trainable with their original one-hidden-layer architecture.
- CPU training uses synchronous mini-batches across Web Workers. The default worker count uses all but one logical processor reported by the browser; set `CPU-потоки` manually to use every reported logical processor. Each worker receives a slice of the batch, calculates gradients, and returns them for averaging before one Adam update. The default mini-batch is 32 examples per worker, with a 2 ms pause between batches. Worker count, batch size and pause are adjustable in the Training tab. The pause and reserved processors reduce sustained load, but no browser setting can guarantee a fixed temperature or prevent Windows from scheduling other work.
- The Tiny-Russian-Dialogs source is synthetic, has many templated/reused answers, and is not multi-turn conversation data. Treat it as a starter experiment, not as a high-quality general conversational corpus.
- The vocabulary is capped at 1,200 tokens. For a loaded brain, new embedding and output rows are initialized while old weights and optimizer state are preserved; a fresh brain builds its vocabulary before random initialization.
- Dialogue training uses the `<assistant>` marker and predicts assistant-side tokens, matching `prepareDialogs`. The current browser trainer still accepts dialogue pairs, not a separate raw-sentence corpus; a 45% standalone-sentence / 45% Q&A / 10% edge-case mixture needs a prepared, labelled dataset before it can be trained as requested.
- Validation is split by whole dialogue pairs, not by token examples. Small datasets (<10 pairs) have no held-out validation split.
- Brain v3 is a small experimental Transformer, not a modern large language model. It currently has one attention head and one attention/FFN block, with a context window capped at 32 tokens. It is still limited by the small vocabulary, model capacity and training corpus, so it cannot guarantee coherent conversation.
- The browser trainer is CPU-only and multi-worker. The TurboWarp extension's own `train model` block remains a separate sequential training path.
- The system prompt is stored in `settings.systemPrompt`. The current model has a very short context window, so the prompt can only influence generation to the extent its tokens fit and exist in the vocabulary.
- Always keep an untouched backup of the original brain before training.

## Files

- `BrainLabsAi.html` — standalone CPU-only multi-worker trainer and test UI with Brain v1/v2 support, gradient-averaged mini-batches, adjustable CPU worker count, load pacing, dialogue-balanced sampling, vocabulary expansion, best-validation checkpoint restore/export, top-K sampling and repetition penalty.
- `nons-mini.js` — separate greeting-response prototype; it is not the neural brain.


## Text-understanding prototype

The Chat tab includes a transparent, rule-based text analyzer for the current input (or the latest user message). It reports likely intent (greeting, request, question, joke, thanks, farewell, apology, desire/refusal), nearby negation cues, a small sentiment lexicon, possible sarcasm, colloquial/profane wording, direct-address insult cues, and salient words.

This is an inspectable first-stage heuristic layer, **not a trained neural classifier**. It does not update the brain's weights and does not yet alter generated replies. It can miss inflections, idioms, irony, and longer-range context; its confidence values are heuristic, not calibrated probabilities. Use the panel to find failure cases and build reviewed labelled examples before training a learned text-understanding component.


## Transformer Brain v3 (experimental)

New brains are created as **Brain v3**, a compact decoder-style network with one causal self-attention head, learned positional embeddings, residual connections, a tanh feed-forward block and a next-token output head. For each prediction the query at the final context position attends only to non-padding tokens in the preceding context. This is a deliberately small first Transformer step, not a modern multi-layer/multi-head LLM. The default context for newly initialized settings is 24 tokens (maximum 32); embedding and feed-forward sizes remain adjustable.

Brain v3 has its own JSON format version and Adam state. Existing Brain v1/v2 files remain loadable and keep their original MLP forward/training paths. Vocabulary expansion initializes new token embeddings and output-head weights for every architecture. Brain v3 currently uses the sequential CPU trainer with cooperative browser yields; the existing Web Worker kernel remains for v1/v2 only. The worker-count setting does not parallelize v3 yet.

Transformer v3 has not yet been ported to the TurboWarp/Scratch extension. It can be created, trained, evaluated, generated from and exported as Brain v3 JSON by the browser trainer. Runtime compatibility and the future Scratch 3.0 port are separate tasks; do not load Brain v3 into the extension until that work is completed.


The parameter-count estimate in the Brain tab counts the Transformer matrices and vectors when a new Brain v3 is selected. Legacy MLP counts remain supported for loaded Brain v1/v2 models.
