# AI Trainer — Brain Lab

A browser-only continuation trainer for brains exported by the TurboWarp extension in `extensions/ai-trainer.js`.

## Open

Open `BrainLabsAi.html` in a modern browser. It has no build step and no external dependencies. All selected files are processed locally in the browser.

## Workflow

1. You can import the CSV/TSV/JSON dialogue file **before or after** loading a brain. The file picker and JSON import are available immediately.
2. Either load a brain JSON exported by the AI Trainer extension (`ScratchAiLearnAddition.Brain`, version 1 or 2), or import dialogs and click **Создать новый мозг с нуля**. The fresh brain initializes a new vocabulary from the imported dialogue corpus and random model weights; it does not reuse NON’S v0.2 weights. New brains default to the faster legacy-compatible two-layer MLP v2 (hard cap 330,000 parameters). The creator also offers an experimental one-head causal Transformer v3. Existing Brain v1/v2 files remain supported.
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

## Large JSONL folder imports

The **Выбрать папку с датасетами** path is the large-corpus importer. It accepts JSONL/NDJSON, CSV/TSV, TXT and JSON files and scans them through the browser File.stream() / ReadableStream interface in chunks. UTF-8 decoding is incremental; the full source file is not copied into one JavaScript string or an in-memory array. The current folder-import limits are 2 GiB per file and 2 GiB total per scan. Training reopens the selected files and reads records sequentially on every epoch; only bounded token statistics, a small train/validation sample, and the current training batch are retained in memory.

For **Den4ikAI/russian_dialogues** ([Hugging Face dataset](https://huggingface.co/datasets/Den4ikAI/russian_dialogues)), the file is dataset.jsonl; each line is an independent JSON object with question, answer, and relevance fields. The importer maps question to the user side and answer to the assistant side. Explicit relevance: 0 (also string "0" or boolean false) is rejected because the dataset card describes these as generated negative / mismatched-answer examples. Positive values are retained. Malformed JSONL lines are skipped and counted in the import log; empty or structurally invalid rows are also counted.

Folder mode uses a deterministic content hash to reserve approximately 10% of accepted records for validation. The same records are excluded from every streamed training epoch, and the vocabulary frequency scan uses training records only. This avoids the previous leakage where sampled validation records could be read again by the training cursor. The import summary reports accepted records, train/validation counts, filtered relevance=0 rows and malformed JSONL lines.

The dataset card currently shows about 2.48 million rows with question, answer and relevance columns. The source includes Telegram-chat material and automatically generated negative pairs, so the relevance filter is essential; it does not independently guarantee that every positive response is safe, factual or high quality. Review samples before long training runs.

## Mixed dataset format

The importer normalizes records into three types:

- `text`: `{ "type": "text", "text": "...", "weight": 1 }` — standalone Russian sentences or short factual passages. They train next-token continuation under the assistant marker; they are not question-answer pairs.
- `qa`: `{ "type": "qa", "user": "...", "assistant": "...", "weight": 1 }` — ordinary conversations and factual Q&A.
- `edge`: `{ "type": "edge", "category": "insult|profanity|provocation|nonsense|...", "user": "...", "assistant": "...", "weight": 2 }` — rare or difficult user situations with an appropriate target response.

`weight` is clamped to 0.25–5. CSV accepts `type`, `text`, `q`, `a`, `category`, and `weight` columns; the existing Tiny-Russian-Dialogs `q,a` file is treated as Q&A. A small reviewed smoke-test corpus is available at `DataBase/Nons-Mixed-Starter.json` (40 records: 18 text, 18 Q&A, 4 edge cases). It is only a format/demo seed, not enough data for a useful model.

The model predicts the next token in a sequence. Newly created models default to MLP v2; the optional Brain v3 choice uses a compact causal self-attention block. Standalone `text` records teach continuation patterns, while Q&A and edge records teach assistant responses conditioned on a user message. The separate text analyzer is rule-based and is not a trained classification head.

## Experimental response modes

The Chat tab has two response modes. **Быстрый** uses one autoregressive generation pass. **Размышление** samples 2–5 short candidate continuations, chooses a concept to condition two final drafts, and ranks both stages using a combined score: model token likelihood, repetition/length penalties, topical keyword coverage, directness for questions, answer-length adequacy, and a simple detector for explicit opposite-polarity claims inside the same draft. The UI shows the component quality, topical relevance and contradiction count for inspection.

The extra evaluator is a transparent heuristic, not a trained semantic critic, proof of logical consistency, or fact-checker. Keyword overlap can miss paraphrases and can reward superficial word reuse; contradiction detection only covers a small set of explicit Russian/English copula-style patterns. A high combined score does not verify factual correctness. Brain v1/v2 MLP models have a maximum 12-token context and no attention. Brain v3 adds one causal attention head and supports up to 32 tokens, but remains a small experiment with limited capacity.

## User preference memory (Update 4)

The Chat tab keeps a small user-style profile separately from the neural brain. It currently supports repeated explicit preferences for shorter or more detailed answers and for avoiding or occasionally using emoji. A preference is activated after two matching explicit signals; a conflicting preference also needs two confirmations before replacing the active one.

Only the preference state and confirmation counters are stored in browser local storage under `brainlab.user-memory.v1`. Chat messages are not written to this profile. The profile is local to the current browser and does not travel with the exported brain JSON. It does not modify model weights, vocabulary, gradients or Adam state. It influences decoding instructions and response token limits; the no-emoji preference also removes emoji from the final generated text. Use **Сбросить память** in the Chat tab to clear it.

## Adaptive learning from explicit corrections

The Chat tab includes an opt-in **Адаптивное обучение на исправлениях** setting (off by default). When enabled, submitting a correction with **В датасет** does more than queue another training record: Brain Lab also performs a small online update using that exact user/assistant pair. It does not train on every ordinary message or infer a target answer from an unreviewed prompt. The feature is independent of the selected chat generation mode and uses the shared `trainStep` path for legacy MLP v1, MLP v2 and Transformer v3.

Each correction is limited to 4–32 optimizer updates at a reduced learning rate, with browser yields during the update. The brain vocabulary is extended when capacity allows. The trainer measures loss on the correction before and after the update; if model values become non-finite or the correction loss worsens by more than 15%, it restores the pre-update checkpoint. Successful updates invalidate the old best-validation checkpoint, mark the prepared corpus as stale, and write the new brain to the local IndexedDB autosave. If full training is already running, the correction is still added to the dataset but the immediate update is skipped.

This is small supervised fine-tuning on one reviewed example, not a general human-like understanding mechanism. It can overfit a correction; continue training and evaluate on a held-out test set. The separate style-preference profile does not change neural weights.

## Intelligence tests and version comparisons (Update 6)

The Eval tab's **Добавить тест-пак** button adds a built-in `core-v1` suite covering dialogue, questions, a false-premise trap, negation, multi-turn context, longer context retrieval, continuation and instruction following. Cases retain their category so the result view and history can break scores down by topic. The separate preference-memory self-test runs six checks against the actual preference-detection and confirmation helpers.

Each **Проверить** run stores a local snapshot with architecture, parameter count, vocabulary size, training steps, overall score/pass rate and per-category results. The history can compare consecutive runs when the suite identifier and test count match. Results are browser-local; they are not added to brain JSON or uploaded. The text-matching/keyword score is a lightweight regression signal, not a full semantic intelligence benchmark.

## Compatibility and limitations

- Continuing from a loaded brain keeps its architecture, vocabulary, embeddings, dense-layer weights, and Adam state. New-brain creation defaults to MLP v2 and offers Transformer v3 as a separate experimental choice. MLP creation is capped at 330,000 parameters; its supported dimensions remain within the TurboWarp extension's limits. Legacy Brain v1/v2 files remain loadable and trainable with their original MLP architectures.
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

- `BrainLabsAi.html` — standalone CPU trainer and test UI. Brain v1/v2 MLP models use the multi-worker kernel; newly created MLP v2 models use this faster path by default. Brain v3 uses the sequential Transformer trainer. Supports dialogue-balanced sampling, vocabulary expansion, validation checkpoints, top-K sampling and repetition penalty.
- `nons-mini.js` — separate greeting-response prototype; it is not the neural brain.


## Text-understanding prototype

The Chat tab includes a transparent, rule-based text analyzer for the current input (or the latest user message). It reports likely intent (greeting, request, question, joke, thanks, farewell, apology, desire/refusal), nearby negation cues, a small sentiment lexicon, possible sarcasm, colloquial/profane wording, direct-address insult cues, and salient words.

This is an inspectable first-stage heuristic layer, **not a trained neural classifier**. It does not update the brain's weights and does not yet alter generated replies. It can miss inflections, idioms, irony, and longer-range context; its confidence values are heuristic, not calibrated probabilities. Use the panel to find failure cases and build reviewed labelled examples before training a learned text-understanding component.


## Transformer Brain v3 (experimental)

**Transformer Brain v3** is an optional experimental architecture in the create-brain panel. It is a compact decoder-style network with one causal self-attention head, learned positional embeddings, residual connections, a tanh feed-forward block and a next-token output head. The default new-brain choice is the two-layer MLP v2. For each prediction the query at the final context position attends only to non-padding tokens in the preceding context. This is a deliberately small first Transformer step, not a modern multi-layer/multi-head LLM. The default context for newly initialized settings is 24 tokens (maximum 32); embedding and feed-forward sizes remain adjustable.

Brain v3 has its own JSON format version and Adam state. Existing Brain v1/v2 files remain loadable and keep their original MLP forward/training paths. Vocabulary expansion initializes new token embeddings and output-head weights for every architecture. Brain v3 currently uses the sequential CPU trainer with cooperative browser yields; the existing Web Worker kernel remains for v1/v2 only. The worker-count setting does not parallelize v3 yet.

Transformer v3 has not yet been ported to the TurboWarp/Scratch extension. It can be created, trained, evaluated, generated from and exported as Brain v3 JSON by the browser trainer. Runtime compatibility and the future Scratch 3.0 port are separate tasks; do not load Brain v3 into the extension until that work is completed.


The parameter estimate switches to the selected architecture. New MLP v2 creation has a hard cap of 330,000 parameters; with the current maximum supported MLP dimensions (vocabulary 1,200, embedding 48, hidden 128, context 12), the estimated maximum is 302,768. Transformer v3 retains its separate size limits. This cap is a resource guard, not a guarantee of training quality or speed.
