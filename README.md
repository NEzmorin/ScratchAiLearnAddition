# ScratchAiLearnAddition

Universal trainable language-model extension for TurboWarp.

## Current version
**AI Trainer v1.0.0** — first experimental version.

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
- One tanh hidden layer.
- Softmax next-token output.
- Backpropagation and Adam optimizer.
- Random one-example Adam updates.
- Conversational reply sampling masks padding/unknown/role tokens, samples from the top 20 candidates and applies a mild repeat penalty.

This is a small educational neural language model, not a modern large language model. A low training loss does not guarantee coherent answers or generalization. Generation quality depends heavily on corpus size, diversity, vocabulary and model capacity.

## Brain format
JSON format identifier: `ScratchAiLearnAddition.Brain`, version 1.
The brain includes vocabulary, model weights, optimizer state and basic training metrics.

## Important limits
- Text input: up to 20,000 characters per call.
- Total raw text: up to 500,000 characters.
- Vocabulary: up to 1,200 tokens.
- Prepared examples: up to 50,000.
- Train command: up to 2,000 optimizer steps per call.
- Model dimensions are capped to keep TurboWarp responsive.

## Compatibility
The extension is independent of any chat interface or specific AI brand. External model formats are not automatically compatible; adapters/importers will be added separately when their formats are defined.

## License
MIT
