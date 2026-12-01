"""BrainLabsAi-compatible MLP used by Non's Python trainer."""
from __future__ import annotations

import torch
from torch import nn


class BrainMLP(nn.Module):
    """Embedding -> flattened context -> tanh MLP -> next-token logits.

    Tensor layouts intentionally match BrainLabsAi's Brain v1 JSON:
      embeddings [vocab, embedding]
      W1         [hidden, context * embedding]
      b1         [hidden]
      W2         [vocab, hidden]
      b2         [vocab]
    """

    def __init__(
        self,
        vocab_size: int,
        context_size: int = 12,
        embedding_size: int = 48,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        if vocab_size < 5:
            raise ValueError("Vocabulary must contain the five reserved tokens.")
        if not 1 <= context_size <= 12:
            raise ValueError("BrainLabsAi supports context sizes from 1 to 12.")
        if not 1 <= embedding_size <= 48:
            raise ValueError("BrainLabsAi supports embedding sizes from 1 to 48.")
        if not 1 <= hidden_size <= 128:
            raise ValueError("BrainLabsAi supports hidden sizes from 1 to 128.")

        self.vocab_size = int(vocab_size)
        self.context_size = int(context_size)
        self.embedding_size = int(embedding_size)
        self.hidden_size = int(hidden_size)

        self.embedding = nn.Embedding(self.vocab_size, self.embedding_size)
        self.fc1 = nn.Linear(self.context_size * self.embedding_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] != self.context_size:
            raise ValueError(
                f"Expected token tensor [batch, {self.context_size}], "
                f"got {tuple(tokens.shape)}"
            )
        embedded = self.embedding(tokens)
        flattened = embedded.reshape(tokens.shape[0], -1)
        hidden = torch.tanh(self.fc1(flattened))
        return self.fc2(hidden)

    @property
    def brain_config(self) -> dict[str, int]:
        return {
            "vocabSize": self.vocab_size,
            "contextSize": self.context_size,
            "embeddingSize": self.embedding_size,
            "hiddenSize": self.hidden_size,
        }
