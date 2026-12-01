"""PyTorch implementation matching BrainLabsAi's Brain format v1."""
from __future__ import annotations

import torch
from torch import nn


class BrainMLP(nn.Module):
    """Token embedding + flattened context + tanh MLP + vocabulary logits.

    Parameter shapes mirror Models/BrainLabsAi.html:
      embeddings: [vocab, embedding]
      W1:         [hidden, context * embedding]
      b1:         [hidden]
      W2:         [vocab, hidden]
      b2:         [vocab]
    """

    def __init__(
        self,
        vocab_size: int,
        context_size: int = 12,
        embedding_size: int = 48,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_size = context_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.fc1 = nn.Linear(context_size * embedding_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] != self.context_size:
            raise ValueError(
                f"Expected [batch, {self.context_size}] token IDs; "
                f"received shape {tuple(tokens.shape)}"
            )
        embedded = self.embedding(tokens)
        hidden = torch.tanh(self.fc1(embedded.reshape(tokens.shape[0], -1)))
        return self.fc2(hidden)
