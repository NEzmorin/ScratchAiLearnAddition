"""Small context-window MLP language model for the Non's trainer starter."""
from __future__ import annotations

import torch
from torch import nn


class ContextMLP(nn.Module):
    def __init__(self, vocab_size: int, context_size: int = 64,
                 embedding_size: int = 64, hidden_size: int = 256) -> None:
        super().__init__()
        self.context_size = context_size
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.network = nn.Sequential(
            nn.Linear(context_size * embedding_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, vocab_size),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [batch, context_size]
        embedded = self.embedding(tokens)
        return self.network(embedded.reshape(embedded.shape[0], -1))
