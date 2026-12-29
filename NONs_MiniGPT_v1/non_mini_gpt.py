"""NON'S MiniGPT v1.0: compact causal GPT-style decoder."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MiniGPTConfig:
    vocab_size: int = 12_000
    context_size: int = 128
    embedding_size: int = 32
    heads: int = 4
    layers: int = 2
    ff_size: int = 64
    dropout: float = 0.0
    pad_id: int = 0

    def validate(self) -> None:
        if self.vocab_size < 5:
            raise ValueError("vocab_size must be at least 5")
        if not (1 <= self.context_size <= 1024):
            raise ValueError("context_size must be in [1, 1024]")
        if self.heads < 1 or self.heads > 8 or self.embedding_size < 8 or self.embedding_size % self.heads:
            raise ValueError("embedding_size must be >= 8 and divisible by heads")
        if not (1 <= self.layers <= 8) or self.ff_size < self.embedding_size:
            raise ValueError("invalid layers or ff_size")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        dim = config.embedding_size
        self.heads = config.heads
        self.head_dim = dim // config.heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, length, self.heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        # Exclude left-padding positions as keys. Pad queries that have no
        # earlier real token may attend to themselves, preventing all-masked NaNs.
        causal = torch.ones((length, length), dtype=torch.bool, device=x.device).tril()
        valid_keys = token_ids.ne(0)
        allowed = causal[None, None, :, :] & valid_keys[:, None, None, :]
        diagonal = torch.eye(length, dtype=torch.bool, device=x.device)[None, None, :, :]
        allowed = allowed | (diagonal & (~valid_keys)[:, None, :, None])
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, is_causal=False,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.proj(y)


class DecoderBlock(nn.Module):
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        dim = config.embedding_size
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, config.ff_size), nn.GELU(),
                                nn.Linear(config.ff_size, dim))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x), token_ids))
        return x + self.dropout(self.ff(self.ln2(x)))


class NonMiniGPT(nn.Module):
    """Small GPT decoder; input embedding and output projection share one weight."""

    def __init__(self, config: MiniGPTConfig | None = None):
        super().__init__()
        self.config = config or MiniGPTConfig()
        self.config.validate()
        cfg = self.config
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_size, padding_idx=cfg.pad_id)
        self.position_embedding = nn.Embedding(cfg.context_size, cfg.embedding_size)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.layers)])
        self.final_norm = nn.LayerNorm(cfg.embedding_size)
        self.output_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.apply(self._init_weights)
        with torch.no_grad():
            self.token_embedding.weight[self.config.pad_id].zero_()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        batch, length = token_ids.shape
        if length < 1 or length > self.config.context_size:
            raise ValueError(f"sequence length must be in [1, {self.config.context_size}]")
        positions = torch.arange(length, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x, token_ids)
        return self.final_norm(x)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return vocabulary logits for every position (useful for diagnostics)."""
        hidden = self._encode(token_ids)
        return F.linear(hidden, self.token_embedding.weight, self.output_bias)

    def forward_last(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return logits only for the final position to reduce training VRAM."""
        hidden = self._encode(token_ids)
        logits = F.linear(hidden[:, -1, :], self.token_embedding.weight, self.output_bias)
        pad_mask = torch.arange(self.config.vocab_size, device=logits.device).eq(self.config.pad_id)
        return logits.masked_fill(pad_mask.unsqueeze(0), torch.finfo(logits.dtype).min)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 0.8, top_k: int = 40, eos_id: int = 2,
                 repetition_penalty: float = 1.12, repetition_window: int = 32,
                 no_repeat_ngram_size: int = 3, top_p: float = 0.92,
                 return_confidence: bool = False) -> torch.Tensor | tuple[torch.Tensor, float]:
        """Sample tokens with gentle anti-loop controls.

        Penalties are applied only to generated tokens, never to the user's prompt.
        Repeated trigrams and a third identical token in a row are blocked, while
        EOS remains available so the model can finish naturally.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("generate expects one non-empty sequence with shape [1, length]")
        was_training = self.training
        self.eval()
        generated = input_ids
        confidence_values: list[float] = []
        temperature = max(0.05, float(temperature))
        repetition_penalty = max(1.0, float(repetition_penalty))
        repetition_window = max(1, int(repetition_window))
        no_repeat_ngram_size = max(0, int(no_repeat_ngram_size))
        top_p = min(1.0, max(0.05, float(top_p)))
        try:
            for _ in range(max(0, int(max_new_tokens))):
                context = generated[:, -self.config.context_size:]
                base_logits = self(context)[:, -1, :] / temperature
                for blocked_id in (self.config.pad_id, 1, 3, 4):
                    if 0 <= blocked_id < base_logits.shape[-1] and blocked_id != eos_id:
                        base_logits[:, blocked_id] = -torch.inf
                if return_confidence:
                    confidence_values.append(float(torch.softmax(base_logits, dim=-1).max().item()))
                logits = base_logits.clone()

                # Frequency-aware repetition penalty over a short recent window.
                # Apply it to generated output only; prompt words remain unrestricted.
                generated_only = generated[0, input_ids.shape[1]:]
                if repetition_penalty > 1.0 and generated_only.numel():
                    recent = generated_only[-repetition_window:]
                    token_ids, counts = torch.unique(recent, return_counts=True)
                    for token_id, count in zip(token_ids.tolist(), counts.tolist()):
                        if token_id == eos_id:
                            continue
                        factor = repetition_penalty ** min(int(count), 3)
                        score = logits[0, token_id]
                        logits[0, token_id] = score * factor if score < 0 else score / factor

                history = generated[0].tolist()
                # Stop an immediate one-token loop before it produces a third copy.
                if len(generated_only) >= 2:
                    if int(generated_only[-1]) == int(generated_only[-2]):
                        repeated_id = int(generated_only[-1])
                        if repeated_id != eos_id:
                            logits[0, repeated_id] = -torch.inf

                # Block a token only when it would repeat an n-gram already seen.
                n = no_repeat_ngram_size
                if n >= 2 and len(history) >= n:
                    suffix = history[-(n - 1):]
                    banned = set()
                    for index in range(len(history) - n + 1):
                        if history[index:index + n - 1] == suffix:
                            candidate = history[index + n - 1]
                            if candidate != eos_id:
                                banned.add(candidate)
                    for token_id in banned:
                        if 0 <= token_id < logits.shape[-1]:
                            logits[0, token_id] = -torch.inf

                # If constraints accidentally remove every option, fall back to
                # ordinary sampling scores rather than crashing or emitting NaNs.
                if not torch.isfinite(logits).any():
                    logits = base_logits

                k = max(1, min(int(top_k), logits.shape[-1]))
                values, indices = torch.topk(logits, k=k, dim=-1)
                if top_p < 1.0:
                    sorted_values, order = torch.sort(values, descending=True, dim=-1)
                    sorted_probs = torch.softmax(sorted_values, dim=-1)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_values = sorted_values.masked_fill(remove, -torch.inf)
                    values = torch.empty_like(values).scatter(-1, order, sorted_values)
                probabilities = torch.softmax(values, dim=-1)
                next_id = indices.gather(-1, torch.multinomial(probabilities, 1))
                generated = torch.cat((generated, next_id), dim=1)
                if int(next_id.item()) == eos_id:
                    break
        finally:
            self.train(was_training)
        if return_confidence:
            confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
            return generated, confidence
        return generated

    @property
    def output_weight(self) -> nn.Parameter:
        return self.token_embedding.weight

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.config)


def expand_context(model: NonMiniGPT, new_context_size: int) -> NonMiniGPT:
    """Resize a model context while preserving learned weights.

    Learned positional embeddings are linearly interpolated along the sequence
    axis. All other parameters are copied exactly.
    """
    old_context_size = model.config.context_size
    if new_context_size < 1:
        raise ValueError("new_context_size must be positive.")
    if new_context_size == old_context_size:
        return model
    config_values = asdict(model.config)
    config_values["context_size"] = int(new_context_size)
    expanded = NonMiniGPT(MiniGPTConfig(**config_values)).to(
        next(model.parameters()).device
    )
    old_state = model.state_dict()
    new_state = expanded.state_dict()
    for name, value in old_state.items():
        if name == "position_embedding.weight":
            positions = value.transpose(0, 1).unsqueeze(0)
            resized = F.interpolate(
                positions, size=new_context_size, mode="linear", align_corners=True
            ).squeeze(0).transpose(0, 1)
            new_state[name] = resized
        else:
            new_state[name] = value
    expanded.load_state_dict(new_state, strict=True)
    return expanded


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor,
                    weights: torch.Tensor | None = None, ignore_index: int = -100) -> torch.Tensor:
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError("logits must be [B,T,V] and targets must be [B,T]")
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                             reduction="none", ignore_index=ignore_index).view_as(targets)
    valid = targets.ne(ignore_index)
    effective = valid.to(losses.dtype) if weights is None else weights.to(losses.dtype) * valid
    if weights is not None and weights.shape != targets.shape:
        raise ValueError("weights must have the same [B,T] shape as targets")
    return (losses * effective).sum() / effective.sum().clamp_min(1e-8)


def pack_token_sequences(sequences: list[list[int]], context_size: int,
                         eos_id: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Create independent next-token rows; no target crosses a record boundary."""
    if context_size < 2:
        raise ValueError("context_size must be at least 2")
    rows: list[list[int]] = []
    targets: list[list[int]] = []
    for sequence in sequences:
        clean = [int(token) for token in sequence]
        if not clean:
            continue
        if clean[-1] != eos_id:
            clean.append(eos_id)
        for offset in range(0, len(clean) - 1, context_size):
            chunk = clean[offset:offset + context_size + 1]
            if len(chunk) < 2:
                continue
            x, y = chunk[:-1], chunk[1:]
            rows.append(x + [0] * (context_size - len(x)))
            targets.append(y + [-100] * (context_size - len(y)))
    if not rows:
        return torch.empty((0, context_size), dtype=torch.long), torch.empty((0, context_size), dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
