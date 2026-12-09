"""A small pre-LayerNorm causal decoder and explicit observation points."""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 128
    hidden_size: int = 64
    num_layers: int = 4
    num_heads: int = 4
    intermediate_size: int = 128
    max_sequence_length: int = 32


class CausalAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, x):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(x).reshape(
            batch, tokens, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4).unbind()
        scores = q @ k.transpose(-2, -1) / self.head_width**0.5
        mask = torch.ones(tokens, tokens, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
        combined = (weights @ v).transpose(1, 2).reshape(batch, tokens, width)
        return self.output(combined)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        width = cfg.hidden_size
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = CausalAttention(width, cfg.num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(width, cfg.intermediate_size), nn.GELU(),
            nn.Linear(cfg.intermediate_size, width),
        )
        self.resid_pre = nn.Identity()
        self.resid_mid = nn.Identity()
        self.resid_post = nn.Identity()

    def forward(self, x):
        residual = self.resid_pre(x)
        middle = self.resid_mid(residual + self.attention(self.norm1(residual)))
        return self.resid_post(middle + self.mlp(self.norm2(middle)))


class TinyTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.position_embedding = nn.Embedding(cfg.max_sequence_length, cfg.hidden_size)
        self.embedding = nn.Identity()
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.num_layers))
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, tokens):
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= self.cfg.max_sequence_length:
            raise ValueError("Expected token ids [B,T] with 0 < T <= max_sequence_length")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embedding(self.token_embedding(tokens) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def observation_points(self):
        points = {"token_embedding": self.token_embedding, "embedding": self.embedding}
        for i, block in enumerate(self.blocks):
            for name in ("resid_pre", "attention", "resid_mid", "mlp", "resid_post"):
                points[f"blocks.{i}.{name}"] = getattr(block, name)
        points.update(norm=self.norm, logits=self.head)
        return points


class ActivationCapture:
    def __init__(self, points, token=None):
        self.points = points
        self.token = token
        self.records = {}
        self.handles = []

    def _capture(self, name):
        def hook(_module, _inputs, output):
            if self.token is not None and not -output.shape[1] <= self.token < output.shape[1]:
                raise IndexError(f"Invalid token position {self.token} for {name}")
            selection = output if self.token is None else output[:, self.token, :]
            self.records[name] = {
                "value": selection.detach().to(device="cpu", copy=True),
                "shape": list(output.shape),
                "stride": list(output.stride()),
                "contiguous": output.is_contiguous(),
                "source_bytes": output.numel() * output.element_size(),
            }
        return hook

    def __enter__(self):
        if self.handles:
            raise RuntimeError("Capture is already active")
        try:
            for name, module in self.points.items():
                self.handles.append(module.register_forward_hook(self._capture(name)))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
