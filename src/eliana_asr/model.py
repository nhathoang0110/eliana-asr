"""Eliana-ASR network: Google audio encoder, a transformer reader and a CTC head.

    16 kHz waveform -> log-mel -> encoder (12 layers, 25 frames/s) -> weighted mix of 13 outputs
    -> reader (projection, left-only conv, N transformer layers with a chunk mask) -> CTC head

Models from version 2.0 on also have a left-only Conformer conv block inside every reader layer
(`layer_conv_kernel` in the config).

One set of weights serves both modes: `chunk_frames=None` lets the reader see the whole
utterance (offline), `chunk_frames=12` lets it see only up to the end of the current
0.48-second chunk (streaming).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from .features import LogMel

ENCODER_ID = "google/embeddinggemma-2"
ENCODER_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
FRAMES_PER_SECOND = 25           # one encoder frame is 40 ms


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int                      # number of output units, blank at index 0 included
    reader_dim: int = 768
    reader_layers: int = 6
    reader_heads: int = 12
    reader_ffn_dim: int = 3072
    conv_kernel: int = 15
    left_chunks: int | None = None       # limit on how many chunks to the left the reader may see
    layer_conv_kernel: int = 0           # > 0: each reader layer has a left-only conv block with this kernel

    @classmethod
    def from_dict(cls, values: dict) -> "ModelConfig":
        names = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in names})


def chunk_frames_for(chunk_seconds: float) -> int:
    """Encoder frames in a chunk; the chunk size must be a multiple of 40 ms."""
    frames = round(chunk_seconds * FRAMES_PER_SECOND)
    if frames < 1 or abs(frames / FRAMES_PER_SECOND - chunk_seconds) > 1e-6:
        raise ValueError(f"chunk size must be a positive multiple of {1 / FRAMES_PER_SECOND} s, got {chunk_seconds}")
    return frames


def chunk_attention_mask(num_frames: int, chunk_frames: int | None, left_chunks: int | None = None,
                         device: torch.device | None = None) -> torch.Tensor:
    """(frames, frames) mask, True where attention is allowed.

    Frame i belongs to chunk i // chunk_frames and sees its own chunk and earlier chunks only, so
    the logits of a chunk depend only on audio up to the end of that chunk. `chunk_frames=None`
    sees the whole utterance (offline mode).
    """
    if chunk_frames is None:
        return torch.ones(num_frames, num_frames, dtype=torch.bool, device=device)
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    chunk_of = torch.arange(num_frames, device=device) // chunk_frames
    query, key = chunk_of[:, None], chunk_of[None, :]
    mask = key <= query
    if left_chunks is not None:
        mask &= key >= query - left_chunks
    return mask


# Fields of a transformers config object that say nothing about the network itself.
_GENERIC_CONFIG_KEYS = {
    "transformers_version", "architectures", "output_hidden_states", "return_dict", "dtype", "torch_dtype",
    "chunk_size_feed_forward", "is_encoder_decoder", "id2label", "label2id", "problem_type", "_name_or_path",
    "output_attentions", "model_type",
}


def audio_config_dict(config) -> dict:
    """The architecture fields of a `Gemma4AudioConfig`, as stored in config.json."""
    return {key: value for key, value in config.to_dict().items() if key not in _GENERIC_CONFIG_KEYS}


def build_audio_tower(audio_config: dict) -> nn.Module:
    """Randomly initialised audio tower of google/embeddinggemma-2 from its architecture fields."""
    from transformers.models.gemma4 import modeling_gemma4

    config = modeling_gemma4.Gemma4AudioConfig(**audio_config)
    return modeling_gemma4.Gemma4AudioModel(config)


class AudioEncoder(nn.Module):
    """Audio tower of google/embeddinggemma-2; returns the subsampling output and the output of each layer."""

    def __init__(self, tower: nn.Module):
        super().__init__()
        # The projection into the multimodal embedding space is not used.
        tower.output_proj = nn.Identity()
        self.tower = tower
        self.hidden_size = tower.config.hidden_size
        self.num_states = len(tower.layers) + 1
        self._states: list[torch.Tensor] = []
        capture = lambda _module, _inputs, output: self._states.append(  # noqa: E731
            output[0] if isinstance(output, tuple) else output)
        tower.subsample_conv_projection.register_forward_hook(capture)
        for layer in tower.layers:
            layer.register_forward_hook(capture)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        self._states = []
        out = self.tower(input_features=features, attention_mask=mask)
        states, self._states = self._states, []
        if len(states) != self.num_states:
            raise RuntimeError(f"expected {self.num_states} hidden states, captured {len(states)}")
        return states, out.attention_mask


class KVCache:
    """Keys (rotated at their absolute positions) and values of past frames, for one attention layer."""

    def __init__(self) -> None:
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        # Last frames seen by the layer's conv block (if it has one), so a chunked run equals a whole pass.
        self.conv_tail: torch.Tensor | None = None

    def extend(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new keys and values (batch, heads, frames, head size) and return the whole cache."""
        if self.keys is not None:
            keys, values = torch.cat([self.keys, keys], dim=-2), torch.cat([self.values, values], dim=-2)
        self.keys, self.values = keys, values
        return keys, values

    def drop_oldest(self, frames: int) -> None:
        """Forget the `frames` oldest frames; used when the reader only sees a few chunks to the left."""
        if frames > 0 and self.keys is not None:
            self.keys, self.values = self.keys[..., frames:, :], self.values[..., frames:, :]


class RotaryAttention(nn.Module):
    """Multi-head self-attention with rotary positions: depends only on the distance between frames."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError("attention head size must be even")
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        head_dim = dim // heads
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, head_dim, 2) / head_dim)), persistent=False)

    def _rotate(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Rotate frames placed at absolute positions start, start + 1, ..."""
        positions = torch.arange(start, start + x.shape[-2], device=x.device, dtype=torch.float32)
        angles = positions[:, None] * self.inv_freq[None, :]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor, start: int = 0,
                cache: KVCache | None = None) -> torch.Tensor:
        """`x` holds frames from absolute position `start`. With a `cache`, queries also see the cached
        past frames and the new keys and values are appended to it; `attention_mask` then has shape
        (new frames, cached frames + new frames)."""
        batch, frames, dim = x.shape
        q, k, v = self.qkv(x).view(batch, frames, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        k = self._rotate(k, start)
        if cache is not None:
            k, v = cache.extend(k, v)
        y = F.scaled_dot_product_attention(self._rotate(q, start), k, v, attn_mask=attention_mask)
        return self.out(y.transpose(1, 2).reshape(batch, frames, dim))


class CausalConvModule(nn.Module):
    """Left-only Conformer conv block: pointwise, GLU, causal depthwise conv, LayerNorm, SiLU, pointwise.

    LayerNorm replaces the BatchNorm of the original so chunked and batched runs give the same result.
    """

    def __init__(self, dim: int, kernel: int):
        super().__init__()
        if kernel < 2:
            raise ValueError("the conv kernel of a reader layer must span at least 2 frames")
        self.kernel = kernel
        self.norm = nn.LayerNorm(dim)
        self.pointwise_in = nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.depth_norm = nn.LayerNorm(dim)
        self.pointwise_out = nn.Linear(dim, dim)

    def _depthwise(self, padded: torch.Tensor) -> torch.Tensor:
        """The depthwise conv as a sum of shifted, per-channel scaled copies, in (batch, time, channel) layout.

        Same weights and result as `self.depthwise`, without the transposes; PyTorch's grouped Conv1d is several times
        slower than this on CPUs without oneDNN (Apple silicon), where it dominated the streaming step.
        """
        steps = padded.shape[1] - self.kernel + 1
        weight = self.depthwise.weight[:, 0, :]
        out = padded[:, :steps] * weight[:, 0]
        for k in range(1, self.kernel):
            out = out + padded[:, k:k + steps] * weight[:, k]
        return out + self.depthwise.bias if self.depthwise.bias is not None else out

    def forward(self, x: torch.Tensor, tail: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the output and the last `kernel - 1` frames (after GLU) to prepend next time; no `tail` pads zeros."""
        y = F.glu(self.pointwise_in(self.norm(x)), dim=-1)
        if tail is None:
            tail = y.new_zeros(y.shape[0], self.kernel - 1, y.shape[2])
        padded = torch.cat([tail, y], dim=1)
        y = self._depthwise(padded)
        return self.pointwise_out(F.silu(self.depth_norm(y))), padded[:, padded.shape[1] - (self.kernel - 1):]


class ReaderLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.reader_dim)
        self.attention = RotaryAttention(config.reader_dim, config.reader_heads)
        self.conv_module = (CausalConvModule(config.reader_dim, config.layer_conv_kernel)
                            if config.layer_conv_kernel else None)
        self.ffn_norm = nn.LayerNorm(config.reader_dim)
        # The Identity keeps the slot of the training-time dropout so parameter names stay ffn.0 and ffn.3.
        self.ffn = nn.Sequential(nn.Linear(config.reader_dim, config.reader_ffn_dim), nn.GELU(),
                                 nn.Identity(), nn.Linear(config.reader_ffn_dim, config.reader_dim))

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor, start: int = 0,
                cache: KVCache | None = None) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), attention_mask, start, cache)
        if self.conv_module is not None:
            y, tail = self.conv_module(x, cache.conv_tail if cache is not None else None)
            if cache is not None:
                cache.conv_tail = tail
            x = x + y
        return x + self.ffn(self.ffn_norm(x))


class Reader(nn.Module):
    """Norm, projection, left-only temporal conv, then pre-norm transformer layers."""

    def __init__(self, input_dim: int, config: ModelConfig):
        super().__init__()
        self.config = config
        self.input_norm = nn.LayerNorm(input_dim)
        self.project = nn.Linear(input_dim, config.reader_dim)
        self.conv = nn.Conv1d(config.reader_dim, config.reader_dim, config.conv_kernel, groups=config.reader_dim)
        self.layers = nn.ModuleList(ReaderLayer(config) for _ in range(config.reader_layers))
        self.output_norm = nn.LayerNorm(config.reader_dim)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor, chunk_frames: int | None) -> torch.Tensor:
        x = self.project(self.input_norm(x)) * frame_mask[..., None]
        # All padding goes on the left: frame t sees frames t - kernel + 1 to t.
        padded = F.pad(x.transpose(1, 2), (self.config.conv_kernel - 1, 0))
        x = x + F.gelu(self.conv(padded)).transpose(1, 2)

        frames = x.shape[1]
        allowed = chunk_attention_mask(frames, chunk_frames, self.config.left_chunks, x.device)
        allowed = allowed[None, None] & frame_mask[:, None, None, :]
        # Padding frames must still see themselves, otherwise their attention row is empty.
        allowed = allowed | torch.eye(frames, dtype=torch.bool, device=x.device)[None, None]
        for layer in self.layers:
            x = layer(x, allowed)
        return self.output_norm(x)


class ElianaCTC(nn.Module):
    def __init__(self, config: ModelConfig, tower: nn.Module):
        super().__init__()
        self.config = config
        self.log_mel = LogMel()
        self.encoder = AudioEncoder(tower)
        self.layer_weights = nn.Parameter(torch.zeros(self.encoder.num_states))
        self.reader = Reader(self.encoder.hidden_size, config)
        self.head = nn.Linear(config.reader_dim, config.vocab_size)

    def forward(self, waveforms: torch.Tensor, lengths: torch.Tensor,
                chunk_frames: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded waveforms (batch, samples) -> float32 CTC logits (batch, frames, units) and valid frame counts."""
        features, mask = self.log_mel(waveforms, lengths)
        states, frame_mask = self.encoder(features, mask)
        logits = self.logits(self.reader(self.mix(states), frame_mask, chunk_frames))
        return logits, frame_mask.sum(dim=1)

    def mix(self, states: list[torch.Tensor]) -> torch.Tensor:
        """Softmax-weighted mix of the encoder hidden states; computed per frame."""
        weights = torch.softmax(self.layer_weights.float(), dim=0)
        return sum(weight * state for weight, state in zip(weights, states))

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """CTC head, always in float32, also when the rest runs under bf16 autocast."""
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.head(hidden.float())
