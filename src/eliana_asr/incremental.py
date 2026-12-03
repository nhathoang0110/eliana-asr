"""Run the model incrementally: each call computes only the new audio, never the utterance prefix again.

The result is (mathematically) identical to one `ElianaCTC.forward(chunk_frames=c)` pass over
the whole utterance, because all three stages only look to the left and each keeps exactly the
past it needs:

- log-mel: frame i reads samples 160·i - 160 to 160·i + 160, so only a tail of unused samples is kept;
- encoder: the subsampling layer sees 3 mel frames on each side, sliding-window attention sees
  11 frames to the left and the causal conv 4. The output of a layer at frame t depends only on
  that layer's input from frame t - 15 to t, so each layer keeps a few dozen recent input frames;
- reader: the conv keeps the last 14 projected frames; attention sees EVERY frame to the left, so
  it keeps a full KV-cache, keys rotated at their absolute positions.

Encoder and reader only run once a whole chunk is available (or at the end of the audio), just
as the chunk mask lets each frame see to the end of its chunk.
"""

from __future__ import annotations

import importlib
import math

import torch
from torch.nn import functional as F

from .features import FRAME_LENGTH, HOP_LENGTH, NUM_MEL_BINS
from .model import AudioEncoder, ElianaCTC, KVCache, Reader

MEL_PER_FRAME = 4           # two stride-2 convs in the encoder: 4 mel frames per encoder frame
_UNFOLD = FRAME_LENGTH + 1  # LogMel takes a window one sample longer and drops the last sample


class EncoderStream:
    """Runs the Google audio tower incrementally, exactly like a whole-utterance pass.

    Subsampling: encoder frame u reads mel frames 4u - 3 to 4u + 3, so each call runs it on mel
    frames from 4(u0 - 1) on and drops the first output (it lacks left context).

    Each conformer layer: attention sees `attention_context_left - 1` frames to the left (sliding
    window, nothing to the right) and the causal conv `conv_kernel_size - 1`, so the output at
    frame t depends only on inputs from t - (attention_context_left - 1) - (conv_kernel_size - 1)
    on. Each layer keeps that many recent input frames, rounded up to a multiple of the attention
    block so blocks line up with those of a whole pass; the next call runs the layer on
    [kept frames + new frames] and keeps only the outputs of the new frames.
    """

    def __init__(self, encoder: AudioEncoder):
        self.encoder, self.tower = encoder, encoder.tower
        config = self.tower.config
        if config.attention_context_right != 0:
            raise ValueError("encoder looks to the right; it cannot run incrementally")
        reach = (config.attention_context_left - 1) + (config.conv_kernel_size - 1)
        self.context = math.ceil(reach / config.attention_chunk_size) * config.attention_chunk_size
        gemma = importlib.import_module(type(self.tower).__module__)
        self._mask_function = gemma.sliding_window_mask_function(
            (config.attention_context_left - 1, config.attention_context_right))
        self._create_mask = gemma.create_bidirectional_mask
        self._masks: dict[tuple, torch.Tensor | None] = {}
        self._mel: torch.Tensor | None = None   # mel frames from 4(done - 1) to the end of what arrived
        self._mel_start = 0                      # absolute index of the first mel frame in _mel
        self.done = 0                            # encoder frames returned so far
        self._inputs: list[torch.Tensor | None] = [None] * len(self.tower.layers)

    def _attention_mask(self, x: torch.Tensor) -> torch.Tensor | None:
        """Blocked sliding-window mask, built exactly as in the audio tower's `forward`."""
        key = (x.shape[1], x.dtype, x.device)
        if key not in self._masks:
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            mask = self._create_mask(config=self.tower.config, inputs_embeds=x, attention_mask=valid,
                                     and_mask_function=self._mask_function)
            self._masks[key] = None if mask is None else self.tower._convert_4d_mask_to_blocked_5d(mask)
        return self._masks[key]

    def push(self, features: torch.Tensor, final: bool) -> list[torch.Tensor]:
        """New log-mel frames (1, frames, 128) -> hidden states of the new encoder frames.

        Before the end of the audio only frames with all 4 mel frames are returned; `final=True`
        returns the last one too, with missing mel frames zero-padded as in a whole pass. The
        result is ordered like `AudioEncoder.forward`: subsampling output then the 12 layer
        outputs, each (1, frames, hidden size).
        """
        self._mel = features if self._mel is None else torch.cat([self._mel, features], dim=1)
        total = self._mel_start + self._mel.shape[1]
        stop = -(-total // MEL_PER_FRAME) if final else total // MEL_PER_FRAME
        if stop <= self.done:
            return []
        first = max(0, self.done - 1)
        window = self._mel[:, first * MEL_PER_FRAME - self._mel_start:
                           (total if final else stop * MEL_PER_FRAME) - self._mel_start]
        try:
            valid = torch.ones(window.shape[:2], dtype=torch.bool, device=window.device)
            x, _ = self.tower.subsample_conv_projection(window, valid)
            x = x[:, self.done - first:]
            new = x.shape[1]
            states = [x]
            for number, layer in enumerate(self.tower.layers):
                previous = self._inputs[number]
                inputs = x if previous is None else torch.cat([previous, x], dim=1)
                out = layer(inputs, attention_mask=self._attention_mask(inputs),
                            position_embeddings=self.tower.rel_pos_enc(inputs))
                self._inputs[number] = inputs[:, -self.context:]
                x = out[:, -new:]
                states.append(x)
        finally:
            # The AudioEncoder hooks record every output; not needed here, drop them to free memory.
            self.encoder._states = []
        self.done = stop
        keep = max(0, stop - 1) * MEL_PER_FRAME
        self._mel, self._mel_start = self._mel[:, keep - self._mel_start:], keep
        return states


class ReaderStream:
    """Incremental reader: a 14-frame buffer for the conv and a KV-cache for each attention layer.

    Each call takes frames starting at a chunk boundary, made of whole chunks, or the end of the
    utterance. New queries see every cached frame and the new frames of their own or earlier
    chunks, exactly as `chunk_attention_mask`.
    """

    def __init__(self, reader: Reader, chunk_frames: int):
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be positive")
        self.reader, self.chunk_frames = reader, chunk_frames
        self.left_chunks = reader.config.left_chunks
        self.position = 0              # frames processed = absolute position of the next frame
        self._key_start = 0            # absolute position of the oldest key still cached
        self._conv_tail: torch.Tensor | None = None
        self._caches = [KVCache() for _ in reader.layers]

    def push(self, x: torch.Tensor) -> torch.Tensor:
        """New frames (1, frames, input size) -> normalised output (1, frames, reader size)."""
        reader, chunk = self.reader, self.chunk_frames
        if self.position % chunk:
            raise RuntimeError("the end of the utterance was already pushed; no more frames accepted")
        frames = x.shape[1]
        x = reader.project(reader.input_norm(x))
        if self._conv_tail is None:
            # A whole pass pads zeros on the left before the conv.
            self._conv_tail = x.new_zeros(1, reader.config.conv_kernel - 1, x.shape[2])
        padded = torch.cat([self._conv_tail, x], dim=1)
        self._conv_tail = padded[:, padded.shape[1] - (reader.config.conv_kernel - 1):]
        x = x + F.gelu(reader.conv(padded.transpose(1, 2))).transpose(1, 2)

        start = self.position
        query_chunk = torch.arange(start, start + frames, device=x.device) // chunk
        key_chunk = torch.arange(self._key_start, start + frames, device=x.device) // chunk
        allowed = key_chunk[None, :] <= query_chunk[:, None]
        if self.left_chunks is not None:
            allowed &= key_chunk[None, :] >= query_chunk[:, None] - self.left_chunks
        allowed = allowed[None, None]
        for layer, cache in zip(reader.layers, self._caches):
            x = layer(x, allowed, start, cache)
        self.position = start + frames
        if self.left_chunks is not None:
            oldest = max(0, (self.position // chunk - self.left_chunks) * chunk)
            for cache in self._caches:
                cache.drop_oldest(oldest - self._key_start)
            self._key_start = max(self._key_start, oldest)
        return reader.output_norm(x)


class ModelStream:
    """The whole model running incrementally on one utterance: new samples in, settled logits out.

    The logits of a frame are returned once its whole chunk has audio, i.e. once one sample past
    the end of the chunk has arrived (the last mel frame of the chunk needs that sample).
    `push(..., final=True)` marks the end of the utterance and returns the remaining frames.
    """

    def __init__(self, model: ElianaCTC, chunk_frames: int):
        self.model, self.chunk_frames = model, chunk_frames
        self.encoder = EncoderStream(model.encoder)
        self.reader = ReaderStream(model.reader, chunk_frames)
        self._samples: torch.Tensor | None = None   # padded samples from the window start of the next mel frame
        self._mel: list[torch.Tensor] = []         # mel frames not yet given to the encoder
        self._mel_pending = 0
        self.finished = False

    def push(self, samples: torch.Tensor, final: bool = False) -> torch.Tensor:
        """New samples (1-D, 16 kHz) -> float32 logits (new frames, units)."""
        if self.finished:
            raise RuntimeError("the utterance has ended")
        device = self.model.layer_weights.device
        samples = samples.to(device=device, dtype=torch.float64)
        if self._samples is None:
            # As LogMel.forward: half a window of zeros before the utterance.
            samples = F.pad(samples, (FRAME_LENGTH // 2, 0))
        else:
            samples = torch.cat([self._samples, samples])
        count = (samples.shape[0] - _UNFOLD) // HOP_LENGTH + 1 if samples.shape[0] >= _UNFOLD else 0
        if count:
            self._mel.append(self.model.log_mel.from_padded(samples[: (count - 1) * HOP_LENGTH + _UNFOLD])[None])
            self._mel_pending += count
        self._samples = samples[count * HOP_LENGTH:]

        # Encoder and reader only run on whole chunks, unless the utterance has ended.
        per_chunk = self.chunk_frames * MEL_PER_FRAME
        given = self._mel_pending if final else self._mel_pending // per_chunk * per_chunk
        outputs = []
        if given or final:
            mel = torch.cat(self._mel, dim=1) if self._mel else torch.zeros(1, 0, NUM_MEL_BINS, device=device)
            self._mel = [mel[:, given:]] if given < mel.shape[1] else []
            self._mel_pending -= given
            states = self.encoder.push(mel[:, :given], final)
            if states:
                outputs.append(self.model.logits(self.reader.push(self.model.mix(states)))[0])
        self.finished = final
        vocab = self.model.head.out_features
        return outputs[0] if outputs else torch.zeros(0, vocab, device=device)
