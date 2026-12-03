"""Batched log-mel features matching the feature extractor of google/embeddinggemma-2.

Parameters follow the original extractor: periodic Hann window of 20 ms, hop 10 ms, 512-point
FFT, 128 HTK mel bands from 0 to 8,000 Hz, magnitude (not power), log(mel + 0.001), no
per-utterance normalisation. Padding is half-causal: half a window of zeros is prepended and
nothing is appended, so mel frame i only sees audio up to i * 10 + 10 ms.

One deliberate difference from the original extractor: audio longer than 30 seconds is not
truncated.
"""

from __future__ import annotations

import torch
from transformers.audio_utils import mel_filter_bank

SAMPLE_RATE = 16000
FRAME_LENGTH = 320
HOP_LENGTH = 160
FFT_LENGTH = 512
NUM_MEL_BINS = 128
MEL_FLOOR = 1e-3
# The original extractor takes a window one sample longer and drops the last sample (room for
# pre-emphasis, which is disabled here).
_UNFOLD_SIZE = FRAME_LENGTH + 1


def num_frames(num_samples: torch.Tensor) -> torch.Tensor:
    """Number of valid mel frames for audio of `num_samples` samples."""
    return torch.clamp((num_samples - FRAME_LENGTH // 2 - 1) // HOP_LENGTH + 1, min=0)


class LogMel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        filters = mel_filter_bank(
            num_frequency_bins=FFT_LENGTH // 2 + 1, num_mel_filters=NUM_MEL_BINS, min_frequency=0.0,
            max_frequency=8000.0, sampling_rate=SAMPLE_RATE, norm=None, mel_scale="htk",
        )
        self.register_buffer("mel_filters", torch.from_numpy(filters).to(torch.float64), persistent=False)
        self.register_buffer("window", torch.hann_window(FRAME_LENGTH, periodic=True, dtype=torch.float64),
                             persistent=False)

    @torch.no_grad()
    def forward(self, waveforms: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded waveforms (batch, samples) and true lengths -> log-mel (batch, frames, 128) and frame mask.

        The Fourier transform runs in float64 to match the original extractor to 1e-4; the result is float32.
        """
        padded = torch.nn.functional.pad(waveforms.to(torch.float64), (FRAME_LENGTH // 2, 0))
        log_mel = self.from_padded(padded)
        valid = num_frames(lengths.to(log_mel.device))
        mask = torch.arange(log_mel.shape[1], device=log_mel.device)[None, :] < valid[:, None]
        return log_mel, mask

    @torch.no_grad()
    def from_padded(self, padded: torch.Tensor) -> torch.Tensor:
        """Float32 log-mel of a waveform that already carries half a window of leading zeros.

        Mel frame i reads padded samples 160·i to 160·i + 320 and only exists once padded sample
        160·i + 320 has arrived. The incremental decoder calls this on consecutive slices of the
        padded samples and gets exactly the frames of a whole-utterance pass.
        """
        frames = padded.to(torch.float64).unfold(-1, _UNFOLD_SIZE, HOP_LENGTH)[..., :-1]
        magnitude = torch.fft.rfft(frames * self.window, n=FFT_LENGTH).abs()
        return torch.log(magnitude @ self.mel_filters + MEL_FLOOR).to(torch.float32)
