"""Reading audio, conversion to mono 16 kHz float32, and cutting long audio into model-sized pieces."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 640          # one encoder frame is 40 ms
MAX_SECONDS = 28.0               # training audio was at most 30 seconds long
SEARCH_SECONDS = 8.0             # look for a quiet spot this far before the limit
ENERGY_WINDOW = 3200             # 0.2 seconds


def to_mono_16k(waveform, sample_rate: int) -> np.ndarray:
    """Any array of samples -> mono float32 at 16 kHz.

    A 2-D array is (samples, channels) and is averaged over channels. Integer samples are
    scaled to [-1, 1]. Other rates are resampled with a polyphase filter.
    """
    waveform = np.asarray(waveform)
    if np.issubdtype(waveform.dtype, np.integer):
        waveform = waveform.astype(np.float32) / np.iinfo(waveform.dtype).max
    waveform = waveform.astype(np.float32, copy=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    elif waveform.ndim != 1:
        raise ValueError(f"expected samples or (samples, channels), got shape {waveform.shape}")
    if sample_rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        common = math.gcd(int(sample_rate), SAMPLE_RATE)
        waveform = resample_poly(waveform, SAMPLE_RATE // common, int(sample_rate) // common).astype(np.float32)
    return np.ascontiguousarray(waveform)


def load_audio(path: str | Path) -> np.ndarray:
    """Read an audio file into mono float32 at 16 kHz.

    WAV, FLAC, OGG/Opus and MP3 are read with libsndfile; anything else (M4A, AAC, WebM,
    video files...) is decoded with `ffmpeg`, which then has to be on the PATH.
    """
    import soundfile as sf

    path = str(path)
    try:
        waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, TypeError) as err:          # libsndfile cannot read this container
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(f"{path}: format not readable by libsndfile and ffmpeg is not installed") from err
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
            check=True, capture_output=True).stdout
        return np.frombuffer(decoded, dtype=np.float32).copy()
    return to_mono_16k(waveform, rate)


def split_long(waveform: np.ndarray, max_seconds: float = MAX_SECONDS) -> list[np.ndarray]:
    """Cut long audio into pieces of at most `max_seconds`, each cut at the quietest spot before the limit.

    The cut is the centre of the lowest-energy 0.2-second window among the `SEARCH_SECONDS`
    before the limit. It only depends on audio before the limit, so it also works when streaming.
    """
    limit = int(max_seconds * SAMPLE_RATE)
    pieces = []
    while len(waveform) > limit:
        first = limit - int(SEARCH_SECONDS * SAMPLE_RATE)
        windows = (limit - first) // ENERGY_WINDOW
        energy = np.square(waveform[first:first + windows * ENERGY_WINDOW]).reshape(windows, -1).mean(axis=1)
        cut = first + int(np.argmin(energy)) * ENERGY_WINDOW + ENERGY_WINDOW // 2
        pieces.append(waveform[:cut])
        waveform = waveform[cut:]
    pieces.append(waveform)
    return pieces
