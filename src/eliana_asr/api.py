"""Public interface: `ElianaASR` for files and arrays, `Stream` for live audio."""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .audio import ENERGY_WINDOW, MAX_SECONDS, SAMPLE_RATE, SEARCH_SECONDS, load_audio, split_long, to_mono_16k
from .decoding import BLANK_ID, collapse, greedy_ctc, penalize_blank
from .hub import load_model_dir, resolve
from .incremental import MEL_PER_FRAME, ModelStream
from .features import HOP_LENGTH
from .model import ElianaCTC

_DTYPES = {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}

# Default torch CPU threads, measured on an Apple M4 and an Intel Core Ultra 9 285H. A 0.48 s streaming
# chunk is a tiny workload: past 2 threads, synchronisation costs more than it saves, and with every
# core of a hybrid CPU (performance + efficiency cores) each small op waits for the slowest core, which
# made streaming 14x slower than real time. Whole-utterance decoding is fastest around 8 threads.
OFFLINE_CPU_THREADS = 8
STREAM_CPU_THREADS = 2
FRAME_SAMPLES = HOP_LENGTH * MEL_PER_FRAME   # one output frame: 40 ms


@dataclass(frozen=True)
class EndpointConfig:
    """When a live stream decides that a sentence has ended (endpointing).

    Silence is the number of consecutive blank frames at the end of the model output (40 ms
    each), checked every time a 0.48-second chunk is decoded, as in sherpa-onnx and WeNet.

    - Rule 1: `rule1_min_trailing_silence` seconds with no words at all: the stream drops that
      audio and starts over (no empty sentence is produced), keeping the last `rule1_keep_seconds`
      so that a word starting right there is not cut.
    - Rule 2: `rule2_min_trailing_silence` seconds of silence after some words: the sentence is
      committed (`Stream.committed`), `Stream.is_endpoint` is set, and the next sentence starts
      fresh, `rule2_keep_seconds` of that silence before it.
    - Rule 3 is the 28-second limit of the model: a sentence that goes on longer is cut at its
      quietest spot (see `Stream`).

    Rule 2 also checks that the pause is really quiet: the loudness of its last 0.48 s (the end
    of a word can still be heard just after the model output it) must be at least `rule2_quiet_db`
    below the speaker's level (the loudness most 40 ms frames of the last 30 seconds stay under). The model sometimes outputs a second or more of blanks while someone is
    still talking; this keeps such stretches from ending the sentence. None turns the check off.

    None disables a rule. Because decisions are taken per 0.48-second chunk, a sentence ends
    between `rule2_min_trailing_silence` and that plus 0.48 s after its last word.
    """

    rule1_min_trailing_silence: float | None = 2.4
    rule2_min_trailing_silence: float | None = 1.2
    rule1_keep_seconds: float = 0.48
    rule2_keep_seconds: float = 0.24
    rule2_quiet_db: float | None = 8.0


LEVEL_FRAMES = 750           # loudness history for rule 2: the last 30 s, in 40 ms frames
LEVEL_PERCENTILE = 75
QUIET_WINDOW_FRAMES = 12     # rule 2 measures the loudness of the last 0.48 s of the pause


def _frame_db(samples: np.ndarray) -> np.ndarray:
    """Loudness (dB) of each whole 40 ms frame of `samples`."""
    count = len(samples) // FRAME_SAMPLES
    frames = samples[: count * FRAME_SAMPLES].reshape(count, FRAME_SAMPLES).astype(np.float64)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)


@contextlib.contextmanager
def _torch_threads(count: int | None):
    """Run with `count` torch CPU threads, then restore the previous setting (None or 0: leave it as is)."""
    previous = torch.get_num_threads()
    change = bool(count) and count != previous
    if change:
        torch.set_num_threads(count)
    try:
        yield
    finally:
        if change:
            torch.set_num_threads(previous)


class ElianaASR:
    """Vietnamese speech recognition: offline transcription and live streaming with one set of weights.

        model = ElianaASR.from_pretrained("nhathoangdev/Eliana-ASR-2.0-vi")
        text = model.transcribe("interview.mp3")

    Output is lower-case Vietnamese words without punctuation.
    """

    def __init__(self, model: ElianaCTC, units, device: str | torch.device = "cpu",
                 dtype: str | torch.dtype | None = None, chunk_frames: int = 12, max_seconds: float = MAX_SECONDS,
                 num_threads: int | None = None, blank_penalty: float = 0.0):
        if blank_penalty < 0:
            raise ValueError("blank_penalty must not be negative")
        self.blank_penalty = float(blank_penalty)   # subtracted from the blank logit before every argmax
        self.device = torch.device(device)
        self.num_threads = num_threads
        self.model = model.to(self.device).eval()
        self.units = units
        if dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.dtype = _DTYPES.get(dtype, dtype) if isinstance(dtype, str) else dtype
        if self.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"dtype must be float32 or bfloat16, got {dtype}")
        self.chunk_frames, self.max_seconds = chunk_frames, max_seconds

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, device: str | torch.device = "cpu",
                        dtype: str | torch.dtype | None = None, revision: str | None = None,
                        cache_dir: str | Path | None = None, token: str | bool | None = None,
                        num_threads: int | None = None) -> "ElianaASR":
        """Load from a Hugging Face repo id or a local directory holding config.json, model.safetensors, units.model.

        `device`: "cpu" (default), "cuda", "cuda:1", "mps"...
        `dtype`: None picks bfloat16 autocast on CUDA and float32 elsewhere; "float32" or "bfloat16"
        force one. Weights always stay in float32; bfloat16 means autocast, and the CTC head runs in float32.
        `num_threads`: torch CPU threads used while this model runs (the previous setting is restored
        after each call). None picks min(torch default, 8) for `transcribe` and min(torch default, 2)
        for streaming; 0 leaves torch's setting untouched. Ignored on GPU.
        """
        directory = resolve(name_or_path, revision, cache_dir, token)
        model, units, config = load_model_dir(directory, cache_dir, token)
        return cls(model, units, device, dtype, config.get("chunk_frames", 12), config.get("max_seconds", MAX_SECONDS),
                   num_threads, config.get("blank_penalty", 0.0))

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16)

    def transcribe(self, audio, sample_rate: int | None = None, batch_seconds: float = 600.0):
        """Transcribe one input, or a list of inputs (returns a list of strings, same order).

        An input is a file path (any common format; decoded to mono 16 kHz), or an array/tensor
        of samples shaped (samples,) or (samples, channels) at `sample_rate` (default 16000).
        Audio longer than 28 seconds is cut at the quietest spot before each 28-second limit and
        the pieces are transcribed separately (`eliana_asr.audio.split_long`).
        """
        single = not isinstance(audio, (list, tuple))
        waveforms = [self._waveform(item, sample_rate) for item in ([audio] if single else audio)]
        texts = [self._join(pieces) for pieces in self.decode_waveforms(waveforms, batch_seconds=batch_seconds)]
        return texts[0] if single else texts

    def stream(self, stable_partials: bool = False, num_threads: int | None = None,
               endpoint: bool | EndpointConfig = False) -> "Stream":
        """A live decoder on the same weights; see `Stream`.

        `num_threads` overrides the CPU threads of this stream. `endpoint=True` (or an
        `EndpointConfig`) ends sentences at pauses; the default False never does, and gives
        exactly the units of `decode_waveforms(..., chunk_frames=12)`.
        """
        return Stream(self, stable_partials, num_threads, endpoint)

    def _threads(self, default: int, override: int | None = None) -> int | None:
        """CPU threads for one call: the explicit setting if any, else min(torch default, `default`)."""
        if self.device.type != "cpu":
            return None
        chosen = override if override is not None else self.num_threads
        return chosen if chosen is not None else min(torch.get_num_threads(), default)

    @torch.inference_mode()
    def decode_waveforms(self, waveforms: list[np.ndarray], chunk_frames: int | None = None,
                         batch_seconds: float = 600.0) -> list[list[list[int]]]:
        """Unit ids of each `split_long` piece of each mono 16 kHz waveform.

        `chunk_frames=None` is offline (the reader sees the whole piece). With `chunk_frames=c`
        the reader only sees up to the end of the current chunk, which gives exactly the units a
        `Stream` produces. Pieces are sorted by length and batched up to `batch_seconds` of padded audio.
        """
        with _torch_threads(self._threads(OFFLINE_CPU_THREADS)):
            return self._decode_waveforms(waveforms, chunk_frames, batch_seconds)

    def _decode_waveforms(self, waveforms: list[np.ndarray], chunk_frames: int | None,
                          batch_seconds: float) -> list[list[list[int]]]:
        pieces = [(item, piece) for item, waveform in enumerate(waveforms)
                  for piece in split_long(waveform, self.max_seconds)]
        order = sorted(range(len(pieces)), key=lambda position: len(pieces[position][1]))
        decoded: list[list[int]] = [[] for _ in pieces]
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order) and len(pieces[order[stop]][1]) * (stop - start + 1) <= batch_seconds * SAMPLE_RATE:
                stop += 1
            batch = [pieces[position][1] for position in order[start:stop]]
            lengths = torch.tensor([len(wave) for wave in batch])
            padded = torch.zeros(len(batch), int(lengths.max()))
            for row, wave in enumerate(batch):
                padded[row, : len(wave)] = torch.from_numpy(np.ascontiguousarray(wave))
            with self.autocast():
                logits, frames = self.model(padded.to(self.device), lengths.to(self.device), chunk_frames=chunk_frames)
            for position, ids in zip(order[start:stop], greedy_ctc(logits, frames, self.blank_penalty)):
                decoded[position] = ids
            start = stop
        result: list[list[list[int]]] = [[] for _ in waveforms]
        for (item, _), ids in zip(pieces, decoded):
            result[item].append(ids)
        return result

    def _join(self, pieces: list[list[int]]) -> str:
        return " ".join(text for text in (self.units.decode(ids) for ids in pieces) if text)

    @staticmethod
    def _waveform(item, sample_rate: int | None) -> np.ndarray:
        if isinstance(item, (str, Path)):
            if sample_rate is not None:
                raise ValueError("sample_rate applies to arrays, not to files")
            return load_audio(item)
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        return to_mono_16k(item, sample_rate or SAMPLE_RATE)


class _Piece:
    """Incremental decoding of one piece (a stretch of audio decoded as its own utterance)."""

    def __init__(self, asr: ElianaASR):
        self.asr = asr
        self.stream = ModelStream(asr.model, asr.chunk_frames)
        self.given = 0                 # samples of the piece given to the model so far
        self.previous = BLANK_ID       # best unit of the last decoded frame, for merging repeats
        self.units: list[int] = []
        self.best: list[int] = []      # best unit of every decoded frame (for endpointing)
        self.checked = 0               # frames already checked for a pause

    def advance(self, piece: np.ndarray, final: bool) -> None:
        """Give the model the part of `piece` (audio from the start of the piece) it has not seen yet."""
        if len(piece) <= self.given and not final:
            return
        new = torch.from_numpy(np.ascontiguousarray(piece[self.given:]))
        self.given = len(piece)
        with torch.inference_mode(), self.asr.autocast():
            logits = self.stream.push(new, final)
        best = penalize_blank(logits, self.asr.blank_penalty).argmax(dim=-1).tolist()
        self.best += best
        units, self.previous = collapse(best, self.previous)
        self.units += units

    def fork(self) -> "_Piece":
        """An independent copy of the decoding state; the network itself is shared, not copied."""
        memo = {id(module): module for module in self.asr.model.modules()}
        memo[id(self.asr)] = self.asr
        with torch.inference_mode():
            return copy.deepcopy(self, memo)


class Stream:
    """Live decoding: feed audio as it arrives, read the transcript so far.

        stream = model.stream()
        for chunk in microphone(sample_rate=16000):    # float32 (or int16) mono samples, any length
            partial = stream.feed(chunk)               # transcript up to now
        final = stream.finish()                        # flush the end; the stream is ready for new audio

    The reader sees audio in chunks of 0.48 s: the words of a chunk appear as soon as the chunk
    is complete (plus compute time), and only new audio is computed on each call (KV-cache).

    Long audio. The model was trained on utterances of at most 30 s, so audio is decoded in
    pieces of at most 28 s, cut exactly like `transcribe` cuts files (`split_long`): at the
    quietest 0.2-second window in seconds 20 to 28 of the current piece. That cut point is only
    known once the piece passes 28 s. Two ways to handle the 8 seconds in between:

    - default (`stable_partials=False`): nothing waits. Past second 20.1 of a piece, the
      partial transcript comes from a provisional copy of the decoder that simply continues the
      piece. When the piece passes 28 s, the cut is chosen and the text after second ~20 of that
      piece is recomputed: the piece before the cut is finished, a new piece starts at the cut
      and catches up on the audio since then (at most 7.9 s, computed in that one call). The
      last few seconds of the partial transcript may change at that moment.
    - `stable_partials=True`: the partial transcript only ever grows, but past second 20.1 of a
      piece it pauses until the cut is known (up to ~8 s behind live audio).

    Both give the same final transcript, identical to `model.decode_waveforms(..., chunk_frames=12)`
    on the whole audio. Up to 28 s of audio no cut happens: partial transcripts are never revised and
    `finish` only adds the words of the last, incomplete chunk.

    Sentences. With `endpoint=True` (or an `EndpointConfig`) the stream also ends a sentence when
    the speaker pauses (by default 1.2 s of silence after some words), then starts the next one
    from a fresh state:

        stream = model.stream(endpoint=True)
        for chunk in microphone(sample_rate=16000):
            stream.feed(chunk)
            if stream.is_endpoint:                     # a sentence just ended
                print(stream.committed[-1])
            else:
                print(stream.partial, end="\r")       # the sentence being spoken

    `committed` holds the finished sentences (never changed afterwards), `partial` the current one
    and `text` all of them. With `stable_partials=True` no pause is detected in seconds 20 to 28
    of a sentence, where the partial transcript waits for the cut. The result no longer equals
    `decode_waveforms` (sentences are decoded separately), but it is the same whatever the size
    of the pieces given to `feed`.
    """

    def __init__(self, asr: ElianaASR, stable_partials: bool = False, num_threads: int | None = None,
                 endpoint: bool | EndpointConfig = False):
        self.asr, self.stable_partials = asr, stable_partials
        self.endpoint = EndpointConfig() if endpoint is True else (endpoint or None)
        self._threads = asr._threads(STREAM_CPU_THREADS, num_threads)
        self._limit = int(asr.max_seconds * SAMPLE_RATE)
        # split_long never cuts before this sample of a piece: audio before it surely belongs to the current piece.
        self._earliest_cut = self._limit - int(SEARCH_SECONDS * SAMPLE_RATE) + ENERGY_WINDOW // 2
        self._reset()

    def _reset(self) -> None:
        self._audio = np.zeros(0, dtype=np.float32)   # audio of the current piece, with spare room at the end
        self._length = 0
        self._done: list[str] = []                    # text of finished pieces
        self._exact = _Piece(self.asr)                # fed only with audio surely before the next cut
        self._ahead: _Piece | None = None             # provisional decoder past the earliest cut point
        self._levels = np.zeros(0)                    # loudness of recent frames before the current piece
        self.is_endpoint = False

    def reset(self) -> None:
        """Drop all audio and text without decoding the rest (unlike `finish`)."""
        self._reset()

    @property
    def committed(self) -> tuple[str, ...]:
        """Finished sentences (or 28-second pieces), oldest first; they never change."""
        return tuple(text for text in self._done if text)

    @property
    def partial(self) -> str:
        """Transcript of the current sentence (or piece) so far; it may still grow."""
        return self.asr.units.decode((self._ahead or self._exact).units)

    @property
    def text(self) -> str:
        """Transcript so far."""
        return " ".join(text for text in self._done + [self.partial] if text)

    def feed(self, samples) -> str:
        """Add mono 16 kHz samples (array or tensor, float in [-1, 1] or int16) and return the transcript so far."""
        if isinstance(samples, torch.Tensor):
            samples = samples.detach().cpu().numpy()
        samples = to_mono_16k(samples, SAMPLE_RATE)
        if self._length + len(samples) > len(self._audio):
            grown = np.empty(max(2 * len(self._audio), self._length + len(samples)), dtype=np.float32)
            grown[: self._length] = self._audio[: self._length]
            self._audio = grown
        self._audio[self._length: self._length + len(samples)] = samples
        self._length += len(samples)
        self.is_endpoint = False
        with _torch_threads(self._threads):
            if self.endpoint is None:
                self._cut_if_long()
                self._advance(self._length)
            else:
                self._decode_with_endpoints()
        return self.text

    def _cut_if_long(self) -> bool:
        """Past the 28-second limit, finish the piece before its cut point and keep the rest."""
        if self._length <= self._limit:
            return False
        *done, rest = split_long(self._audio[: self._length], self.asr.max_seconds)
        for piece in done:
            self._finish_piece(piece)
        self._drop_start(self._length - len(rest))
        return True

    def _advance(self, end: int) -> None:
        """Decode the current piece up to sample `end`."""
        self._exact.advance(self._audio[: min(end, self._earliest_cut)], final=False)
        if not self.stable_partials and end > self._earliest_cut:
            if self._ahead is None:
                self._ahead = self._exact.fork()
            self._ahead.advance(self._audio[:end], final=False)

    def _decode_with_endpoints(self) -> None:
        # Decode all new audio at once (fast), then look for a pause at every chunk end in order, as if
        # the audio had come one chunk at a time; after a sentence ends, decode the rest again from there.
        # The 28-second cut only happens once no pause is found before it.
        while True:
            self._advance(min(self._length, self._limit))
            if self._end_sentence_at_pause():
                continue
            if self._cut_if_long():
                self.is_endpoint = True
                continue
            return

    def _drop_start(self, count: int, speech: bool = True) -> None:
        """Remove the first `count` samples of the current piece's audio.

        `speech=False` (silence dropped by rule 1) keeps it out of the loudness history, which
        estimates the speaker's level: a long wait before speaking must not lower that estimate.
        """
        if self.endpoint is not None and speech:
            self._levels = np.concatenate([self._levels, _frame_db(self._audio[:count])])[-LEVEL_FRAMES:]
        self._audio = self._audio[count: self._length].copy()
        self._length -= count

    def _quiet(self, end: int, blanks: int, margin_db: float) -> bool:
        """Whether the end of the pause before frame `end` is `margin_db` below the speaker's level."""
        if blanks == 0:                       # only with a zero threshold: nothing to measure
            return True
        # Speaker's level: the louder of the recent history and the sentence being ended (up to its pause),
        # so a short sentence after long quiet stretches is still measured against its own speech.
        sentence = _frame_db(self._audio[: (end - blanks) * FRAME_SAMPLES])
        level = max(np.percentile(part, LEVEL_PERCENTILE)
                    for part in (np.concatenate([self._levels, sentence])[-LEVEL_FRAMES:], sentence) if len(part))
        start = end - min(blanks, QUIET_WINDOW_FRAMES)
        pause = self._audio[start * FRAME_SAMPLES: end * FRAME_SAMPLES].astype(np.float64)
        pause_db = 10 * np.log10(np.mean(pause ** 2) + 1e-10)
        return pause_db <= level - margin_db

    def _end_sentence_at_pause(self) -> bool:
        decoder, config, step = self._ahead or self._exact, self.endpoint, self.asr.chunk_frames
        best = decoder.best
        for end in range(decoder.checked + step, len(best) + 1, step):
            decoder.checked = end
            blanks = 0
            while blanks < end and best[end - 1 - blanks] == BLANK_ID:
                blanks += 1
            spoken = blanks < end
            limit = config.rule2_min_trailing_silence if spoken else config.rule1_min_trailing_silence
            if limit is None or blanks * FRAME_SAMPLES < limit * SAMPLE_RATE - 1e-6:
                continue
            if spoken and config.rule2_quiet_db is not None and not self._quiet(end, blanks, config.rule2_quiet_db):
                continue
            if spoken:
                self._done.append(self.asr.units.decode(collapse(best[:end], BLANK_ID)[0]))
                self.is_endpoint = True
            # The next sentence starts at this chunk end, `keep` seconds of silence earlier; audio after it
            # (decoded already, but as part of the finished sentence) is decoded again in the next one.
            keep = config.rule2_keep_seconds if spoken else config.rule1_keep_seconds
            start = end * FRAME_SAMPLES - min(int(keep * SAMPLE_RATE), blanks * FRAME_SAMPLES)
            self._exact, self._ahead = _Piece(self.asr), None
            self._drop_start(start, speech=spoken)
            return True
        return False

    def finish(self) -> str:
        """Mark the end of the audio: return the final transcript and reset for new audio.

        The reset clears `committed` too: keep the returned text if you need it.
        """
        # Without a cut the provisional decoder has seen exactly the audio the exact one would get.
        with _torch_threads(self._threads):
            self._finish_piece(self._audio[: self._length], self._ahead or self._exact)
        text = " ".join(text for text in self._done if text)
        self._reset()
        return text

    def _finish_piece(self, piece: np.ndarray, decoder: _Piece | None = None) -> None:
        decoder = decoder or self._exact
        decoder.advance(piece, final=True)
        self._done.append(self.asr.units.decode(decoder.units))
        self._exact, self._ahead = _Piece(self.asr), None
