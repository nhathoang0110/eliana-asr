<div align="center">

<img src="https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi/resolve/main/assets/cover.webp" alt="Eliana-ASR" width="720">

# Eliana-ASR

**Vietnamese speech recognition: offline transcription and live streaming with one set of weights, on a CPU**

**English** · [Tiếng Việt](https://github.com/nhathoang0110/eliana-asr/blob/main/README.vi.md)

[![PyPI](https://img.shields.io/pypi/v/eliana-asr)](https://pypi.org/project/eliana-asr/)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-Eliana--ASR--2.0--vi-yellow)](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20try%20it-Space-blue)](https://huggingface.co/spaces/nhathoangdev/eliana-asr)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Tests](https://github.com/nhathoang0110/eliana-asr/actions/workflows/publish.yml/badge.svg)](https://github.com/nhathoang0110/eliana-asr/actions/workflows/publish.yml)

</div>

Python package for [Eliana-ASR-2.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi) (363M parameters) and the earlier [Eliana-ASR-1.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-1.0-vi). The same weights transcribe whole files (offline) and live microphone audio (streaming, 0.48-second chunks). It runs on a laptop CPU with no GPU, and the audio never leaves the machine.

Among open Vietnamese streaming models with at most 400M parameters, Eliana-ASR-2.0-vi has the **lowest error rate on both Group A and Group B**, in both modes:

| WER % (lower is better) | Params | Group A, streaming | Group A, offline | Group B, streaming | Group B, offline |
|---|---:|---:|---:|---:|---:|
| **Eliana-ASR-2.0-vi** (0.48 s chunks) | 363M | **4.98** | **4.19** | **15.84** | **14.40** |
| VietNote-Zipformer-78M-Streaming (0.64 s chunks) | 72M | 6.81 | 5.51 | 17.29 | 15.77 |
| Zipformer-30M-RNNT-Streaming (0.64 s chunks) | 25M | 5.97 | 6.59 | 18.89 | 18.93 |
| VieGem-ASR (0.48 s chunks) | 359M | 7.77 | 6.36 | 20.92 | 19.15 |
| Eliana-ASR-1.0-vi (0.48 s chunks) | 353M | 5.43 | 4.70 | 17.68 | 16.44 |

Group A is 8 public test sets; Group B is VietMed, four technology, finance, education and public-administration test sets, and Speech-MASSIVE. The full 31-system comparison and the evaluation protocol are on the [model card](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi). Every number can be reproduced with [vi-asr-bench](https://github.com/nhathoang0110/vi-asr-bench).

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Options](#options)
- [Speed on CPU](#speed-on-cpu)
- [Streaming and long audio](#streaming-and-long-audio)
- [Sentences (endpointing)](#sentences-endpointing)
- [Model files](#model-files)
- [Versions](#versions)
- [License](#license)

## Install

```bash
pip install -U eliana-asr
```

`-U` matters if an older version is installed: without it pip keeps the old package, and Eliana-ASR-2.0-vi needs version 2.0.0 or later.

Python 3.10 or newer. WAV, FLAC, OGG and MP3 are read with libsndfile; other formats (M4A, WebM...) need `ffmpeg` on the system.

## Quick start

Transcribe a file:

```python
from eliana_asr import ElianaASR

model = ElianaASR.from_pretrained("nhathoangdev/Eliana-ASR-2.0-vi")   # or a local directory
text = model.transcribe("interview.wav")                               # any common format, converted to mono 16 kHz
print(text)
```

Transcribe live audio with the same model:

```python
stream = model.stream()
for chunk in microphone(sample_rate=16000):   # your audio source: float32 (or int16) mono blocks, any length
    partial = stream.feed(chunk)              # transcript so far
print(stream.finish())                        # final transcript
```

`microphone(...)` stands for any source of 16 kHz mono sample blocks. Output is lower-case words **without punctuation or capitalization**.

## Options

| Option | Default | Meaning |
|---|---|---|
| `from_pretrained(..., device=)` | `"cpu"` | `"cuda"`, `"cuda:1"`, `"mps"`... |
| `from_pretrained(..., dtype=)` | `None` | CPU: fp32. CUDA: bf16 autocast (the CTC head stays fp32). Force with `"float32"` or `"bfloat16"`. |
| `num_threads=` on `from_pretrained` or `stream` | `None` | CPU threads; `None` uses at most 2 for streaming and at most 8 for files, `0` leaves torch's setting untouched. |
| `transcribe(audio, sample_rate=)` | 16000 | `audio` is a file path, an array or tensor of samples, or a list of these (returns a list). |
| `stream(stable_partials=)` | `False` | See [Streaming and long audio](#streaming-and-long-audio). |
| `stream(endpoint=)` | `False` | See [Sentences](#sentences-endpointing). |

The package restores torch's thread setting after each call. More threads make streaming much slower, above all on CPUs with both performance and efficiency cores.

## Speed on CPU

Eliana-ASR-2.0-vi, measured with the default settings:

| | Apple M4 | Intel Core i9-14900K |
|---|---:|---:|
| Streaming 25 s of audio | 8.5 s | 6.6 s |
| Slowest 0.48 s chunk | 0.20 s | 0.13 s |
| Transcribing a 60 s file | 2.0 s | 1.9 s |

Eliana-ASR-1.0-vi runs at the same speed. Version 2.0.0 of the package also computes the convolution modules of 2.0 several times faster on CPUs without oneDNN, such as Apple silicon.

## Streaming and long audio

The reader sees audio in 0.48-second chunks: the words of a chunk appear as soon as the chunk is complete (plus compute time), and each `feed` only computes the new audio (KV-cache).

The model was trained on utterances of at most 30 seconds, so audio is decoded in segments of at most 28 seconds, cut exactly like `transcribe` cuts files: at the quietest 0.2-second window in seconds 20–28 of the segment. The cut point is only known once the segment passes 28 seconds. Two modes:

- **`model.stream()` (default): nothing waits.** Past second 20.1 of a segment, the partial text comes from a copy of the decoder that simply continues the segment. When the segment passes 28 seconds the cut is chosen: the part before the cut is finalised, and a new segment starts at the cut and catches up on the audio since then (at most 7.9 seconds, computed within that one `feed` call). The last few seconds of the partial text may change at that moment.
- **`model.stream(stable_partials=True)`:** the partial text only grows and is never rewritten, but past second 20.1 of a segment it pauses until the cut is known (up to about 8 seconds behind the audio).

Both give the same final text, identical to `model.decode_waveforms(..., chunk_frames=12)` on the whole audio. Up to 28 seconds of audio there is no cut: partial text is never revised and `finish()` only adds the words of the last, incomplete chunk.

## Sentences (endpointing)

For a live microphone, `model.stream(endpoint=True)` ends a sentence when the speaker pauses, as in sherpa-onnx and WeNet: silence is the number of consecutive blank frames at the end of the model output, checked at the end of every 0.48-second chunk.

```python
stream = model.stream(endpoint=True)
for chunk in microphone(sample_rate=16000):
    stream.feed(chunk)
    if stream.is_endpoint:               # a sentence just ended
        print(stream.committed[-1])
    else:
        print(stream.partial, end="\r")  # the sentence being spoken
```

- **1.2 seconds of silence after some words:** the sentence goes to `stream.committed` (never changed again), `is_endpoint` is set and the next sentence starts from a fresh state (with the last 0.24 s of the silence). Decisions are taken per 0.48-second chunk, so a sentence ends 1.2 to 1.7 seconds after its last word.
- **The silence must also be quiet:** its last 0.48 s at least 8 dB below the recent speech level. The model sometimes outputs nothing for over a second while someone is still talking; this check keeps the sentence from being cut there.
- **2.4 seconds of silence with no words yet:** that silence is dropped; no empty sentence is produced.
- **Speech running past 28 seconds without a pause** is cut as described above.

Thresholds are set with `EndpointConfig` (`None` disables a rule). `stream.reset()` drops all audio and text without decoding the rest; `finish()` also clears `committed`, so keep the text it returns.

The default `endpoint=False` never ends sentences and behaves as described in the previous section. With endpointing on, sentences are decoded separately, so the result no longer equals `decode_waveforms`, but it does not depend on how the audio is split across `feed` calls.

## Model files

`from_pretrained` downloads `config.json`, `model.safetensors` and `units.model`. If `model.safetensors` does not bundle the encoder (`"bundled": false` in `config.json`), the package also downloads `model.safetensors` of [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) at a pinned revision and takes the audio tower from it.

## Versions

| Package | Models it loads | Notes |
|---|---|---|
| 2.0.0 | Eliana-ASR-1.0-vi, Eliana-ASR-2.0-vi | Convolution modules in the reader; blank penalty read from `config.json` |
| 1.0.0 | Eliana-ASR-1.0-vi | First release |

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only. The audio encoder comes from [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) and is licensed under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license) (Gemma 4 license).
