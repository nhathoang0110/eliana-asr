"""Tests on a small randomly initialised network with the same architecture as the release model.

The audio tower is a small Gemma 4 audio tower (subsampling, sliding-window attention, causal
conv), so every code path of the real encoder runs, quickly, on CPU.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from eliana_asr import ElianaASR, load_audio
from eliana_asr.audio import SAMPLE_RATE, to_mono_16k
from eliana_asr.hub import load_model_dir, save_model_dir
from eliana_asr.model import ElianaCTC, ModelConfig, audio_config_dict, build_audio_tower

CHUNK_SAMPLES = 12 * 640
TINY_AUDIO = {"hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2,
              "subsampling_conv_channels": [128, 4], "output_proj_dims": 32}


class IdUnits:
    """Stands in for the unit model: text is the unit ids, so texts compare unit sequences exactly."""

    def decode(self, ids):
        return " ".join(map(str, ids))


def tiny_network(**overrides) -> ElianaCTC:
    torch.manual_seed(0)
    tower = build_audio_tower(TINY_AUDIO)
    torch.manual_seed(1)
    model = ElianaCTC(ModelConfig(vocab_size=40, reader_dim=48, reader_layers=3, reader_heads=4,
                                  reader_ffn_dim=96, **overrides), tower).eval()
    with torch.no_grad():
        model.layer_weights.normal_()
        model.head.bias[0] += 1.0        # enough blanks for blanks, repeats and new units to all occur
    return model


def speech_like(samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(samples) / SAMPLE_RATE
    envelope = 0.1 + np.abs(np.sin(2 * np.pi * rng.uniform(1, 4) * t + rng.uniform(0, 6)))
    return (0.1 * envelope * rng.standard_normal(samples)).astype(np.float32)


def ids(text: str) -> list[int]:
    return [int(unit) for unit in text.split()]


@pytest.fixture(scope="module")
def asr():
    return ElianaASR(tiny_network(), IdUnits())


def chunked_reference(asr, waveform):
    return [unit for piece in asr.decode_waveforms([waveform], chunk_frames=12)[0] for unit in piece]


def feed_all(stream, waveform, sizes):
    start, partials = 0, []
    for size in sizes:
        if start >= len(waveform):
            break
        partials.append((start + size, stream.feed(waveform[start: start + size])))
        start += size
    return partials, stream.finish()


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("seconds", [0.2, 0.48, 7.3, 19.9, 24.0, 41.0, 70.5])
def test_stream_final_units_equal_the_chunk_masked_pass(asr, stable, seconds):
    waveform = speech_like(int(seconds * SAMPLE_RATE), seed=int(seconds * 10))
    expected = chunked_reference(asr, waveform)
    rng = np.random.default_rng(0)
    for sizes in ([CHUNK_SAMPLES] * 400, rng.integers(1, 3000, size=2000).tolist(), [len(waveform)]):
        _, final = feed_all(asr.stream(stable_partials=stable), waveform, sizes)
        assert ids(final) == expected


def test_partials_cover_every_complete_chunk_without_waiting(asr):
    """Default mode: after each 0.48-second chunk, the transcript covers all audio fed except the open chunk."""
    waveform = speech_like(int(45 * SAMPLE_RATE), seed=5)
    stream = asr.stream()
    fed = 0
    while fed + CHUNK_SAMPLES <= len(waveform):
        stream.feed(waveform[fed: fed + CHUNK_SAMPLES])
        fed += CHUNK_SAMPLES
        decoder = stream._ahead or stream._exact
        piece_start = fed - stream._length
        covered = piece_start + decoder.stream.reader.position * 640
        # The last chunk needs one more sample before it is complete.
        assert fed - covered <= CHUNK_SAMPLES, f"at {fed / SAMPLE_RATE:.2f} s the transcript lags {fed - covered} samples"


def test_partials_up_to_28_seconds_are_never_revised(asr):
    waveform = speech_like(int(27 * SAMPLE_RATE), seed=9)
    partials, final = feed_all(asr.stream(), waveform, [CHUNK_SAMPLES] * 100)
    for (_, before), (_, after) in zip(partials, partials[1:]):
        assert ids(after)[: len(ids(before))] == ids(before)
    assert ids(final)[: len(ids(partials[-1][1]))] == ids(partials[-1][1])


def test_stable_partials_only_grow(asr):
    waveform = speech_like(int(65 * SAMPLE_RATE), seed=4)
    partials, final = feed_all(asr.stream(stable_partials=True), waveform, [CHUNK_SAMPLES] * 200)
    texts = [text for _, text in partials] + [final]
    for before, after in zip(texts, texts[1:]):
        assert ids(after)[: len(ids(before))] == ids(before)


def test_stream_is_reusable_after_finish(asr):
    first, second = speech_like(50_000, 1), speech_like(90_000, 2)
    stream = asr.stream()
    stream.feed(first)
    stream.finish()
    stream.feed(second)
    assert ids(stream.finish()) == chunked_reference(asr, second)


def test_transcribe_accepts_paths_arrays_and_lists(asr, tmp_path):
    import soundfile as sf

    waveform = speech_like(3 * SAMPLE_RATE, seed=3)
    assert np.array_equal(to_mono_16k(np.stack([waveform, waveform], axis=1), SAMPLE_RATE), waveform)
    sf.write(tmp_path / "a.flac", waveform, SAMPLE_RATE)
    offline = [unit for piece in asr.decode_waveforms([waveform])[0] for unit in piece]
    assert ids(asr.transcribe(tmp_path / "a.flac")) == ids(asr.transcribe(str(tmp_path / "a.flac")))
    assert ids(asr.transcribe(waveform)) == offline
    assert [ids(text) for text in asr.transcribe([waveform, torch.from_numpy(waveform)])] == [offline, offline]


def test_load_audio_downmixes_and_resamples(tmp_path):
    import soundfile as sf

    seconds = 2.0
    t = np.arange(int(44100 * seconds)) / 44100
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "stereo.wav", np.stack([tone, tone], axis=1), 44100, subtype="PCM_16")
    loaded = load_audio(tmp_path / "stereo.wav")
    assert loaded.dtype == np.float32 and loaded.ndim == 1
    assert abs(len(loaded) - seconds * SAMPLE_RATE) <= 1
    spectrum = np.abs(np.fft.rfft(loaded))
    assert abs(np.argmax(spectrum) * SAMPLE_RATE / len(loaded) - 440) < 2


def test_int16_samples_are_scaled():
    assert np.allclose(to_mono_16k(np.array([0, 16384, -32767], dtype=np.int16), SAMPLE_RATE), [0, 0.5, -1], atol=1e-4)


@pytest.fixture
def unit_model(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    text = tmp_path / "text.txt"
    text.write_text("\n".join(["xin chào các bạn", "hôm nay trời đẹp", "chúng ta cùng học"] * 50))
    spm.SentencePieceTrainer.train(input=str(text), model_prefix=str(tmp_path / "units"), vocab_size=40,
                                   model_type="unigram", pad_id=0, pad_piece="<blank>", unk_id=1, bos_id=-1,
                                   eos_id=-1, character_coverage=1.0, hard_vocab_limit=False)
    return tmp_path / "units.model"


def write_model_dir(directory, model, units_file, state):
    config = {"model_type": "eliana-asr", "sample_rate": SAMPLE_RATE, "chunk_frames": 12, "max_seconds": 28.0,
              "model": dataclasses.asdict(model.config),
              "encoder": {"id": "google/embeddinggemma-2", "revision": "unused", "bundled": True,
                          "audio_config": audio_config_dict(model.encoder.tower.config)}}
    save_model_dir(directory, config, state, units_file)


def test_model_directory_round_trip(tmp_path, unit_model):
    import sentencepiece

    vocab = sentencepiece.SentencePieceProcessor(model_file=str(unit_model)).get_piece_size()
    torch.manual_seed(0)
    model = ElianaCTC(ModelConfig(vocab_size=vocab, reader_dim=48, reader_layers=2, reader_heads=4,
                                  reader_ffn_dim=96), build_audio_tower(TINY_AUDIO)).eval()
    state = model.state_dict()
    # Frozen encoder tensors may be stored in bfloat16; loading must bring them back to float32.
    state = {key: tensor.to(torch.bfloat16) if key.startswith("encoder.tower.layers.0.") else tensor
             for key, tensor in state.items()}
    write_model_dir(tmp_path / "model", model, unit_model, state)
    assert json.loads((tmp_path / "model" / "config.json").read_text())["format_version"] == 1
    loaded = ElianaASR.from_pretrained(tmp_path / "model")
    for key, tensor in loaded.model.state_dict().items():
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, state[key].float()), key
    assert isinstance(loaded.transcribe(speech_like(20_000, 0)), str)

    with pytest.raises(ValueError, match="do not match"):
        write_model_dir(tmp_path / "broken", model, unit_model, {k: v for k, v in state.items() if k != "head.bias"})
        load_model_dir(tmp_path / "broken")


def _threads_seen_by_the_stream(monkeypatch) -> list[int]:
    from eliana_asr import incremental
    seen, push = [], incremental.ModelStream.push

    def recording_push(self, samples, final=False):
        seen.append(torch.get_num_threads())
        return push(self, samples, final)

    monkeypatch.setattr(incremental.ModelStream, "push", recording_push)
    return seen


def test_cpu_threads_are_limited_per_call_and_restored(monkeypatch):
    before = torch.get_num_threads()
    torch.set_num_threads(6)
    try:
        asr = ElianaASR(tiny_network(), IdUnits())
        seen = _threads_seen_by_the_stream(monkeypatch)
        stream = asr.stream()
        stream.feed(speech_like(2 * CHUNK_SAMPLES, seed=3))
        stream.finish()
        assert seen and set(seen) == {2}          # streaming uses few threads
        assert torch.get_num_threads() == 6       # the caller's setting is back
        asr.transcribe(speech_like(SAMPLE_RATE, seed=4))
        assert torch.get_num_threads() == 6
    finally:
        torch.set_num_threads(before)


def test_num_threads_overrides_and_zero_leaves_torch_alone(monkeypatch):
    before = torch.get_num_threads()
    torch.set_num_threads(6)
    try:
        seen = _threads_seen_by_the_stream(monkeypatch)
        stream = ElianaASR(tiny_network(), IdUnits(), num_threads=3).stream()
        stream.feed(speech_like(CHUNK_SAMPLES + 1, seed=5))
        stream = ElianaASR(tiny_network(), IdUnits(), num_threads=0).stream()
        stream.feed(speech_like(CHUNK_SAMPLES + 1, seed=5))
        stream = ElianaASR(tiny_network(), IdUnits()).stream(num_threads=1)
        stream.feed(speech_like(CHUNK_SAMPLES + 1, seed=5))
        assert seen == [3, 6, 1]
        assert torch.get_num_threads() == 6
    finally:
        torch.set_num_threads(before)


# --- Endpointing -------------------------------------------------------------------------------
# A stand-in for the network makes pauses exact: a 40 ms frame is unit 5 when its audio is loud (above
# 0.08) and blank otherwise, so a quieter but audible stretch ("m" below) is a run of blanks during speech, and, like the real model, the frames of a 0.48-second chunk come out once one
# sample past the chunk has arrived (all remaining frames at the end of the utterance).

SPEECH_UNIT = 5


class FakeModelStream:
    def __init__(self, model, chunk_frames):
        self.chunk = chunk_frames * 640
        self.samples = np.zeros(0, np.float32)
        self.emitted = 0

    def push(self, samples, final=False):
        self.samples = np.concatenate([self.samples, samples.numpy().astype(np.float32)])
        end = len(self.samples) if final else (len(self.samples) - 1) // self.chunk * self.chunk
        frames = []
        for start in range(self.emitted, end, 640):
            loud = np.abs(self.samples[start: start + 640]).max(initial=0.0) > 0.08
            frames.append(SPEECH_UNIT if loud else 0)
        self.emitted = max(self.emitted, end)
        logits = torch.full((len(frames), 8), -10.0)
        logits[torch.arange(len(frames)), torch.tensor(frames, dtype=torch.long)] = 10.0
        return logits


@pytest.fixture
def fake_asr(monkeypatch):
    import eliana_asr.api as api
    monkeypatch.setattr(api, "ModelStream", FakeModelStream)
    return ElianaASR(tiny_network(), IdUnits())


def speech_and_pauses(*parts):
    """("s", seconds) of speech, ("m", seconds) of audible sound the model outputs as blanks, ("p", seconds) of silence."""
    chunks = []
    for kind, seconds in parts:
        n = int(seconds * SAMPLE_RATE)
        chunks.append(np.full(n, {"s": 0.1, "m": 0.05, "p": 0.0}[kind], np.float32))
    return np.concatenate(chunks)


def run_endpoint(asr, waveform, sizes, **config):
    from eliana_asr import EndpointConfig
    stream = asr.stream(endpoint=EndpointConfig(**config) if config else True)
    events, start = [], 0
    for size in sizes:
        if start >= len(waveform):
            break
        stream.feed(waveform[start: start + size])
        start += size
        if stream.is_endpoint:
            events.append((start, stream.committed))
    committed = stream.committed
    return committed, events, stream.finish()


def test_pause_after_words_ends_the_sentence(fake_asr):
    waveform = speech_and_pauses(("s", 2.0), ("p", 2.0), ("s", 1.5), ("p", 0.5))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100)
    assert committed == ("5",) and len(events) == 1
    # Rule 2: 1.2 s of silence, decided at the end of a chunk: within 1.2 to 1.68 s after the last word.
    assert 3.2 * SAMPLE_RATE <= events[0][0] <= 3.68 * SAMPLE_RATE + CHUNK_SAMPLES
    assert final == "5 5"


def test_short_pause_does_not_end_the_sentence(fake_asr):
    waveform = speech_and_pauses(("s", 2.0), ("p", 0.6), ("s", 1.5), ("p", 0.5))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100)
    assert committed == () and events == [] and final == "5 5"


def test_silence_without_words_is_dropped_without_an_empty_sentence(fake_asr):
    stream = fake_asr.stream(endpoint=True)
    stream.feed(np.zeros(10 * SAMPLE_RATE, np.float32))
    assert stream.committed == () and not stream.is_endpoint
    # Rule 1 restarted the sentence: at most 2.4 s of silence plus what it keeps is still held.
    assert stream._length <= int((2.4 + 0.48) * SAMPLE_RATE) + CHUNK_SAMPLES
    stream.feed(speech_and_pauses(("s", 1.0)))
    assert stream.finish() == "5"


@pytest.mark.parametrize("seconds", [0.04, 0.3])
def test_audio_after_the_decoded_frames_moves_to_the_next_sentence(fake_asr, seconds):
    # Speech ends at 0.96 s; the first chunk end with 1.2 s of silence is 2.4 s (1.44 s of silence).
    # The next word starts just after it, in audio the model has received but not decoded yet: it
    # must not be lost.
    pause = 1.44 + seconds
    waveform = speech_and_pauses(("s", 0.96), ("p", pause), ("s", 0.2), ("p", 1.0))
    committed, _, final = run_endpoint(fake_asr, waveform, [len(waveform)])
    assert final == "5 5" and committed == ("5",)


def test_endpoint_results_do_not_depend_on_how_audio_is_split(fake_asr):
    waveform = speech_and_pauses(("p", 3.0), ("s", 2.0), ("p", 1.4), ("s", 0.3), ("p", 0.7), ("s", 1.0),
                                 ("p", 5.0), ("s", 31.0), ("p", 2.0), ("s", 0.5))
    rng = np.random.default_rng(3)
    results = {run_endpoint(fake_asr, waveform, sizes)[0::2]
               for sizes in ([CHUNK_SAMPLES] * 400, rng.integers(1, 3000, size=4000).tolist(), [len(waveform)],
                             [100] * 20_000)}
    assert len(results) == 1


def test_long_speech_without_pause_falls_back_to_the_28_second_cut(fake_asr):
    waveform = speech_and_pauses(("s", 40.0))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 200)
    assert committed == ("5",) and len(events) == 1 and final == "5 5"


def test_committed_sentences_never_change(fake_asr):
    waveform = speech_and_pauses(*[part for _ in range(4) for part in (("s", 1.0), ("p", 2.0))])
    stream = fake_asr.stream(endpoint=True)
    seen = ()
    for start in range(0, len(waveform), CHUNK_SAMPLES):
        stream.feed(waveform[start: start + CHUNK_SAMPLES])
        assert stream.committed[: len(seen)] == seen
        seen = stream.committed
        assert stream.text == " ".join([*seen, stream.partial]).strip()
    assert len(seen) == 4


def test_rules_can_be_disabled_and_reset_drops_everything(fake_asr):
    waveform = speech_and_pauses(("s", 1.0), ("p", 3.0), ("s", 1.0))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100,
                                            rule2_min_trailing_silence=None)
    assert committed == () and events == [] and final == "5 5"
    stream = fake_asr.stream(endpoint=True)
    stream.feed(waveform)
    stream.reset()
    assert stream.text == "" and stream.committed == () and stream.finish() == ""


@pytest.mark.parametrize("seconds", [7.3, 41.0])
def test_endpoint_on_the_real_network_is_independent_of_feed_sizes(asr, seconds):
    waveform = np.concatenate([speech_like(int(seconds * SAMPLE_RATE), seed=7), np.zeros(SAMPLE_RATE * 3, np.float32),
                               speech_like(SAMPLE_RATE * 2, seed=8)])
    rng = np.random.default_rng(1)
    results = {run_endpoint(asr, waveform, sizes, rule1_min_trailing_silence=0.96, rule2_min_trailing_silence=0.48)[0::2]
               for sizes in ([CHUNK_SAMPLES] * 400, rng.integers(1, 5000, size=2000).tolist(), [len(waveform)])}
    assert len(results) == 1


def test_endpoint_off_is_unchanged(asr):
    waveform = speech_like(int(30 * SAMPLE_RATE), seed=11)
    stream = asr.stream()
    for start in range(0, len(waveform), CHUNK_SAMPLES):
        stream.feed(waveform[start: start + CHUNK_SAMPLES])
        assert not stream.is_endpoint
    assert ids(stream.finish()) == chunked_reference(asr, waveform)


def test_blanks_while_the_speaker_is_still_audible_do_not_end_the_sentence(fake_asr):
    # 2 s of blanks, but only 6 dB below the speech: still talking, not a pause.
    waveform = speech_and_pauses(("s", 3.0), ("m", 2.0), ("s", 1.0), ("p", 0.5))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100)
    assert committed == () and events == [] and final == "5 5"
    # Without the loudness check the blanks alone end the sentence.
    committed, events, _ = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100, rule2_quiet_db=None)
    assert committed == ("5",) and len(events) == 1


def test_a_word_ending_just_after_its_output_does_not_block_the_pause(fake_asr):
    # The model outputs the last word before its sound ends: 0.5 s of audible blanks, then silence.
    waveform = speech_and_pauses(("s", 2.0), ("m", 0.5), ("p", 2.0), ("s", 1.0), ("p", 0.5))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100)
    assert committed == ("5",) and len(events) == 1 and final == "5 5"


def test_a_short_sentence_after_a_long_wait_still_ends(fake_asr):
    # Silence dropped while waiting must not make the speaker's level look like the room's.
    waveform = speech_and_pauses(("p", 12.0), ("s", 1.5), ("p", 2.0), ("s", 1.0), ("p", 0.5))
    committed, events, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100)
    assert committed == ("5",) and len(events) == 1 and final == "5 5"


def test_zero_pause_threshold_does_not_break_the_loudness_check(fake_asr):
    waveform = speech_and_pauses(("s", 1.0), ("p", 1.0), ("s", 1.0))
    committed, _, final = run_endpoint(fake_asr, waveform, [CHUNK_SAMPLES] * 100, rule2_min_trailing_silence=0.0)
    # Every chunk end then ends a sentence; the check must not fail on an empty pause (no NaN).
    assert len(committed) >= 2 and set(final.split()) == {"5"}


@pytest.mark.parametrize("frames", [1, 7, 40])
def test_depthwise_sum_matches_the_grouped_conv(frames):
    from eliana_asr.model import CausalConvModule
    torch.manual_seed(0)
    block = CausalConvModule(dim=24, kernel=15).eval()
    padded = torch.randn(2, frames + 14, 24)
    reference = block.depthwise(padded.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(block._depthwise(padded), reference, rtol=1e-5, atol=1e-6)
