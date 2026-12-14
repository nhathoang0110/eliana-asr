"""CTC output units (SentencePiece unigram pieces, blank at index 0) and greedy CTC decoding."""

from __future__ import annotations

from pathlib import Path

import sentencepiece as spm
import torch

BLANK_ID = 0
UNKNOWN_ID = 1


class Units:
    def __init__(self, model_file: Path | str):
        self._processor = spm.SentencePieceProcessor(model_file=str(model_file))
        if self._processor.pad_id() != BLANK_ID or self._processor.unk_id() != UNKNOWN_ID:
            raise ValueError(f"{model_file}: the unit model must have blank at index 0 and unknown at index 1")

    @property
    def vocab_size(self) -> int:
        return self._processor.get_piece_size()

    def decode(self, ids: list[int]) -> str:
        return self._processor.decode([unit for unit in ids if unit != BLANK_ID])


def penalize_blank(logits: torch.Tensor, blank_penalty: float) -> torch.Tensor:
    """Subtract `blank_penalty` from the blank logit (in float32) before the argmax; 0 returns the logits as is."""
    if not blank_penalty:
        return logits
    logits = logits.float().clone()
    logits[..., BLANK_ID] -= blank_penalty
    return logits


def greedy_ctc(logits: torch.Tensor, lengths: torch.Tensor, blank_penalty: float = 0.0) -> list[list[int]]:
    """Logits (batch, frames, units) and valid frame counts -> unit ids of each utterance.

    Takes the best unit of each frame, merges repeats and drops blanks. `blank_penalty` is a fixed
    decoding parameter of the model (still greedy, no language model).
    """
    best = penalize_blank(logits, blank_penalty).argmax(dim=-1)
    results = []
    for row, length in zip(best, lengths.tolist()):
        frames = row[:length]
        if length == 0:
            results.append([])
            continue
        keep = torch.ones(length, dtype=torch.bool, device=frames.device)
        keep[1:] = frames[1:] != frames[:-1]
        keep &= frames != BLANK_ID
        results.append(frames[keep].tolist())
    return results


def collapse(best: list[int], previous: int) -> tuple[list[int], int]:
    """Greedy CTC on a run of best-unit ids that follows a frame whose best unit was `previous`."""
    units = []
    for unit in best:
        if unit != previous and unit != BLANK_ID:
            units.append(unit)
        previous = unit
    return units, previous
