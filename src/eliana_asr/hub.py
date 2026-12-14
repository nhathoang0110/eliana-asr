"""Model directory layout: config.json, model.safetensors and units.model.

`model.safetensors` either holds every tensor of the network ("bundled") or only the tensors
that differ from google/embeddinggemma-2; in the second case the frozen encoder tensors are read
from that repository at the pinned revision. `config.json` may carry `blank_penalty`, the fixed
blank penalty the model decodes with (absent means 0).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .decoding import Units
from .model import ENCODER_ID, ElianaCTC, ModelConfig, build_audio_tower

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
UNITS_FILE = "units.model"
FORMAT_VERSION = 1
_TOWER_PREFIX = "audio_tower."
_TOWER_SKIP = "audio_tower.output_proj."
_MODEL_TOWER_PREFIX = "encoder.tower."


def resolve(name_or_path: str | Path, revision: str | None = None, cache_dir: str | Path | None = None,
            token: str | bool | None = None) -> Path:
    """A local model directory as is, or a Hugging Face repo id downloaded to the local cache."""
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(name_or_path), revision=revision, cache_dir=cache_dir, token=token,
                                  allow_patterns=[CONFIG_FILE, WEIGHTS_FILE, UNITS_FILE]))


def google_encoder_state(encoder: dict, cache_dir: str | Path | None = None,
                         token: str | bool | None = None) -> dict[str, torch.Tensor]:
    """Audio tower tensors of google/embeddinggemma-2 at the pinned revision, named as in `ElianaCTC`."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    file = hf_hub_download(encoder.get("id", ENCODER_ID), WEIGHTS_FILE, revision=encoder["revision"],
                           cache_dir=cache_dir, token=token)
    state = {}
    with safe_open(file, framework="pt") as handle:
        for key in handle.keys():
            if key.startswith(_TOWER_PREFIX) and not key.startswith(_TOWER_SKIP):
                state[_MODEL_TOWER_PREFIX + key[len(_TOWER_PREFIX):]] = handle.get_tensor(key)
    return state


def load_model_dir(directory: Path, cache_dir: str | Path | None = None,
                   token: str | bool | None = None) -> tuple[ElianaCTC, Units, dict]:
    """Build the network on CPU in float32 from a model directory; returns (model, units, config)."""
    from safetensors.torch import load_file

    config = json.loads((directory / CONFIG_FILE).read_text())
    if config.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{directory}: unsupported model format {config.get('format_version')}")
    encoder = config["encoder"]
    model = ElianaCTC(ModelConfig.from_dict(config["model"]), build_audio_tower(encoder["audio_config"]))
    state = load_file(str(directory / WEIGHTS_FILE))
    if not encoder["bundled"]:
        state = {**google_encoder_state(encoder, cache_dir, token), **state}
    expected = model.state_dict()
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"{directory}: weights do not match the network: missing {missing[:3]}, unexpected {unexpected[:3]}")
    # Frozen encoder tensors may be stored in bfloat16 (their original precision); the network runs in float32.
    model.load_state_dict({key: tensor.to(expected[key].dtype) for key, tensor in state.items()})
    units = Units(directory / UNITS_FILE)
    if units.vocab_size != model.config.vocab_size:
        raise ValueError(f"{directory}: {units.vocab_size} units but the CTC head has {model.config.vocab_size} outputs")
    return model.eval(), units, config


def save_model_dir(out_dir: Path, config: dict, state: dict[str, torch.Tensor], units_file: Path) -> None:
    """Write a model directory. `config` must carry the fields `load_model_dir` reads."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CONFIG_FILE).write_text(json.dumps({"format_version": FORMAT_VERSION, **config}, indent=2,
                                                  ensure_ascii=False) + "\n")
    save_file({key: tensor.contiguous() for key, tensor in state.items()}, str(out_dir / WEIGHTS_FILE),
              metadata={"format": "pt"})
    shutil.copyfile(units_file, out_dir / UNITS_FILE)
