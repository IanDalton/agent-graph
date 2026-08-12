"""Heuristic model-capability detection for the Model Manager UI.

A dependency-free leaf (like :mod:`backend.model_selection`): given a model's name (``repo_id`` /
GGUF filename) and, when available, its HuggingFace ``tags``/``pipeline_tag``, guess which
capabilities it exposes — **vision** (image input), **reasoning** (thinking), **audio**, and
**tools** (function calling) — so the UI can show LM-Studio-style capability icons on each card.

GGUF files carry no reliable capability metadata, so detection is **heuristic** (name + HF tags) and
deliberately best-effort: an over/under-guess only affects which little icon is drawn, never any
behaviour. Each capability can be force-set per model label via a comma-separated env override
(``VISION_MODELS`` — reused from :mod:`backend.model_selection` — plus ``REASONING_MODELS``,
``AUDIO_MODELS``, ``TOOLS_MODELS``), the escape hatch for a name the keyword table misses.
"""

from __future__ import annotations

import os
import re
from typing import Iterable

# Capability -> substrings that, found in a normalized model name, imply the capability. The name is
# normalized (lower-cased, runs of ``-_.`` and whitespace collapsed to a single space) before
# matching, so ``Qwen2.5-VL`` / ``qwen2_5_vl`` both hit "qwen2 5 vl" and the bare " vl ".
_NAME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "vision": (
        " vl ", " vl-", "-vl ", "vision", "llava", "pixtral", "internvl", "minicpm v",
        "moondream", "smolvlm", "qwen2 vl", "qwen2 5 vl", "llama 3 2 11b", "llama 3 2 90b",
        "gemma 3", "phi 3 vision", "phi 3 5 vision", "phi 4 multimodal", "cogvlm", "idefics",
        "molmo", "aya vision", "kimi vl",
    ),
    "reasoning": (
        " r1", "r1 ", "deepseek r1", "qwq", "qwen3", "thinking", "reasoning", "magistral",
        "marco o1", "openthinker", "deepseek v3 1", "phi 4 reasoning", "skywork o1", "exaone deep",
        "deephermes", "reka flash 3",
    ),
    "audio": (
        "audio", "omni", "voxtral", "ultravox", "qwen2 audio", "qwen2 5 omni", "whisper",
    ),
    "tools": (
        "instruct", "hermes", "functionary", "firefunction", "command r", "qwen2 5", "qwen3",
        "llama 3", "mistral", "ministral", "nemo", "tool", "watt",
    ),
}

# Capability -> HuggingFace pipeline_tag / tag values that imply it.
_TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "vision": ("image-text-to-text", "image-to-text", "visual-question-answering", "multimodal", "vision"),
    "reasoning": ("reasoning",),
    "audio": ("automatic-speech-recognition", "audio-text-to-text", "any-to-any", "audio"),
    "tools": ("function-calling", "tool-use"),
}

_ENV_VAR = {
    "vision": "VISION_MODELS",
    "reasoning": "REASONING_MODELS",
    "audio": "AUDIO_MODELS",
    "tools": "TOOLS_MODELS",
}

CAPABILITIES = ("vision", "reasoning", "audio", "tools")

_NORMALIZE_RE = re.compile(r"[-_.\s]+")


def _normalize(text: str) -> str:
    """Lower-case and collapse ``-_.``/whitespace runs to single spaces, with sentinel edge spaces.

    The leading/trailing spaces let a keyword like ``" r1"`` match a name that *ends* in ``r1``.
    """
    return f" {_NORMALIZE_RE.sub(' ', (text or '').lower()).strip()} "


def env_labels(capability: str) -> set[str]:
    """The model labels force-granted ``capability`` via its comma-separated env override.

    The single owner of the ``VISION_MODELS``/``REASONING_MODELS``/``AUDIO_MODELS``/``TOOLS_MODELS``
    parse — :func:`backend.model_selection.is_vision_capable` reuses it for the vision override.
    """
    raw = os.getenv(_ENV_VAR[capability], "")
    return {m.strip() for m in raw.split(",") if m.strip()}


def _tag_set(tags: Iterable[str] | None, pipeline_tag: str | None) -> set[str]:
    out = {str(t).strip().lower() for t in (tags or []) if str(t).strip()}
    if pipeline_tag:
        out.add(str(pipeline_tag).strip().lower())
    return out


def derive(
    name: str,
    *,
    tags: Iterable[str] | None = None,
    pipeline_tag: str | None = None,
) -> dict[str, bool]:
    """Best-effort capability flags for a model from its ``name`` + optional HF ``tags``/``pipeline_tag``.

    ``name`` should carry the most identifying text available — typically the ``repo_id`` and/or GGUF
    filename joined. Returns ``{vision, reasoning, audio, tools}`` (all ``bool``); never raises.
    """
    normalized = _normalize(name)
    tag_values = _tag_set(tags, pipeline_tag)
    label = (name or "").strip()
    result: dict[str, bool] = {}
    for cap in CAPABILITIES:
        env = env_labels(cap)
        hit = (
            label in env
            or any(kw in normalized for kw in _NAME_KEYWORDS[cap])
            or any(any(want in tv for tv in tag_values) for want in _TAG_KEYWORDS[cap])
        )
        result[cap] = bool(hit)
    return result


__all__ = ["derive", "env_labels", "CAPABILITIES"]
