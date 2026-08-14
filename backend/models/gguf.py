"""Read a downloaded GGUF's own header metadata (stdlib only, tolerant).

The recommender needs a model's architecture facts — layer/head counts and above all its **maximum
context** — to size the KV cache and bound the advanced panel's context slider. Those normally come
from the source repo's ``config.json``, but a GGUF-only HuggingFace repo (``unsloth/…-GGUF`` and
friends) has no ``config.json`` to fetch, so the recommender fell back to a parameter-count bracket
and capped the slider at a guessed 32768 regardless of what the model actually supports.

Every GGUF states these facts in its own header, and for a *downloaded* model that file is right
there on disk — a more authoritative source than the remote config, since it describes the exact
file llama-server will load. :func:`read_config` returns them in ``config.json`` shape so
:func:`backend.models.recommend.recommend` consumes them through its existing ``config`` path.

**Tolerant** like the rest of the model services: a missing/short/corrupt file (an in-flight
download, say) yields ``{}``/``None`` rather than raising, and the caller falls back to the
heuristics it used before.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path
from typing import Any, BinaryIO

logger = logging.getLogger("agent_graph.gguf")

_MAGIC = b"GGUF"

# GGUF scalar value type → struct format. Types 8 (string) and 9 (array) are handled separately.
_SCALARS: dict[int, str] = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_SCALAR_SIZES: dict[int, int] = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}

# Sanity caps so a corrupt length field can't make us allocate/seek absurdly. Header metadata is
# kilobytes; the tokenizer arrays we skip past are the only large part.
_MAX_KV_PAIRS = 4096
_MAX_STRING_BYTES = 1 << 20
_MAX_ARRAY_ITEMS = 1 << 22
_MAX_HEADER_BYTES = 64 * 1024 * 1024


def _read(f: BinaryIO, count: int) -> bytes:
    """Read exactly ``count`` bytes or raise ``ValueError`` (a truncated header)."""
    data = f.read(count)
    if len(data) != count:
        raise ValueError("truncated GGUF header")
    return data


def _read_u32(f: BinaryIO) -> int:
    return int(struct.unpack("<I", _read(f, 4))[0])


def _read_u64(f: BinaryIO) -> int:
    return int(struct.unpack("<Q", _read(f, 8))[0])


def _read_string(f: BinaryIO) -> str:
    length = _read_u64(f)
    if length > _MAX_STRING_BYTES:
        raise ValueError("implausible GGUF string length")
    return _read(f, length).decode("utf-8", "replace")


def _skip_value(f: BinaryIO, value_type: int) -> None:
    """Advance past one value without materializing it (used for arrays we don't need)."""
    if value_type == 8:
        _read_string(f)
    elif value_type == 9:
        _read_array(f)
    elif value_type in _SCALAR_SIZES:
        _read(f, _SCALAR_SIZES[value_type])
    else:
        raise ValueError(f"unknown GGUF value type {value_type}")


def _read_array(f: BinaryIO) -> None:
    """Skip an array value. Arrays are vocab/merge tables — never the arch facts we're after."""
    item_type = _read_u32(f)
    count = _read_u64(f)
    if count > _MAX_ARRAY_ITEMS:
        raise ValueError("implausible GGUF array length")
    if item_type in _SCALAR_SIZES:  # fixed stride — one seek instead of `count` reads.
        f.seek(_SCALAR_SIZES[item_type] * count, 1)
        return
    for _ in range(count):
        _skip_value(f, item_type)


def _read_value(f: BinaryIO, value_type: int) -> Any:
    """One header value: scalars and strings are returned, arrays are skipped (``None``)."""
    if value_type == 8:
        return _read_string(f)
    if value_type == 9:
        _read_array(f)
        return None
    if value_type in _SCALARS:
        return struct.unpack(_SCALARS[value_type], _read(f, _SCALAR_SIZES[value_type]))[0]
    raise ValueError(f"unknown GGUF value type {value_type}")


def read_metadata(path: Path | str) -> dict[str, Any]:
    """The GGUF header's key/value metadata (arrays skipped). ``{}`` if unreadable or not a GGUF.

    Whatever was parsed before a truncation/corruption is kept — a partially written file still
    yields the keys that made it to disk.
    """
    out: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != _MAGIC:
                return out
            _version = _read_u32(f)
            _tensor_count = _read_u64(f)
            kv_count = _read_u64(f)
            if kv_count > _MAX_KV_PAIRS:
                raise ValueError("implausible GGUF kv count")
            for _ in range(kv_count):
                key = _read_string(f)
                value = _read_value(f, _read_u32(f))
                if value is not None:
                    out[key] = value
                if f.tell() > _MAX_HEADER_BYTES:
                    break
    except (OSError, ValueError, struct.error) as exc:
        logger.debug("could not read GGUF metadata from %s: %s", path, exc)
    return out


def _positive_int(value: Any) -> int:
    """``value`` as a positive int, or 0 — GGUF counts are unsigned but a corrupt file may lie."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value) if value > 0 else 0


def config_from_metadata(meta: dict[str, Any]) -> dict[str, Any] | None:
    """Map GGUF header keys to the ``config.json`` field names :mod:`recommend` already understands.

    ``None`` when the header carries no architecture or no context length — nothing better than the
    existing heuristics, so the caller should keep them.
    """
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None

    def field(suffix: str) -> int:
        return _positive_int(meta.get(f"{arch}.{suffix}"))

    max_ctx = field("context_length")
    if not max_ctx:
        return None

    hidden = field("embedding_length")
    n_heads = field("attention.head_count")
    n_kv_heads = field("attention.head_count_kv") or n_heads
    n_layers = field("block_count")
    # Prefer the header's own KV head dim; GQA models where hidden // n_heads is wrong state it.
    head_dim = field("attention.key_length") or (hidden // n_heads if hidden and n_heads else 0)

    config: dict[str, Any] = {"max_position_embeddings": max_ctx}
    for name, value in (
        ("hidden_size", hidden),
        ("num_attention_heads", n_heads),
        ("num_key_value_heads", n_kv_heads),
        ("num_hidden_layers", n_layers),
        ("head_dim", head_dim),
    ):
        if value:
            config[name] = value
    return config


def read_config(path: Path | str) -> dict[str, Any] | None:
    """A ``config.json``-shaped dict read from a local GGUF's header, or ``None`` if unavailable."""
    return config_from_metadata(read_metadata(path))


__all__ = ["read_metadata", "config_from_metadata", "read_config"]
