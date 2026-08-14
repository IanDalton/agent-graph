"""Tests for the GGUF header reader (local model metadata, no network)."""

from __future__ import annotations

import struct
from pathlib import Path

from backend.models import gguf


def _kv_string(key: str, value: str) -> bytes:
    raw = value.encode("utf-8")
    return _key(key) + struct.pack("<I", 8) + struct.pack("<Q", len(raw)) + raw


def _kv_u32(key: str, value: int) -> bytes:
    return _key(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_string_array(key: str, values: list[str]) -> bytes:
    out = _key(key) + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(values))
    for v in values:
        raw = v.encode("utf-8")
        out += struct.pack("<Q", len(raw)) + raw
    return out


def _key(key: str) -> bytes:
    raw = key.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, pairs: list[bytes], *, magic: bytes = b"GGUF", version: int = 3) -> Path:
    """Write a minimal but well-formed GGUF header holding ``pairs`` (no tensor data)."""
    body = b"".join(pairs)
    path.write_bytes(
        magic + struct.pack("<I", version) + struct.pack("<Q", 0) + struct.pack("<Q", len(pairs)) + body
    )
    return path


def test_read_metadata_returns_header_key_values(tmp_path) -> None:
    path = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "muse-glimmer"),
            _kv_string("general.name", "Muse-Glimmer-30B"),
            _kv_u32("muse-glimmer.context_length", 131072),
        ],
    )
    meta = gguf.read_metadata(path)
    assert meta["general.architecture"] == "muse-glimmer"
    assert meta["general.name"] == "Muse-Glimmer-30B"
    assert meta["muse-glimmer.context_length"] == 131072


def test_read_config_maps_arch_params_to_config_json_shape(tmp_path) -> None:
    path = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "muse-glimmer"),
            _kv_u32("muse-glimmer.context_length", 131072),
            _kv_u32("muse-glimmer.block_count", 64),
            _kv_u32("muse-glimmer.embedding_length", 5120),
            _kv_u32("muse-glimmer.attention.head_count", 40),
            _kv_u32("muse-glimmer.attention.head_count_kv", 8),
        ],
    )
    config = gguf.read_config(path)
    assert config is not None
    assert config["max_position_embeddings"] == 131072
    assert config["num_hidden_layers"] == 64
    assert config["num_attention_heads"] == 40
    assert config["num_key_value_heads"] == 8
    assert config["hidden_size"] == 5120


def test_read_config_prefers_explicit_key_length_as_head_dim(tmp_path) -> None:
    # When the header states the KV head dim, it wins over hidden_size // n_heads.
    path = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "llama"),
            _kv_u32("llama.context_length", 4096),
            _kv_u32("llama.block_count", 32),
            _kv_u32("llama.embedding_length", 4096),
            _kv_u32("llama.attention.head_count", 32),
            _kv_u32("llama.attention.head_count_kv", 8),
            _kv_u32("llama.attention.key_length", 256),
        ],
    )
    assert gguf.read_config(path)["head_dim"] == 256


def test_read_metadata_skips_arrays_and_still_finds_later_keys(tmp_path) -> None:
    # Real GGUFs carry huge tokenizer arrays; keys after them must still be reachable.
    path = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "llama"),
            _kv_string_array("tokenizer.ggml.tokens", ["a", "bb", "ccc"]),
            _kv_u32("llama.context_length", 8192),
        ],
    )
    assert gguf.read_metadata(path)["llama.context_length"] == 8192


def test_read_config_without_context_length_returns_none(tmp_path) -> None:
    # No usable context ceiling → nothing worth overriding the heuristics with.
    path = write_gguf(tmp_path / "m.gguf", [_kv_string("general.architecture", "llama")])
    assert gguf.read_config(path) is None


def test_non_gguf_file_is_tolerated(tmp_path) -> None:
    bad = tmp_path / "m.gguf"
    bad.write_bytes(b"not a gguf at all")
    assert gguf.read_metadata(bad) == {}
    assert gguf.read_config(bad) is None


def test_missing_file_is_tolerated(tmp_path) -> None:
    assert gguf.read_metadata(tmp_path / "nope.gguf") == {}
    assert gguf.read_config(tmp_path / "nope.gguf") is None


def test_truncated_header_is_tolerated(tmp_path) -> None:
    # Claims two KV pairs but the second is cut off mid-value (an in-flight download).
    path = tmp_path / "m.gguf"
    path.write_bytes(
        b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 2)
        + _kv_string("general.architecture", "llama")
        + _key("llama.context_length") + struct.pack("<I", 4) + b"\x01"
    )
    # What was parsed before the truncation is kept; the rest is dropped rather than raising.
    assert gguf.read_metadata(path)["general.architecture"] == "llama"
