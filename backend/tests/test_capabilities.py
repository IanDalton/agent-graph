"""Unit tests for the heuristic model-capability deriver (pure; no DB/network)."""

from __future__ import annotations

import pytest

from backend.models import capabilities


def _on(name: str, **kw) -> set[str]:
    """The set of capabilities flagged True for a model name (+ optional tags/pipeline_tag)."""
    return {c for c, v in capabilities.derive(name, **kw).items() if v}


def test_keys_are_always_present() -> None:
    caps = capabilities.derive("anything")
    assert set(caps) == set(capabilities.CAPABILITIES)
    assert all(isinstance(v, bool) for v in caps.values())


def test_vision_from_name() -> None:
    assert "vision" in _on("Qwen2.5-VL-7B-Instruct")
    assert "vision" in _on("llava-v1.6-mistral-7b")
    assert "vision" in _on("mistralai/Pixtral-12B")


def test_reasoning_from_name() -> None:
    assert "reasoning" in _on("DeepSeek-R1-Distill-Qwen-7B")
    assert "reasoning" in _on("Qwen/QwQ-32B")
    assert "reasoning" in _on("Qwen3-8B")


def test_audio_from_name() -> None:
    assert "audio" in _on("Qwen2-Audio-7B-Instruct")
    assert "audio" in _on("mistralai/Voxtral-Mini-3B")
    assert "audio" in _on("Qwen2.5-Omni-7B")


def test_tools_from_instruct() -> None:
    assert "tools" in _on("Meta-Llama-3.1-8B-Instruct")


def test_plain_base_model_has_no_flags() -> None:
    # A bare base model with no telltale markers should flag nothing.
    assert _on("gpt2") == set()
    assert _on("microsoft/phi-2") == set()


def test_capabilities_combine() -> None:
    # A multimodal omni model that also reasons + does tools should light up several.
    flags = _on("Qwen2.5-Omni-7B-Instruct")
    assert {"audio", "tools"} <= flags


def test_tags_drive_vision_when_name_is_opaque() -> None:
    assert "vision" in _on("acme/mystery-model", pipeline_tag="image-text-to-text")
    assert "vision" in _on("acme/mystery-model", tags=["multimodal", "conversational"])


def test_underscore_and_dot_normalization() -> None:
    assert "vision" in _on("qwen2_5_vl_7b")
    assert "vision" in _on("Qwen2.5.VL.7B")


def test_env_override_forces_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REASONING_MODELS", "acme/opaque-name")
    assert "reasoning" in _on("acme/opaque-name")
    # An unrelated name is unaffected by the override.
    assert "reasoning" not in _on("acme/other-name")


def test_never_raises_on_blank() -> None:
    assert capabilities.derive("") == {c: False for c in capabilities.CAPABILITIES}
    assert capabilities.derive("", tags=None, pipeline_tag=None)["vision"] is False
