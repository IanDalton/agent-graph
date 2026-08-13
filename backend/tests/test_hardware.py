"""Tests for hardware detection + the editable profile (no real GPU/subprocess needed)."""

from __future__ import annotations

import asyncio

from backend.models import hardware as hw


def test_detect_nvidia_absent(monkeypatch) -> None:
    async def boom(*_a, **_k):
        raise FileNotFoundError()

    monkeypatch.setattr("asyncio.create_subprocess_exec", boom)
    assert asyncio.run(hw.detect_nvidia()) == []


def test_detect_nvidia_parses(monkeypatch) -> None:
    class FakeProc:
        returncode = 0

        async def communicate(self):
            return (b"NVIDIA GeForce RTX 4090, 24564\nNVIDIA RTX A6000, 49140\n", b"")

    async def fake_exec(*_a, **_k):
        return FakeProc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    gpus = asyncio.run(hw.detect_nvidia())
    assert len(gpus) == 2
    assert gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert gpus[0].vram_mb == 24564
    assert gpus[1].vram_mb == 49140


def test_detect_nvidia_nonzero_exit(monkeypatch) -> None:
    class FakeProc:
        returncode = 1

        async def communicate(self):
            return (b"", b"no devices")

    async def fake_exec(*_a, **_k):
        return FakeProc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    assert asyncio.run(hw.detect_nvidia()) == []


def test_detect_system_smoke() -> None:
    ram_mb, threads = hw.detect_system()
    assert ram_mb >= 0
    assert threads >= 0


def test_profile_roundtrip(tmp_path) -> None:
    p = hw.HardwareProfile(
        gpus=[hw.GpuInfo("RTX 4090", 24564)],
        system_ram_mb=64000,
        cpu_threads=16,
        source="manual",
        updated_at="t",
    )
    path = tmp_path / "hw.json"
    hw.save_profile(path, p)
    loaded = hw.load_profile(path)
    assert loaded is not None
    assert loaded.vram_total_mb == 24564
    assert loaded.gpu_count == 1
    assert loaded.source == "manual"
    assert loaded.gpus[0].name == "RTX 4090"


def test_load_missing_profile(tmp_path) -> None:
    assert hw.load_profile(tmp_path / "missing.json") is None


def test_to_dict_includes_derived() -> None:
    p = hw.HardwareProfile(gpus=[hw.GpuInfo("g", 8000), hw.GpuInfo("g", 8000)], source="manual")
    d = p.to_dict()
    assert d["gpu_count"] == 2
    assert d["vram_total_mb"] == 16000


# --------------------------------------------------------------------- _load_hardware fallback

def _profile(gpus=None, source="default"):
    return hw.HardwareProfile(
        gpus=gpus or [], system_ram_mb=1024, cpu_threads=4, source=source, updated_at=hw.iso_now()
    )


def test_load_hardware_uses_docker_fallback_and_persists(tmp_path, monkeypatch) -> None:
    """No saved profile + no local nvidia-smi -> docker-exec fallback fills GPUs and persists."""
    from backend import api

    path = tmp_path / "hardware.json"
    monkeypatch.setattr("backend.models.library.hardware_path", lambda: path)

    async def no_local():
        return _profile()  # auto_profile found nothing locally

    async def via_docker(container=None):
        return [hw.GpuInfo(name="NVIDIA GeForce RTX 3090", vram_mb=24576)]

    monkeypatch.setattr("backend.models.hardware.auto_profile", no_local)
    monkeypatch.setattr("backend.models.llama_runtime.detect_nvidia_via_docker", via_docker)

    profile = asyncio.run(api._load_hardware())
    assert [g.name for g in profile.gpus] == ["NVIDIA GeForce RTX 3090"]
    assert profile.source == "auto"
    # Persisted so later calls (and GET /api/hardware) see the same thing.
    saved = hw.load_profile(path)
    assert saved is not None and saved.gpus and saved.gpus[0].vram_mb == 24576


def test_load_hardware_respects_manual_no_gpu_profile(tmp_path, monkeypatch) -> None:
    """A manual profile (even GPU-less) is the source of truth — no re-detection."""
    from backend import api

    path = tmp_path / "hardware.json"
    hw.save_profile(path, _profile(source="manual"))
    monkeypatch.setattr("backend.models.library.hardware_path", lambda: path)

    async def explode(container=None):  # would fail the test if called
        raise AssertionError("docker fallback must not run for a manual profile")

    monkeypatch.setattr("backend.models.llama_runtime.detect_nvidia_via_docker", explode)
    profile = asyncio.run(api._load_hardware())
    assert profile.source == "manual" and profile.gpus == []


def test_load_hardware_all_detection_fails(tmp_path, monkeypatch) -> None:
    """No saved profile and both detection paths empty -> GPU-less profile, nothing persisted."""
    from backend import api

    path = tmp_path / "hardware.json"
    monkeypatch.setattr("backend.models.library.hardware_path", lambda: path)

    async def no_local():
        return _profile()

    async def no_docker(container=None):
        return []

    monkeypatch.setattr("backend.models.hardware.auto_profile", no_local)
    monkeypatch.setattr("backend.models.llama_runtime.detect_nvidia_via_docker", no_docker)
    profile = asyncio.run(api._load_hardware())
    assert profile.gpus == []
    assert not path.exists()


def test_load_hardware_saved_default_no_gpu_retries_detection(tmp_path, monkeypatch) -> None:
    """A previously persisted GPU-less default/auto profile is retried, not trusted forever."""
    from backend import api

    path = tmp_path / "hardware.json"
    hw.save_profile(path, _profile(source="default"))
    monkeypatch.setattr("backend.models.library.hardware_path", lambda: path)

    async def no_local():
        return _profile()

    async def via_docker(container=None):
        return [hw.GpuInfo(name="RTX 3090", vram_mb=24576)]

    monkeypatch.setattr("backend.models.hardware.auto_profile", no_local)
    monkeypatch.setattr("backend.models.llama_runtime.detect_nvidia_via_docker", via_docker)
    profile = asyncio.run(api._load_hardware())
    assert profile.gpus and profile.source == "auto"
