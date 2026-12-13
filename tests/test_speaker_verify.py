"""Speaker verification: enroll → verify roundtrip in isolated store."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_project import speaker_verify as sv  # noqa: E402


def _tone(path: Path, f0=180.0, seconds=1.5, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    y = 0.2 * np.sin(2 * np.pi * f0 * t) + 0.02 * rng.normal(size=t.shape)
    sf.write(path, y.astype(np.float32), sr)


@pytest.fixture()
def isolated_store(tmp_path, monkeypatch):
    store = tmp_path / "speakers"
    store.mkdir()
    monkeypatch.setattr(sv, "SPEAKERS_DIR", store)
    return store


def test_enroll_verify(isolated_store, tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _tone(a, f0=170, seed=1)
    _tone(b, f0=260, seed=2)

    en = sv.enroll_speaker(a, display_name="Demo A", speaker_id="demo_a", feature_kind="mfbe")
    assert en["speaker_id"] == "demo_a"
    assert en["n_enrollments"] >= 1

    ok = sv.verify_speaker(a, "demo_a", threshold=0.5)
    assert ok["score"] >= 0.5
    assert ok["accepted"] is True

    miss = sv.verify_speaker(b, "demo_a", threshold=0.99)
    assert "score" in miss
    assert miss["accepted"] is False or miss["score"] < 0.99

    speakers = sv.list_speakers()
    assert any(s["speaker_id"] == "demo_a" for s in speakers)


def test_delete_speaker(isolated_store, tmp_path):
    a = tmp_path / "a.wav"
    _tone(a, f0=150, seed=3)
    sv.enroll_speaker(a, display_name="Temp", speaker_id="temp_del", feature_kind="mfbe")
    assert sv.delete_speaker("temp_del") is True
    assert not any(s["speaker_id"] == "temp_del" for s in sv.list_speakers())
