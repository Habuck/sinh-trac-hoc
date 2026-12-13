"""Emotion: DTW fallback works without HuggingFace weights."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_project import emotion as emo  # noqa: E402


def test_dtw_fallback_returns_backend(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("no network")

    monkeypatch.setattr(emo, "_load_model", boom)
    y = (0.05 * np.sin(2 * np.pi * 180 * np.arange(16000) / 16000)).astype(np.float32)
    out = emo.predict_emotion_from_array(y, sr=16000)
    assert out["backend"] == "dtw_fallback"
    assert out["emotion"] in emo.LABEL_VI
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["all_scores"]
