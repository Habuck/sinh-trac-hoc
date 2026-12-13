"""Depression screening returns structured risk payload."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_project.depression import screen_depression  # noqa: E402


def test_screen_depression_shape(tmp_path):
    y = (0.08 * np.sin(2 * np.pi * 140 * np.arange(16000 * 3) / 16000)).astype(np.float32)
    wav = tmp_path / "dep.wav"
    sf.write(wav, y, 16000)
    out = screen_depression(wav)
    assert "risk_level" in out or "risk_level_vi" in out or "score" in out or "risk_score" in out
    assert isinstance(out, dict)
