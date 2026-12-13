"""Gender + cough API smoke (predict paths)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("ALLOW_TRAIN", "0")
    import importlib
    import web_app as wa
    importlib.reload(wa)
    wa.app.config["TESTING"] = True
    with wa.app.test_client() as c:
        yield c


def _wav_bytes(seconds=1.0, f0=180.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    y = (0.1 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf


def test_gender_predict_audio(client):
    r = client.post(
        "/api/gender/predict-audio",
        data={"file": (_wav_bytes(), "g.wav")},
        content_type="multipart/form-data",
    )
    assert r.status_code in (200, 400)
    data = r.get_json()
    assert "ok" in data


def test_cough_predict(client):
    r = client.post(
        "/api/cough/predict",
        data={"file": (_wav_bytes(0.8, f0=400), "c.wav")},
        content_type="multipart/form-data",
    )
    assert r.status_code in (200, 400)
    data = r.get_json()
    assert "ok" in data
