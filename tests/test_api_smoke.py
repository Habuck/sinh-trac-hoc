"""Smoke tests cho Flask API (health, train gate, pronunciation, upload limit)."""
import io
import os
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
    # Reload module so ALLOW_TRAIN is read fresh.
    import importlib
    import web_app as wa
    importlib.reload(wa)
    wa.app.config["TESTING"] = True
    with wa.app.test_client() as c:
        yield c, wa


def test_health_has_glucose_and_limits(client):
    c, _ = client
    r = c.get("/api/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data["ok"] is True
    assert "glucose_model_ready" in data
    assert "emotion_hf_available" in data
    assert data.get("principle") == 19
    assert data["allow_train"] is False
    assert data["max_upload_mb"] >= 1


def test_train_blocked_without_allow(client):
    c, _ = client
    for path in ("/api/train", "/api/gender/train", "/api/cough/train", "/api/parkinson/train"):
        r = c.post(path)
        assert r.status_code == 403, path
        assert r.get_json()["ok"] is False


def test_pronunciation_sentences_from_demo(client):
    c, _ = client
    r = c.get("/api/pronunciation/sentences")
    assert r.status_code == 200
    data = r.get_json()
    assert data["ok"] is True
    assert data["count"] >= 1
    assert data["sentences"][0]["id"]


def test_parkinson_model_info_ok(client):
    c, _ = client
    r = c.get("/api/parkinson/model-info")
    # Model artifact should exist in repo
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        data = r.get_json()
        assert data["ok"] is True
        assert "model" in data or "model_name" in data or "metrics" in data


def test_parkinson_transfer_info(client):
    c, _ = client
    r = c.get("/api/parkinson/transfer-info")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        data = r.get_json()
        assert data["ok"] is True


def test_raspi_simulator_route(client):
    c, _ = client
    r = c.get("/raspi")
    assert r.status_code == 200
    assert b"Parkinson" in r.data or b"INMP441" in r.data


def test_glucose_health(client):
    c, _ = client
    r = c.get("/api/glucose/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data["ok"] is True
    assert "model_ready" in data
    # Repo ships a CNN .pth — expect ready unless file removed.
    from audio_project.glucose_alarm import GLUCOSE_MODEL_PATH
    if GLUCOSE_MODEL_PATH.exists():
        assert data["model_ready"] is True


def test_upload_over_limit_returns_413(client):
    c, wa = client
    # Temporarily tighten limit for a fast test.
    wa.app.config["MAX_CONTENT_LENGTH"] = 1024  # 1 KB
    payload = io.BytesIO(b"x" * 2048)
    r = c.post(
        "/api/predict",
        data={"file": (payload, "big.wav")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 413
    body = r.get_json()
    assert body["ok"] is False


def test_tiny_wav_parkinson_predict_shape(client, tmp_path):
    c, _ = client
    y = (0.1 * np.sin(2 * np.pi * 150 * np.arange(16000) / 16000)).astype(np.float32)
    wav = tmp_path / "vowel.wav"
    sf.write(wav, y, 16000)
    with open(wav, "rb") as f:
        r = c.post(
            "/api/parkinson/predict",
            data={"file": (f, "vowel.wav"), "use_transfer": "1"},
            content_type="multipart/form-data",
        )
    # May 400 if model missing features for silence-like synth; accept ok or structured error.
    assert r.status_code in (200, 400)
    data = r.get_json()
    assert "ok" in data
