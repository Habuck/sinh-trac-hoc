"""Pronunciation demo pack is discoverable without the 760h corpus."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_project.pronunciation import get_dataset_dir, list_sentences  # noqa: E402


def test_demo_dir_and_sentences():
    d = get_dataset_dir()
    assert d.name == "pronunciation_demo" or (d / "vn_01.wav").exists() or list(d.glob("*.wav"))
    sents = list_sentences(limit=10)
    assert len(sents) >= 1
    assert sents[0]["text"]
    assert (d / f"{sents[0]['id']}.wav").exists()
