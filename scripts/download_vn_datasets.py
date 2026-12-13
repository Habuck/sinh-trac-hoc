#!/usr/bin/env python3
"""Tự tải dataset cho Parkinson P19 + calibration giọng Việt.

- UCI Parkinson's (nếu thiếu)
- FLEURS vi_vn audio (dev + train) → data/raw/speech/hf_fleurs/
"""
from __future__ import annotations

import io
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UCI_PATH = DATA / "parkinsons.data"
FLEURS_DIR = DATA / "raw" / "speech" / "hf_fleurs"

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
FLEURS_BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/vi_vn"


def _download(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"↓ {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "sinh-trac-hoc/2.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    print(f"  → {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def ensure_uci() -> bool:
    if UCI_PATH.exists() and UCI_PATH.stat().st_size > 1000:
        print(f"✓ UCI đã có: {UCI_PATH}")
        return True
    try:
        _download(UCI_URL, UCI_PATH)
        return True
    except Exception as e:
        print(f"✗ UCI download failed: {e}")
        return False


def _extract_fleurs_wavs(tar_path: Path, out_dir: Path, prefix: str, max_files: int, start_idx: int) -> int:
    n = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(".wav")]
        for m in members:
            if n >= max_files:
                break
            fobj = tar.extractfile(m)
            if fobj is None:
                continue
            data = fobj.read()
            if len(data) < 1000:
                continue
            out = out_dir / f"{prefix}_{start_idx + n:03d}.wav"
            out.write_bytes(data)
            n += 1
    return n


def download_fleurs(max_dev: int = 60, max_train: int = 80) -> int:
    """Tải FLEURS vi_vn, giữ tối đa max_dev + max_train wav (CC-BY-4.0)."""
    FLEURS_DIR.mkdir(parents=True, exist_ok=True)
    cache = FLEURS_DIR / "_cache"
    cache.mkdir(exist_ok=True)

    # Xóa wav cũ để tránh trùng index
    for old in FLEURS_DIR.glob("fleurs_*.wav"):
        old.unlink()

    total = 0
    for split, limit, prefix in (
        ("dev", max_dev, "fleurs_dev"),
        ("train", max_train, "fleurs_tr"),
    ):
        tar_path = cache / f"{split}.tar.gz"
        url = f"{FLEURS_BASE}/audio/{split}.tar.gz"
        try:
            if not tar_path.exists() or tar_path.stat().st_size < 1_000_000:
                _download(url, tar_path, timeout=300)
            else:
                print(f"✓ cache {tar_path.name}")
            n = _extract_fleurs_wavs(tar_path, FLEURS_DIR, prefix, limit, 0)
            print(f"✓ FLEURS {split}: {n} wav → {FLEURS_DIR}")
            total += n
        except Exception as e:
            print(f"✗ FLEURS {split}: {e}")

    (FLEURS_DIR / "SOURCE.txt").write_text(
        "google/fleurs vi_vn audio/{dev,train}.tar.gz subset, CC-BY-4.0\n"
        f"extracted={total} wavs for CORAL EN→VN calibration\n",
        encoding="utf-8",
    )
    return total


def main():
    print("=== Download datasets (Parkinson P19 + VN calibration) ===")
    ensure_uci()
    sakar = DATA / "papers" / "sakar2013" / "train_data.txt"
    print(f"{'✓' if sakar.exists() else '✗'} Sakar 2013: {sakar}")
    n = download_fleurs()
    speech = list((DATA / "raw" / "speech").rglob("*.wav"))
    print(f"\nTổng wav dưới data/raw/speech: {len(speech)}")
    print(f"FLEURS mới: {n}")
    print("Xong. Chạy: python -c \"from audio_project.parkinson import train_parkinson_model; train_parkinson_model()\"")


if __name__ == "__main__":
    main()
