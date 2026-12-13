"""Nhận diện board Raspberry Pi (ưu tiên Pi 3) và đường config I2S."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

# INMP441 — cùng chân trên Pi 3 / Pi 4 (BCM)
INMP441_PINS = {
    "SCK_BCLK": 18,
    "WS_LRCLK": 19,
    "SD_DIN": 20,
    "L_R": "GND",
}

_CONFIG_CANDIDATES = (
    Path("/boot/firmware/config.txt"),  # Bookworm+
    Path("/boot/config.txt"),           # Buster/Bullseye / nhiều image Pi 3
)

_I2S_LINES = (
    "dtparam=i2s=on",
    "dtoverlay=googlevoicehat-soundcard",
)


def read_board_model() -> str:
    """Đọc model từ device-tree; fallback cpuinfo / giả lập PC."""
    for path in (
        Path("/proc/device-tree/model"),
        Path("/sys/firmware/devicetree/base/model"),
    ):
        try:
            text = path.read_text("utf-8", errors="ignore").strip("\x00").strip()
            if text:
                return text
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model"):
                return line.split(":", 1)[-1].strip() or "Raspberry Pi (unknown)"
    except OSError:
        pass
    return "PC / simulator (not on Raspberry Pi)"


def board_family(model: Optional[str] = None) -> str:
    """Gom family: pi3 | pi4 | pi5 | pi_other | pc."""
    m = (model or read_board_model()).lower()
    if "not on raspberry" in m or m.startswith("pc"):
        return "pc"
    if "pi 5" in m or "pi5" in m:
        return "pi5"
    if "pi 4" in m or "pi4" in m or "compute module 4" in m:
        return "pi4"
    if "pi 3" in m or "pi3" in m or "compute module 3" in m:
        return "pi3"
    if "raspberry pi" in m:
        return "pi_other"
    return "pc"


def recommend_mode(family: Optional[str] = None) -> str:
    """
    Pi 3 (~1 GB RAM): ưu tiên thin-client → Flask trên PC/server.
    Pi 4+: có thể chạy offline edge (joblib + Praat) nếu đủ RAM.
    """
    fam = family or board_family()
    if fam == "pi3":
        return "thin-client"
    if fam in {"pi4", "pi5"}:
        return "offline-or-thin"
    return "thin-client"


def find_boot_config() -> Optional[Path]:
    for p in _CONFIG_CANDIDATES:
        if p.exists():
            return p
    return None


def i2s_config_snippet() -> str:
    return "\n".join(_I2S_LINES) + "\n"


def ensure_i2s_hints() -> Dict:
    """Trả về trạng thái / hướng dẫn bật I2S — không sửa file (cần sudo trên Pi)."""
    cfg = find_boot_config()
    present = []
    missing = list(_I2S_LINES)
    if cfg is not None:
        try:
            text = cfg.read_text(encoding="utf-8", errors="ignore")
            present = [line for line in _I2S_LINES if line in text]
            missing = [line for line in _I2S_LINES if line not in text]
        except OSError:
            pass
    return {
        "config_path": str(cfg) if cfg else None,
        "i2s_lines_present": present,
        "i2s_lines_missing": missing,
        "snippet": i2s_config_snippet(),
        "reboot_required": bool(missing),
    }


def hardware_info() -> Dict:
    model = read_board_model()
    family = board_family(model)
    return {
        "model": model,
        "family": family,
        "recommended_mode": recommend_mode(family),
        "mic": "INMP441 (I2S MEMS)",
        "pins": dict(INMP441_PINS),
        "sample_rate_hz": 16000,
        "i2s": ensure_i2s_hints(),
        "notes": (
            "Pi 3: dùng raspi_client.py (thin-client), tránh train/torch trên board."
            if family == "pi3"
            else "Copy cả parkinson_classifier.joblib + parkinson_transfer.joblib nếu chạy offline."
        ),
    }
