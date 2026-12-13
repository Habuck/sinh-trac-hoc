#!/usr/bin/env python3
"""Raspberry Pi thin-client — demo chính nguyên lý 19.

Ghi âm (INMP441 trên Pi / sounddevice trên PC) → POST Flask
  /api/parkinson/predict (fallback /api/parkinson/screen).

Offline edge (joblib trên Pi): raspberry_pi/parkinson_inference.py

Usage:
  python raspi_client.py
  python raspi_client.py --duration 10
  python raspi_client.py --file sample.wav
  python raspi_client.py --server http://192.168.1.100:5000
  python raspi_client.py --no-transfer
"""
import argparse
import json
import os
import sys
import time
import wave
import struct
import tempfile
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────
DEFAULT_SERVER = "http://127.0.0.1:5000"
SAMPLE_RATE = 16000
CHANNELS = 1
BIT_DEPTH = 16   # 16-bit (INMP441 outputs 24-bit, downsampled)
CHUNK_SIZE = 1024


def print_header():
    """Print startup banner (simulating Pi boot)."""
    board = "Raspberry Pi 3"
    try:
        from raspberry_pi.hw import hardware_info
        hw = hardware_info()
        board = hw.get("model") or board
        if hw.get("family") == "pc":
            board = "Raspberry Pi 3 (PC simulator)"
    except Exception:
        board = "Raspberry Pi 3 (PC simulator)"

    print(r"""
╔══════════════════════════════════════════════════════════════╗
║   Raspberry Pi 3 — Parkinson Voice Screener                ║
║   Microphone: INMP441 (I2S MEMS)                           ║
║   Demo: thin-client → Flask /api/parkinson/predict         ║
║   Version: 2.1  |  16kHz  |  Principle 19                   ║
╚══════════════════════════════════════════════════════════════╝
""")
    boot_msgs = [
        f"[BOOT] {board} — thin-client mode...",
        "[I2S]  INMP441: GPIO18(BCLK) GPIO19(LRCLK) GPIO20(DIN)",
        "[I2S]  Sample rate: 16000 Hz mono",
        "[NET]  Prefer POST /api/parkinson/predict → fallback /screen",
        "[TIP]  Pi 3 (1GB): giữ Flask trên PC; Pi chỉ ghi âm + POST",
    ]
    for msg in boot_msgs:
        time.sleep(0.15)
        print(f"  {msg}")
    print()


def record_audio(duration: int, output_path: Path) -> Path:
    """Thu âm qua microphone (mô phỏng INMP441 I2S).

    Trên máy tính: dùng sounddevice hoặc pyaudio.
    Trên Raspberry Pi: thay bằng I2S capture.
    """
    print(f"[REC]  🎙️  Recording {duration}s of sustained vowel 'Aaa...'")
    print(f"[REC]  Output: {output_path}")
    print(f"[REC]  {'─' * 50}")

    try:
        import sounddevice as sd
        print("[REC]  Using sounddevice (simulating INMP441)")
        print(f"[REC]  ● Recording... speak now!", flush=True)

        # Countdown display
        audio_data = sd.rec(
            int(SAMPLE_RATE * duration),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
        )

        for i in range(duration):
            remaining = duration - i
            bar = "█" * (duration - remaining) + "░" * remaining
            print(f"\r[REC]  [{bar}] {remaining}s remaining  ", end="", flush=True)
            time.sleep(1)
        print(f"\r[REC]  [{'█' * duration}] Done!            ")

        sd.wait()

        # Save WAV
        with wave.open(str(output_path), "w") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data.tobytes())

        file_size = output_path.stat().st_size / 1024
        print(f"[REC]  ■ Saved: {file_size:.1f} KB")
        return output_path

    except ImportError:
        print("[WARN] sounddevice not installed. Using pyaudio fallback...")
        try:
            import pyaudio
            pa = pyaudio.PyAudio()
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
            )
            print(f"[REC]  ● Recording... speak now!", flush=True)
            frames = []
            for i in range(0, int(SAMPLE_RATE / CHUNK_SIZE * duration)):
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                frames.append(data)
                # Progress
                progress = i / int(SAMPLE_RATE / CHUNK_SIZE * duration)
                if int(progress * 10) > int((i - 1) / int(SAMPLE_RATE / CHUNK_SIZE * duration) * 10):
                    bar_len = int(progress * 30)
                    print(f"\r[REC]  [{'█' * bar_len}{'░' * (30 - bar_len)}] {int(progress*100)}%", end="", flush=True)

            print(f"\r[REC]  [{'█' * 30}] 100% — Done!")
            stream.stop_stream()
            stream.close()
            pa.terminate()

            with wave.open(str(output_path), "w") as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(b"".join(frames))

            file_size = output_path.stat().st_size / 1024
            print(f"[REC]  ■ Saved: {file_size:.1f} KB")
            return output_path

        except ImportError:
            print("[ERR]  Neither sounddevice nor pyaudio available!")
            print("[ERR]  Install: pip install sounddevice  OR  pip install pyaudio")
            sys.exit(1)


def _multipart_post(url: str, audio_path: Path, extra_fields: dict | None = None) -> dict:
    import urllib.request
    import mimetypes

    boundary = "----RaspberryPiBoundary" + str(int(time.time()))
    content_type = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
    body = bytearray()
    for key, val in (extra_fields or {}).items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        body.extend(f"{val}\r\n".encode())
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(f'Content-Disposition: form-data; name="file"; filename="{audio_path.name}"\r\n'.encode())
    body.extend(f"Content-Type: {content_type}\r\n\r\n".encode())
    with open(audio_path, "rb") as f:
        body.extend(f.read())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        url,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def check_server_health(server_url: str) -> dict:
    """GET /api/health — báo model_ready trước khi POST audio."""
    import urllib.request
    import urllib.error
    url = f"{server_url.rstrip('/')}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            data = json.loads(resp.read().decode())
        pk = data.get("parkinson_model_ready")
        print(f"[NET]  health ok · parkinson_model_ready={pk} · "
              f"glucose={data.get('glucose_model_ready')} · "
              f"max_upload_mb={data.get('max_upload_mb')}")
        return data
    except Exception as e:
        print(f"[NET]  health check failed: {e}")
        return {"ok": False, "error": str(e)}


def send_to_server(audio_path: Path, server_url: str, use_transfer: bool = True) -> dict:
    """Ưu tiên /predict; fallback /screen nếu model chưa train."""
    import urllib.error

    health = check_server_health(server_url)
    if health.get("ok") is False and "error" in health:
        return {"ok": False, "error": f"Server unreachable: {health['error']}"}

    flag = "true" if use_transfer else "false"
    predict_url = f"{server_url}/api/parkinson/predict?use_transfer={flag}"
    print(f"\n[API]  POST {predict_url}")
    print(f"[API]  File: {audio_path.name} ({audio_path.stat().st_size / 1024:.1f} KB)")
    try:
        result = _multipart_post(predict_url, audio_path, {"use_transfer": flag})
        if result.get("ok"):
            print("[API]  ✅ predict complete")
            return result
        err = str(result.get("error", ""))
        if "not trained" not in err.lower():
            print(f"[API]  ❌ {err}")
            return result
        print("[API]  Model chưa train — fallback /screen")
    except Exception as e:
        print(f"[API]  predict failed ({e}) — fallback /screen")

    screen_url = f"{server_url}/api/parkinson/screen"
    try:
        result = _multipart_post(screen_url, audio_path)
        if result.get("ok"):
            print("[API]  ✅ screen complete")
        else:
            print(f"[API]  ❌ {result.get('error')}")
        return result
    except Exception as e:
        print(f"[API]  ❌ Connection failed: {e}")
        print("[API]  Make sure: python web_app.py")
        return {"ok": False, "error": str(e)}


def display_results(data: dict):
    """Hiển thị kết quả ML hoặc rule-based."""
    if not data.get("ok"):
        print(f"\n❌ Error: {data.get('error', 'Unknown error')}")
        return

    score = data.get("risk_pct", data.get("risk_score", 0))
    level = data.get("risk_level_vi") or data.get("prediction", "N/A")
    indicators = data.get("indicators") or []
    features = data.get("features_summary") or data.get("features") or {}

    gauge_len = 40
    filled = int(float(score) / 100 * gauge_len)
    if score >= 60:
        color_start, color_end = "\033[91m", "\033[0m"
    elif score >= 30:
        color_start, color_end = "\033[93m", "\033[0m"
    else:
        color_start, color_end = "\033[92m", "\033[0m"

    print(f"\n{'═' * 60}")
    print(f"  KẾT QUẢ SÀNG LỌC PARKINSON (P19)")
    print(f"{'═' * 60}")
    print(f"\n  Model: {data.get('model', '—')}  |  Transfer: "
          f"{'ON' if data.get('transfer_applied') else 'OFF'}")
    print(f"  Điểm nguy cơ: {color_start}{score}%{color_end}  {level}")
    print(f"  [{color_start}{'█' * filled}{'░' * (gauge_len - filled)}{color_end}]")
    cp = data.get("clinical_profile") or {}
    if cp:
        print(f"  VHI: {cp.get('emphasis', '')}")

    print(f"\n{'─' * 60}")
    print(f"  ĐẶC TRƯNG (features_summary)")
    print(f"{'─' * 60}")
    for key in ("f0_mean", "f0_std", "jitter_local", "shimmer_local", "hnr", "nhr",
                "mfcc_1_mean", "voiced_ratio", "duration_sec"):
        if key in features and features[key] is not None:
            print(f"  {key:<20s} {features[key]}")

    if indicators:
        print(f"\n{'─' * 60}")
        print(f"  DẤU HIỆU RULE-BASED ({len(indicators)})")
        print(f"{'─' * 60}")
        for ind in indicators:
            icon = "🔴" if ind.get("severity") == "cao" else "🟡"
            print(f"  {icon} {ind.get('feature')}")
            print(f"     {ind.get('detail')}")

    print(f"\n{'─' * 60}")
    if data.get("advice"):
        print(f"  💡 {data.get('advice')}")
    print(f"  ⚠️  {data.get('disclaimer_vi') or data.get('disclaimer', '')}")
    print(f"{'═' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Raspberry Pi Parkinson Voice Screener (Simulator)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python raspi_client.py                          # Thu âm 5s, gửi phân tích
  python raspi_client.py --duration 10            # Thu âm 10 giây
  python raspi_client.py --file my_voice.wav      # Phân tích file có sẵn
  python raspi_client.py --server http://pi:5000  # Server khác
        """,
    )
    parser.add_argument("--duration", type=int, default=5, help="Thời gian thu âm (giây)")
    parser.add_argument("--file", type=str, help="File audio có sẵn (bỏ qua thu âm)")
    parser.add_argument("--server", type=str, default=DEFAULT_SERVER, help="URL Flask server")
    parser.add_argument("--output", type=str, help="Lưu file WAV ra đường dẫn cụ thể")
    parser.add_argument("--no-transfer", action="store_true", help="Tắt CORAL (ablation)")
    args = parser.parse_args()

    print_header()

    # Check server connection
    print(f"[NET]  Server: {args.server}")
    try:
        import urllib.request
        urllib.request.urlopen(f"{args.server}/api/health", timeout=5)
        print("[NET]  ✅ Server connected!")
    except Exception:
        print("[NET]  ⚠️  Server not reachable. Results may fail.")

    if args.file:
        # Use existing file
        audio_path = Path(args.file)
        if not audio_path.exists():
            print(f"[ERR]  File not found: {audio_path}")
            sys.exit(1)
        print(f"\n[FILE] Using existing audio: {audio_path}")
    else:
        # Record
        if args.output:
            audio_path = Path(args.output)
        else:
            audio_path = Path(tempfile.mktemp(suffix=".wav"))
        record_audio(args.duration, audio_path)

    result = send_to_server(audio_path, args.server, use_transfer=not args.no_transfer)
    display_results(result)

    # Cleanup temp file
    if not args.file and not args.output:
        try:
            audio_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
