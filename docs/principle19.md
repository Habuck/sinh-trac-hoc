# Nguyên lý đề án 19 — Sàng lọc Parkinson bằng giọng nói

## Pipeline

```
INMP441 / mic → 16 kHz mono
  → Praat MDVP (jitter, shimmer, HNR/NHR) + pitch_range (Fhi − Flo)
  → CORAL EN→VN (kéo UCI/EN về phân bố FLEURS VN; pitch_range không căn)
  → Train classifier trên miền Việt → infer giọng VN trực tiếp
  → SymptomWeights (VHI, BV Lão khoa TW, 2022)
  → SVM (deploy, ngưỡng Youden) / fallback LR nếu Spe thấp
  → Kết quả sàng lọc (không chẩn đoán)
```

MFCC vẫn được trích để hiển thị; **không** nằm trong vector classifier.

## Dữ liệu train

| Nguồn | Vai trò |
|-------|---------|
| Little et al. 2009 — UCI `parkinsons.data` | Miền Anh, nhãn PD/Control |
| Sakar et al. 2013 — nguyên âm a/o/u | Bổ sung subject, jitter/shimmer (% → tỉ lệ) |
| `data/raw/speech/*.wav` | Calibration CORAL (không cần nhãn PD) |
| FLEURS `vi_vn` (HF, subset local) | Bổ sung target VN cho CORAL khi có `data/raw/speech/hf_fleurs` |
| Tsanas telemonitoring 2012 | Có file, **không** train nhị phân (toàn PD) |

## Trọng số triệu chứng (VHI 2022)

Nguyễn Thiện Nhân và cs., *Tạp chí Sinh lý học Việt Nam* 26(2), 2022 — 55 BN Parkinson tại BV Lão khoa Trung ương:

| Triệu chứng | Tỉ lệ | Ánh xạ đặc trưng |
|-------------|-------|------------------|
| Giảm độ to | 88% | shimmer (UCI không có RMS trung bình) |
| Giọng đều đều | 80% | `pitch_range` |
| Hụt hơi | 76% | HNR / NHR |
| Giọng run | 34% | jitter |
| Giảm tốc độ nói | 64% | **không đo** trên `/a/` kéo dài |

## Model

- So sánh: Logistic Regression, SVM-RBF, Random Forest, Gradient Boosting (GridSearch + nested CV theo subject).
- **Ngưỡng SVM**: hiệu chỉnh Youden trên oof nested-CV với specificity ≥ 0.2; ghi `Decision_Threshold` trong comparison CSV.
- **Deploy**: SVM nếu sau hiệu chỉnh specificity ≥ 0.2; ngược lại lấy model nested-CV AUC cao nhất (thường LR).

## Demo phần cứng (Raspberry Pi 3)

1. **Chính — thin-client** (khuyến nghị trên Pi 3 / 1 GB): `raspi_client.py` hoặc `/raspi` → Flask `/api/parkinson/predict` (fallback `/screen`). Pi chỉ ghi INMP441 rồi POST. Client gọi `/api/health` trước khi upload.
2. **Phụ — offline edge**: copy `parkinson_classifier.joblib` + `parkinson_transfer.joblib` lên Pi, chạy `raspberry_pi/parkinson_inference.py` (setup: `bash raspberry_pi/setup_pi3.sh`).
3. **I2S**: `/boot/config.txt` hoặc `/boot/firmware/config.txt` — `dtparam=i2s=on` + `dtoverlay=googlevoicehat-soundcard`.
4. **Không train / không cài torch trên Pi 3.** Train API trên PC mặc định tắt (`ALLOW_TRAIN=0`); bật bằng `.\start.ps1 -AllowTrain`.

## API tiện ích demo

- `GET /api/health` — model flags + `allow_train` + `max_upload_mb`
- `GET /api/parkinson/transfer-info` — trạng thái CORAL kit
- `GET /raspi` — simulator UI thin-client
- Pronunciation: `data/pronunciation_demo/` (3 câu) nếu không có corpus 760h
- Glucose CGM: `#glucose` → `/api/glucose/predict` (CNN Mel)

## Giới hạn

- Không có audio Parkinson tiếng Việt có nhãn công khai.
- CORAL giảm lệch miền, không thay dữ liệu lâm sàng VN.
- Chỉ nguyên âm kéo dài; không thay khám thần kinh.
