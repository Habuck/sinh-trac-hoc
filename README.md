# Hệ Thống Sinh Trắc Học & Phân Tích Giọng Nói (Đồ án 2.1)
## Voice Biometrics & Disease Screening System

Hệ thống phân tích giọng nói toàn diện phát triển trên nền tảng Python/Flask, mở rộng với module chuyên sâu **Sàng lọc Bệnh Parkinson qua Giọng nói (Parkinson's Disease Voice Screening)** sử dụng Machine Learning và triển khai phần cứng nhúng **Raspberry Pi 3** (+ tương thích Pi 4) + Microphone INMP441.

---

## Cấu trúc Hệ thống và Các Phân hệ (Modules)

```
Đồ án 2.1
│
├── Audio Analysis (Xử lý tín hiệu & đặc trưng cơ bản)
├── Gender Recognition (Nhận diện giới tính từ giọng nói)
├── Emotion Recognition (Nhận diện cảm xúc: vui, buồn, giận, ...)
├── Pronunciation Analysis (Phân tích phát âm & âm vực — MFBE tiếng Việt)
├── Vietnamese Speaker Verification (MFBE 80-band, cosine enrollment/verify)
├── Cough Analysis (Phân tích tiếng ho & bệnh lý đường hô hấp)
├── Depression Screening (Sàng lọc dấu hiệu trầm cảm qua giọng nói)
├── Parkinson's Disease Voice Screening (Sàng lọc hỗ trợ chẩn đoán Parkinson)
└── Glucose CGM Alarm Detection (CNN Mel — tiếng báo máy đo đường huyết)
```

---

## Chi tiết Module: Parkinson's Disease Voice Screening

### 1. Problem Statement (Bài toán)
Bệnh Parkinson là một bệnh lý thoái hóa thần kinh tiến triển, ảnh hưởng nghiêm trọng đến hệ thống vận động. Khoảng 90% bệnh nhân Parkinson có biểu hiện rối loạn phát âm âm thanh (Dysphonia) ở giai đoạn sớm, bao gồm: run thanh đới, giảm cường độ âm thanh, đơn điệu cao độ và âm sắc bị nghẹt. Phương pháp sàng lọc truyền thống đòi hỏi thăm khám chuyên khoa tốn kém và khó tiếp cận tại vùng xa. 

Hệ thống này cung cấp giải pháp **sàng lọc sớm không xâm lấn qua phân tích âm học giọng nói**, giúp phát hiện các bất thường tiềm ẩn trước khi các triệu chứng vận động rõ ràng xuất hiện.

### 2. Dataset (Tập dữ liệu)
- **Tập dữ liệu chuẩn**: UCI Parkinson's (Little et al., 2009, `data/parkinsons.data`) cộng nguyên âm của Sakar et al., 2013 (`data/papers/sakar2013/train_data.txt`, 3 nguyên âm/người, jitter/shimmer đổi từ % về thang MDVP). Tsanas telemonitoring (2012) có trong `data/papers/tsanas2012/` nhưng toàn bệnh nhân, không có nhóm khỏe — không đưa vào SVM nhị phân. PC-GITA và các bộ Rusz/Skodda không phát hành công khai.
- **Quy mô**: 195 bản ghi âm nguyên âm kéo dài `/a/` từ **32 mã bệnh nhân** trong file (24 Parkinson, 8 khỏe mạnh — 147 / 48 bản ghi). Mã bệnh nhân lấy từ cột `name` (`phon_R01_S01_1` → `S01`).
- **Đặc trưng dùng cho model**: 16 thuộc tính MDVP tái tạo được từ audio bằng Praat — `Fo, Fhi, Flo, Jitter(%), Jitter(Abs), RAP, PPQ, DDP, Shimmer, Shimmer(dB), APQ3, APQ5, APQ, DDA, NHR, HNR`. Các độ đo phi tuyến (RPDE, DFA, spread1, spread2, D2, PPE) bị loại vì không tính lại được từ audio mới; nếu giữ, lúc suy luận phải điền giá trị giả.
- **Chống rò rỉ dữ liệu (Data Leakage)**: mọi bản ghi của một bệnh nhân nằm trọn trong train hoặc test (`StratifiedGroupKFold`). GridSearchCV và nested CV cũng chia theo bệnh nhân. Hàm `group_train_test_split` kiểm tra không có bệnh nhân nào xuất hiện ở cả hai tập.
- **Audio riêng (tùy chọn)**: đặt file vào `data/raw/parkinson/{parkinson,control}/<maBenhNhan>_<n>.wav`. Khi không có `data/parkinsons.data`, hệ thống trích xuất đặc trưng (lưu ở `data/features/parkinson_features.csv`) và gom nhóm theo tiền tố tên file.

### 3. Audio Preprocessing (Tiền xử lý âm thanh)
1. Chuyển đổi định dạng âm thanh đa kênh (stereo) sang đơn kênh (mono).
2. Chuẩn hóa tần số lấy mẫu về **16,000 Hz** (tối ưu hóa cho giọng nói con người và tương thích microphone INMP441).
3. Chuẩn hóa biên độ theo đỉnh (peak normalization).
4. Khử khoảng lặng đầu/cuối bằng `librosa.effects.trim(top_db=25)`.
5. File `.webm/.ogg/.m4a` từ trình duyệt được ffmpeg chuyển sang WAV 16 kHz mono trước khi xử lý.

### 4. Feature Extraction (Trích xuất đặc trưng)
`extract_parkinson_features()` trả về 54 giá trị cho mỗi bản ghi:
- **Praat (`praat-parselmouth`)** — cùng thuật toán chu kỳ-đến-chu kỳ với các cột MDVP của UCI:
  - F0: mean, std, min, max, range (+ pitch mean / variance / range)
  - Jitter: local, local absolute, RAP, PPQ5, DDP
  - Shimmer: local, local dB, APQ3, APQ5, APQ11, DDA
  - HNR (harmonicity cc, dB) và NHR (tính từ HNR từng frame hữu thanh)
- **Librosa**: 13 MFCC (mean + std), Spectral Centroid / Bandwidth / Rolloff, ZCR, RMS Energy.
- **Metadata**: thời lượng, tỉ lệ frame hữu thanh (dùng để cảnh báo bản ghi kém chất lượng).

Giá trị không đo được (vd. audio im lặng) là `NaN` và được `SimpleImputer` xử lý, không bị gán 0.

### 5. Machine Learning (Mô hình học máy)
Pipeline: `SimpleImputer(median) → StandardScaler → Classifier`, siêu tham số chọn bằng `GridSearchCV` (CV theo bệnh nhân, scoring ROC-AUC):
- **Logistic Regression** (`class_weight="balanced"`, C ∈ {0.01, 0.1, 1, 10})
- **SVM RBF** (`class_weight="balanced"`, C × γ)
- **Random Forest** (300 cây, `class_weight="balanced"`, max_depth × min_samples_leaf)
- **Gradient Boosting** (n_estimators × max_depth × learning_rate)

Quy trình đánh giá:
1. **Test giữ riêng**: ~25% bệnh nhân (8 người / 49 bản ghi, trong đó 2 người khỏe mạnh) không tham gia train.
2. **Nested CV theo bệnh nhân** (5 fold ngoài × 4 fold trong) trên toàn bộ 32 người: mỗi bản ghi được dự đoán bởi model chưa từng thấy bệnh nhân đó.
3. Model triển khai là model có **nested-CV ROC-AUC cao nhất**. Nhãn dự đoán = xác suất Parkinson ≥ 0.5.

Pipeline tốt nhất được lưu tại `models/parkinson_classifier.joblib` (kèm tên cột, metrics, cách chia dữ liệu).

### 6. Model Evaluation (Kết quả đánh giá mô hình)

Số liệu dưới đây sinh ra từ lần chạy `train_parkinson_model()` (random_state = 42, chạy lại cho ra kết quả y hệt), lưu tại `results/parkinson_model_comparison.csv`.

**Nested CV theo bệnh nhân — UCI + Sakar nguyên âm, 72 subject / 315 bản ghi (ước lượng chính):**

| Model | Accuracy | F1 | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Logistic Regression | 62.86% | 68.80% | **0.665** | 62.32% | 63.89% |
| **SVM (RBF, thr=0.667)** ✅ | 56.51% | 62.47% | 0.540 | **55.07%** | **59.26%** |
| Random Forest | 62.86% | 70.97% | 0.649 | 69.08% | 50.93% |
| Gradient Boosting | 65.40% | 76.66% | 0.636 | 86.47% | 25.00% |

Deploy theo nguyên lý 19: **SVM** sau hiệu chỉnh ngưỡng Youden (Spe ≥ 0.2). Số chi tiết: `results/parkinson_model_comparison.csv`.

Cách đọc:
- Tập test giữ riêng chỉ có 2 người khỏe mạnh, nên Specificity ở bảng thứ hai chỉ có thể nhận vài giá trị (0%, 66.67%, 100%…) và dao động rất mạnh. Hãy dùng số nested CV làm kết quả chính.
- Accuracy/F1 cao của SVM và Gradient Boosting chủ yếu đến từ việc đoán gần như mọi mẫu là Parkinson (75% dữ liệu là Parkinson). Specificity 20–35% cho thấy điều đó.
- README trước đây báo ROC-AUC ≈ 0.96 với cách chia ngẫu nhiên theo bản ghi; con số đó bị thổi phồng vì cùng một bệnh nhân có mặt ở cả train và test.

Biểu đồ (vẽ từ dự đoán nested CV): `results/confusion_matrix.png`, `results/roc_curve.png`.

### 7. API Endpoints (Flask RESTful API)

Các endpoint nhận audio dùng `multipart/form-data` với field **`file`**.

| Phương thức | Endpoint | Chức năng | Kết quả trả về |
|---|---|---|---|
| `GET` | `/api/health` | Trạng thái hệ thống | `{"ok": true, "parkinson_model_ready": true, "model_ready": ..., "gender_model_ready": ..., "cough_model_ready": ...}` |
| `POST` | `/api/parkinson/predict` | Sàng lọc bằng ML model | `{"ok": true, "prediction": "Control", "probability": 0.35, "model": "LogisticRegression", "features_summary": {...}, "audio_info": {"duration_sec", "sample_rate", "original_sample_rate"}, "warnings": [...]}` — chưa train: `{"ok": false, "error": "Parkinson model is not trained yet."}` |
| `POST` | `/api/parkinson/screen` | Tương thích ngược: dùng ML nếu có, ngược lại rule-based theo ngưỡng MDVP | Như trên + `risk_level_vi`, `advice`, `indicators` |
| `POST` | `/api/parkinson/train` | Huấn luyện lại (~30–60 giây) | `model, train_size, test_size, train_subjects, test_subjects, accuracy, precision, recall, f1, roc_auc, sensitivity, specificity, cv_roc_auc, nested_cv, model_path, comparison` |
| `GET` | `/api/parkinson/model-info` | Metrics của model đã train | `model, metrics, comparison, split` |

Prediction **không** tự động train model.

### 8. Web Interface (Giao diện người dùng)
Section **Parkinson Voice Screening** trong `index.html`:
- **Ghi âm trực tiếp** (5 giây, `MediaRecorder`, waveform thời gian thực) hoặc **upload** `.wav/.mp3/.flac/.ogg/.m4a/.webm`.
- **Kết quả**: Prediction (Parkinson/Control), thanh xác suất, model đã dùng và nested-CV AUC/Sensitivity/Specificity.
- **Waveform** của audio đã phân tích, **thời lượng**, **sample rate** gốc và sau xử lý.
- **Đặc trưng Praat**: F0 mean/std, Jitter, Shimmer, HNR, NHR, tỉ lệ hữu thanh; cảnh báo khi bản ghi quá ngắn hoặc không đủ đoạn hữu thanh.
- **Nút Train** hiển thị metrics nested CV và test giữ riêng.
- **Medical disclaimer** song ngữ.

### 9. Nguyên lý đề án 19 — Praat + VHI weights + CORAL + LR
Chi tiết: [`docs/principle19.md`](docs/principle19.md).

1. Ghi âm nguyên âm `/a/` bằng **INMP441** (16 kHz) hoặc mic PC.
2. Trích **Praat MDVP** (jitter, shimmer, HNR/NHR) + **`pitch_range`**; MFCC chỉ hiện trên UI.
3. **CORAL** (`audio_project/transfer_kit.py`): ánh xạ giọng Việt → không gian UCI (không căn `pitch_range`).
4. **SymptomWeights** theo tỉ lệ triệu chứng VHI tại BV Lão khoa TW (Nguyễn Thiện Nhân và cs, 2022).
5. Train Little 2009 + nguyên âm Sakar 2013; so sánh LR/SVM/RF/GB; hiệu chỉnh ngưỡng SVM (Youden, spe≥0.2) — **deploy SVM** nếu đạt, không thì model nested-CV AUC cao nhất.
6. Bundle: `models/parkinson_classifier.joblib` + `models/parkinson_transfer.joblib`.

### 10. Raspberry Pi Architecture (Phần cứng nhúng)
- **Mục tiêu**: **Raspberry Pi 3** Model B/B+ (1 GB) — thin-client là chế độ mặc định; Pi 4 vẫn chạy được.
- **Demo chính (thin-client)**: `python raspi_client.py --server http://<PC>:5000` → POST Flask `/api/parkinson/predict` (fallback `/screen`). Simulator: `/raspi`.
- **Offline edge** (nặng hơn trên Pi 3): `raspberry_pi/parkinson_inference.py` — copy cả hai joblib + cùng phiên bản scikit-learn.
- **Cài nhanh trên Pi 3**: `bash raspberry_pi/setup_pi3.sh` (venv + I2S + `requirements-pi3.txt`, **không** cài torch).
- **Phần cứng**: Pi 3 + INMP441 (SCK→GPIO18, WS→GPIO19, SD→GPIO20, L/R→GND).
- **I2S**: `/boot/config.txt` (image cũ) hoặc `/boot/firmware/config.txt` — `dtparam=i2s=on` + `dtoverlay=googlevoicehat-soundcard`.
- **Kiểm tra board**: `python raspberry_pi/parkinson_inference.py --hw-info`.

### 11. Limitations (Hạn chế của hệ thống)
1. **Dữ liệu nhỏ** và lệch miền; CORAL không thay audio PD tiếng Việt có nhãn.
2. **Không đo tốc độ nói** trên nguyên âm `/a/` (64% trong báo cáo VHI 2022).
3. **Chỉ nguyên âm kéo dài**; không phải giọng nói liên tục.
4. **Đặc trưng phi tuyến UCI** (RPDE, DFA, PPE…) bị loại vì không tái tạo từ audio mới.
5. Khàn do tuổi / viêm thanh quản có thể dương tính giả.

### 12. Medical Disclaimer (Tuyên bố miễn trừ trách nhiệm y tế)
> **Tiếng Việt:** Hệ thống chỉ phục vụ mục đích nghiên cứu khoa học và sàng lọc ban đầu, không phải là công cụ chẩn đoán y khoa và tuyệt đối không thay thế cho việc chẩn đoán, đánh giá chuyên môn của bác sĩ chuyên khoa thần kinh.
>
> **English:** This system is intended for research and preliminary screening purposes only. It is not a medical diagnostic tool and should not replace professional medical evaluation.

---

## Module: Vietnamese Speaker Verification (MFBE)

Dựa trên paper [Nguyen et al., IEEE Access 2024 — *Vietnamese Speaker Verification with Mel-scale Filter Bank Energies and Deep Learning*](https://www.researchgate.net/publication/384850642_Vietnamese_Speaker_Verification_with_Mel-scale_Filter_Bank_Energies_and_Deep_Learning): **MFBE hiệu quả hơn MFCC** cho deep learning SV tiếng Việt vì tránh log+DCT (năng lượng dồn vào hệ số bậc thấp).

### Frontend âm học (khớp paper)
- Pre-emphasis → Hamming **25 ms** / hop **10 ms** → **80** Mel filter banks
- **MFBE = năng lượng filter bank (không DCT)**; CMVN cửa sổ ~2 s
- Embedding demo: stats pooling `[mean ‖ std]` → L2 → **cosine similarity**

### API
| Method | Endpoint | Chức năng |
|---|---|---|
| `GET` | `/api/speaker/list` | Danh sách speaker đã enroll |
| `POST` | `/api/speaker/enroll` | Đăng ký giọng (`file` + `name`, `feature_kind=mfbe`) |
| `POST` | `/api/speaker/verify` | Verify 1-1 (`file` + `speaker_id` + `threshold`) |
| `POST` | `/api/speaker/identify` | Identify 1-N trong danh sách enroll |
| `POST` | `/api/speaker/compare` | So 2 utterance (`file_a`, `file_b`) + điểm MFCC đối chiếu |
| `POST` | `/api/speaker/analyze` | Minh họa phân bố năng lượng MFBE vs MFCC |
| `POST` | `/api/speaker/delete` | Xóa hồ sơ speaker |

Pronunciation cũng đã chuyển điểm **âm sắc** sang MFBE 80-band (giữ `mfcc_score` alias cho UI).

> Demo dùng stats-pooling + cosine (chạy ngay, không cần train). Paper gốc train ResNetSE-34 / ECAPA-TDNN trên VLSP2021 & Vietnam-Celeb.

---

## Hướng dẫn Cài đặt & Sử dụng

### 1. Yêu cầu môi trường
- Python 3.9 - 3.11
- Cài đặt thư viện:
```bash
pip install -r requirements.txt
```

### 2. Khởi chạy ứng dụng Web
```bash
python web_app.py
# Windows nhanh:
.\start.ps1
.\start.ps1 -AllowTrain
```
Truy cập giao diện tại: `http://localhost:5000`

Mặc định **train API tắt** + **không auto-train** lúc boot (an toàn demo). Bật khi cần:
```bash
# Windows PowerShell
$env:ALLOW_TRAIN="1"; python web_app.py
$env:AUTO_TRAIN="1"; python web_app.py   # train gender/cough/audio nếu thiếu model
$env:MAX_UPLOAD_MB="25"; python web_app.py
```

Pronunciation dùng gói demo `data/pronunciation_demo/` (3 câu wav+txt). Glucose alarm UI: `#glucose` → `/api/glucose/predict`.

Tải FLEURS VN (CORAL EN→VN) rồi train Parkinson:
```bash
python scripts/download_vn_datasets.py
python -c "from audio_project.parkinson import train_parkinson_model; train_parkinson_model()"
```

### 3. Huấn luyện model Parkinson
```bash
python -c "from audio_project.parkinson import train_parkinson_model; train_parkinson_model()"
# hoặc ALLOW_TRAIN=1 rồi POST /api/parkinson/train
```

### 4. Chạy kiểm thử toàn diện
```bash
python -m pytest tests -q   # unit + API + Raspberry Pi tests
python verify_all.py        # kiểm tra nhanh 10 phase
```

### 5. Triển khai trên Raspberry Pi 3
```bash
# Trên Pi 3 — cài một lần:
bash raspberry_pi/setup_pi3.sh
sudo reboot   # sau khi bật I2S

# Demo khuyến nghị (thin-client → Flask trên PC):
source .venv-pi3/bin/activate
python raspi_client.py --server http://192.168.x.x:5000

# Offline edge (copy 2 file .joblib từ PC trước):
python raspberry_pi/parkinson_inference.py --file sample.wav
python raspberry_pi/parkinson_inference.py --server --port 5001
```
