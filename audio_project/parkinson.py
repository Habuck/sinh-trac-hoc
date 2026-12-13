"""
audio_project/parkinson.py
Parkinson's Disease Voice Screening — Đồ án 2.1 / Nguyên lý 19

Pipeline:
    INMP441 / audio → preprocess 16 kHz
      → Praat MDVP (jitter, shimmer, HNR/NHR) + pitch_range (Fhi−Flo)
      → CORAL transfer EN→VN (pitch_range không căn; train trên miền Việt)
      → SymptomWeights theo VHI (Nguyễn Thiện Nhân và cs, 2022)
      → Classifier triển khai: Logistic Regression (SVM/RF/GB vẫn so sánh lúc train)
      → Sàng lọc hỗ trợ — không phải chẩn đoán

Đặc trưng MFCC vẫn trích để panel UI; không đưa vào vector classifier.

Dataset: Little 2009 (UCI) + nguyên âm Sakar 2013; speech VN calibrates transfer.
Chống leakage: StratifiedGroupKFold theo subject.
Phần cứng: Raspberry Pi 3 (+ Pi 4) + INMP441 (I2S). Demo chính: thin-client → Flask.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from audio_project.transfer_kit import FeatureTransferKit, collect_vietnamese_feature_rows

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

log = logging.getLogger(__name__)

# ── Đường dẫn ────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DATA_DIR     = _PROJECT_ROOT / "data"
_MODELS_DIR   = _PROJECT_ROOT / "models"
_RESULTS_DIR  = _PROJECT_ROOT / "results"
_FEATURES_DIR = _DATA_DIR / "features"
_SPEECH_DIR   = _DATA_DIR / "raw" / "speech"
_TRANSFER_PATH = _MODELS_DIR / "parkinson_transfer.joblib"

UCI_CSV_PATH = _DATA_DIR / "parkinsons.data"

RAW_PARKINSON_DIR  = _DATA_DIR / "raw"    / "parkinson"
PROC_PARKINSON_DIR = _DATA_DIR / "processed" / "parkinson"
FEATURES_CSV_PATH  = _FEATURES_DIR / "parkinson_features.csv"
SAKAR_TRAIN_PATH = _DATA_DIR / "papers" / "sakar2013" / "train_data.txt"

PARKINSON_MODEL_PATH = _MODELS_DIR / "parkinson_classifier.joblib"
COMPARISON_CSV_PATH  = _RESULTS_DIR / "parkinson_model_comparison.csv"

# ── Hằng số xử lý audio ──────────────────────────────────────────────────────
SR         = 16_000   # 16 kHz — INMP441 native
N_MFCC     = 13
HOP_LENGTH = 512
TOP_DB     = 25       # Trim silence threshold
F0_MIN     = 75.0     # Praat pitch floor (Hz)
F0_MAX     = 500.0    # Praat pitch ceiling (Hz)
RANDOM_STATE = 42

# Praat jitter/shimmer arguments (giá trị mặc định của Praat Voice Report)
_PERIOD_FLOOR, _PERIOD_CEIL, _MAX_PERIOD_FACTOR, _MAX_AMP_FACTOR = 0.0001, 0.02, 1.3, 1.6

# ── UCI feature columns (toàn bộ 22 thuộc tính của dataset) ──────────────────
UCI_FEATURE_COLS: List[str] = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]

# Audio feature → UCI column. Model UCI chỉ được train trên các cột tính được từ audio
# (RPDE, DFA, spread1/2, D2, PPE là độ đo phi tuyến không tái tạo được nên bị loại),
# để lúc suy luận không phải điền giá trị giả cho cột thiếu.
_AUDIO_TO_UCI: Dict[str, str] = {
    "f0_mean"       : "MDVP:Fo(Hz)",
    "f0_max"        : "MDVP:Fhi(Hz)",
    "f0_min"        : "MDVP:Flo(Hz)",
    "jitter_local"  : "MDVP:Jitter(%)",
    "jitter_abs"    : "MDVP:Jitter(Abs)",
    "jitter_rap"    : "MDVP:RAP",
    "jitter_ppq5"   : "MDVP:PPQ",
    "jitter_ddp"    : "Jitter:DDP",
    "shimmer_local" : "MDVP:Shimmer",
    "shimmer_db"    : "MDVP:Shimmer(dB)",
    "shimmer_apq3"  : "Shimmer:APQ3",
    "shimmer_apq5"  : "Shimmer:APQ5",
    "shimmer_apq11" : "MDVP:APQ",
    "shimmer_dda"   : "Shimmer:DDA",
    "nhr"           : "NHR",
    "hnr"           : "HNR",
}
UCI_MODEL_COLS: List[str] = list(_AUDIO_TO_UCI.values())

# Nguyễn Thiện Nhân và cs, Tạp chí Sinh lý học VN 26(2), 2022 — 55 BN Parkinson,
# BV Lão khoa Trung ương. Tỉ lệ triệu chứng (không phải xác suất dân số).
# shortcut: UCI không có cường độ trung bình; shimmer đứng chỗ "giảm độ to".
# Tốc độ nói (64%) không tính được trên nguyên âm kéo dài /a/.
VN_SYMPTOM_WEIGHT: Dict[str, float] = {
    "pitch_range": 0.80,
    "MDVP:Shimmer": 0.88, "MDVP:Shimmer(dB)": 0.88,
    "Shimmer:APQ3": 0.88, "Shimmer:APQ5": 0.88, "MDVP:APQ": 0.88, "Shimmer:DDA": 0.88,
    "NHR": 0.76, "HNR": 0.76,
    "MDVP:Jitter(%)": 0.34, "MDVP:Jitter(Abs)": 0.34,
    "MDVP:RAP": 0.34, "MDVP:PPQ": 0.34, "Jitter:DDP": 0.34,
}
# Không CORAL biên độ cao độ: báo cáo mô tả giọng đều đều, căn F0 sẽ xóa dấu hiệu này.
TRANSFER_SKIP = ["pitch_range"]


class SymptomWeights(BaseEstimator, TransformerMixin):
    """Nhân đặc trưng đã chuẩn hóa với tỉ lệ triệu chứng trong báo cáo VHI."""

    def __init__(self, weights: Optional[Dict[str, float]] = None, columns: Optional[List[str]] = None):
        self.weights = weights
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = self.columns or []
        w = np.array([float((self.weights or {}).get(c, 1.0)) for c in cols], dtype=float)
        if len(w) != X.shape[1]:
            w = np.ones(X.shape[1])
        return X * w


def _report_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Bỏ F0 tuyệt đối (lẫn giới/tuổi). Giữ pitch_range = Fhi − Flo cho giọng đều đều."""
    out = X.copy()
    out["pitch_range"] = out["MDVP:Fhi(Hz)"] - out["MDVP:Flo(Hz)"]
    return out.drop(columns=["MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"])

# Khóa metadata — không dùng làm đầu vào model
_META_KEYS = {"duration_sec", "voiced_ratio"}

DISCLAIMER_EN = (
    "This system is intended for research and preliminary screening purposes only. "
    "It is not a medical diagnostic tool and should not replace professional medical evaluation."
)
DISCLAIMER_VI = (
    "Hệ thống chỉ phục vụ mục đích nghiên cứu và sàng lọc ban đầu, không phải công cụ chẩn đoán "
    "y khoa và không thay thế đánh giá của chuyên gia y tế."
)

CLINICAL_PROFILE = {
    "paper": "Nguyen et al. 2022, Vietnam J Physiology 26(2)",
    "emphasis": "shimmer 0.88, pitch_range 0.80, HNR/NHR 0.76, jitter 0.34",
    "speech_rate": "not estimated from sustained /a/",
}

_TRANSFER_METRICS_PATH = _RESULTS_DIR / "parkinson_transfer_metrics.json"


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 3 — AUDIO PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_audio_parkinson(
    path: str | Path,
    sr: int = SR,
    top_db: int = TOP_DB,
) -> Tuple[np.ndarray, int]:
    """
    Tiền xử lý audio cho phân tích Parkinson.

    Bước: load → mono → resample `sr` → peak-normalize → trim silence.
    """
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / peak

    yt, _ = librosa.effects.trim(y, top_db=top_db)
    if len(yt) < sr * 0.3:   # nếu còn quá ngắn, dùng nguyên
        yt = y

    return yt, sr


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 3 — FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def _nan_if_undefined(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _praat_voice_measures(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Đo F0 / Jitter / Shimmer / HNR / NHR bằng Praat (parselmouth).

    Đây là cùng họ thuật toán (chu kỳ-đến-chu kỳ) mà dataset UCI dùng, nên giá trị
    tương thích trực tiếp với các cột MDVP. Giá trị không xác định trả về NaN
    (SimpleImputer trong pipeline sẽ xử lý).
    """
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)

    pitch = snd.to_pitch(pitch_floor=F0_MIN, pitch_ceiling=F0_MAX)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]

    m: Dict[str, float] = {
        "f0_mean" : float(np.mean(voiced)) if len(voiced) else float("nan"),
        "f0_std"  : float(np.std(voiced))  if len(voiced) else float("nan"),
        "f0_min"  : float(np.min(voiced))  if len(voiced) else float("nan"),
        "f0_max"  : float(np.max(voiced))  if len(voiced) else float("nan"),
        "voiced_ratio": float(len(voiced) / len(f0)) if len(f0) else 0.0,
    }
    m["f0_range"] = m["f0_max"] - m["f0_min"]

    pp = call(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    jit_args = (0, 0, _PERIOD_FLOOR, _PERIOD_CEIL, _MAX_PERIOD_FACTOR)
    shim_args = jit_args + (_MAX_AMP_FACTOR,)
    for key, cmd in [
        ("jitter_local", "Get jitter (local)"),
        ("jitter_abs",   "Get jitter (local, absolute)"),
        ("jitter_rap",   "Get jitter (rap)"),
        ("jitter_ppq5",  "Get jitter (ppq5)"),
        ("jitter_ddp",   "Get jitter (ddp)"),
    ]:
        m[key] = _nan_if_undefined(call(pp, cmd, *jit_args))
    for key, cmd in [
        ("shimmer_local", "Get shimmer (local)"),
        ("shimmer_db",    "Get shimmer (local_dB)"),
        ("shimmer_apq3",  "Get shimmer (apq3)"),
        ("shimmer_apq5",  "Get shimmer (apq5)"),
        ("shimmer_apq11", "Get shimmer (apq11)"),
        ("shimmer_dda",   "Get shimmer (dda)"),
    ]:
        m[key] = _nan_if_undefined(call([snd, pp], cmd, *shim_args))

    # Praat đánh dấu frame vô thanh bằng -200 dB
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=F0_MIN)
    hv = harm.values[0]
    hv = hv[hv > -200]
    m["hnr"] = float(np.mean(hv)) if len(hv) else float("nan")
    m["nhr"] = float(np.mean(10.0 ** (-hv / 10.0))) if len(hv) else float("nan")
    return m


def extract_parkinson_features(y: np.ndarray, sr: int = SR) -> Dict[str, float]:
    """
    Trích xuất đặc trưng giọng nói cho phân tích Parkinson (spec mục 8).

      - F0 (mean, std, min, max, range) + pitch mean/variance/range   [Praat]
      - Jitter: local, absolute, RAP, PPQ5, DDP                        [Praat]
      - Shimmer: local, dB, APQ3, APQ5, APQ11, DDA                     [Praat]
      - HNR, NHR                                                       [Praat]
      - MFCC 1–13 (mean + std)                                         [Librosa]
      - Spectral Centroid / Bandwidth / Rolloff, ZCR, RMS Energy       [Librosa]

    Giá trị không đo được (vd. audio không có đoạn hữu thanh) là NaN.
    """
    feats: Dict[str, float] = {}

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    for i in range(N_MFCC):
        feats[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc_{i+1}_std"]  = float(np.std(mfcc[i]))

    feats.update(_praat_voice_measures(y, sr))

    feats["spectral_centroid"]  = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    feats["spectral_bandwidth"] = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    feats["spectral_rolloff"]   = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    feats["zcr_mean"]           = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    feats["rms_energy"]         = float(np.mean(librosa.feature.rms(y=y, hop_length=HOP_LENGTH)))

    feats["pitch_mean"]     = feats["f0_mean"]
    feats["pitch_variance"] = feats["f0_std"] ** 2
    feats["pitch_range"]    = feats["f0_range"]

    feats["duration_sec"] = round(len(y) / sr, 3)
    return feats


def extract_features_from_file(path: str | Path, sr: int = SR) -> Dict[str, float]:
    """Load, preprocess và trích xuất đặc trưng từ file audio."""
    y, sr_out = preprocess_audio_parkinson(path, sr=sr)
    return extract_parkinson_features(y, sr_out)


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — DATASET LOADING
# ══════════════════════════════════════════════════════════════════════════════

def uci_subject_ids(names: pd.Series) -> pd.Series:
    """'phon_R01_S01_1' → 'S01' (mỗi subject có ~6 bản ghi)."""
    subj = names.astype(str).str.extract(r"_(S\d+)_")[0]
    if subj.isna().any():
        bad = names[subj.isna()].tolist()[:3]
        raise ValueError(f"Không đọc được subject ID từ cột 'name': {bad}")
    return subj


def _load_uci_dataset() -> Optional[Tuple[pd.DataFrame, pd.Series, pd.Series]]:
    """
    Tải UCI Parkinson's Dataset → (X, y, groups).

    X chỉ gồm UCI_MODEL_COLS (các cột tái tạo được từ audio); groups = subject ID.
    """
    for path in [UCI_CSV_PATH, _DATA_DIR / "raw_medical" / "parkinsons.data"]:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if {"status", "name"} <= set(df.columns) and all(c in df.columns for c in UCI_MODEL_COLS):
            return (
                df[UCI_MODEL_COLS].astype(float),
                df["status"].astype(int),
                uci_subject_ids(df["name"]),
            )
    return None


def _load_sakar_vowels() -> Optional[Tuple[pd.DataFrame, pd.Series, pd.Series]]:
    """
    Sakar 2013 (UCI multiple sound recordings): 20 PD + 20 khỏe mạnh, 26 mẫu/người.
    Chỉ lấy 3 nguyên âm kéo dài đầu (a/o/u) — cùng kiểu với suy luận /a/.
    Jitter/shimmer local đang là phần trăm; chia 100 cho khớp thang MDVP của Little 2009.
    NTH/HTN không cùng định nghĩa NHR/HNR nên để NaN.
    """
    if not SAKAR_TRAIN_PATH.exists():
        return None
    raw = pd.read_csv(SAKAR_TRAIN_PATH, header=None)
    raw["_k"] = raw.groupby(0).cumcount()
    vow = raw[raw["_k"] < 3]
    # cột: 1 jitter%, 2 abs, 3 rap%, 4 ppq%, 5 ddp%, 6 shimmer%, 7 dB,
    # 8-11 apq/dda %, 16 mean pitch, 18 min, 19 max, 28 class
    out = pd.DataFrame({
        "MDVP:Fo(Hz)": vow[16],
        "MDVP:Fhi(Hz)": vow[19],
        "MDVP:Flo(Hz)": vow[18],
        "MDVP:Jitter(%)": vow[1] / 100.0,
        "MDVP:Jitter(Abs)": vow[2],
        "MDVP:RAP": vow[3] / 100.0,
        "MDVP:PPQ": vow[4] / 100.0,
        "Jitter:DDP": vow[5] / 100.0,
        "MDVP:Shimmer": vow[6] / 100.0,
        "MDVP:Shimmer(dB)": vow[7],
        "Shimmer:APQ3": vow[8] / 100.0,
        "Shimmer:APQ5": vow[9] / 100.0,
        "MDVP:APQ": vow[10] / 100.0,
        "Shimmer:DDA": vow[11] / 100.0,
        "NHR": np.nan,
        "HNR": np.nan,
    }, index=vow.index)
    y = vow[28].astype(int)
    groups = vow[0].map(lambda s: f"SK{int(s)}")
    return out[UCI_MODEL_COLS].astype(float).reset_index(drop=True), y.reset_index(drop=True), groups.reset_index(drop=True)


def _load_audio_dataset() -> Optional[Tuple[pd.DataFrame, pd.Series, pd.Series]]:
    """
    Trích xuất features từ data/raw/parkinson/{parkinson,control}/.

    Tên file phải có dạng `<subjectID>_<anything>.wav` để gom nhóm theo bệnh nhân.
    Kết quả được lưu ra data/features/parkinson_features.csv.
    """
    if not RAW_PARKINSON_DIR.exists():
        return None

    audio_ext = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    rows = []
    for label_dir, label in [("parkinson", 1), ("control", 0)]:
        class_dir = RAW_PARKINSON_DIR / label_dir
        if not class_dir.exists():
            continue
        for audio_file in sorted(class_dir.rglob("*")):
            if audio_file.suffix.lower() not in audio_ext:
                continue
            try:
                feats = extract_features_from_file(audio_file)
            except Exception as e:
                log.warning("Bỏ qua %s: %s", audio_file, e)
                continue
            feats["label"]   = label
            feats["subject"] = f"{label_dir}:{audio_file.stem.split('_')[0]}"
            feats["file"]    = str(audio_file.relative_to(RAW_PARKINSON_DIR))
            rows.append(feats)

    if not rows:
        return None

    df = pd.DataFrame(rows)
    _FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV_PATH, index=False)

    feature_cols = [c for c in df.columns if c not in {"label", "subject", "file"} | _META_KEYS]
    return df[feature_cols].astype(float), df["label"].astype(int), df["subject"]


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 4-5 — TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainResult:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    sensitivity: float
    specificity: float
    cv_roc_auc: float
    train_size: int
    test_size: int
    train_subjects: int
    test_subjects: int
    model_path: str
    report: str
    confusion_matrix: List[List[int]]
    best_params: Dict = field(default_factory=dict)
    nested_cv: Dict = field(default_factory=dict)
    comparison: List[Dict] = field(default_factory=list)


def _build_models() -> Dict[str, Tuple[object, Dict[str, list]]]:
    """Model + lưới siêu tham số cho GridSearchCV."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "SVM": (
            SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__max_depth": [None, 4, 8], "clf__min_samples_leaf": [1, 3]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 3],
             "clf__learning_rate": [0.05, 0.1]},
        ),
    }


def _evaluate(y_true, y_pred, y_proba, model_name: str) -> Dict:
    """Tính toàn bộ metric theo spec mục 11 (Parkinson = lớp dương)."""
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        f1_score, precision_score, recall_score, roc_auc_score,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "model"          : model_name,
        "accuracy"       : float(accuracy_score(y_true, y_pred)),
        "precision"      : float(precision_score(y_true, y_pred, zero_division=0)),
        "recall"         : float(recall_score(y_true, y_pred, zero_division=0)),
        "f1"             : float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc"        : float(roc_auc_score(y_true, y_proba)),
        "sensitivity"    : float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity"    : float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "confusion_matrix": cm.tolist(),
        "report"         : classification_report(
            y_true, y_pred, labels=[0, 1],
            target_names=["Control", "Parkinson"], zero_division=0,
        ),
    }


def _save_plots(y_true, probas: Dict[str, np.ndarray], cm_data, best_model_name: str,
                out_dir: Path) -> None:
    """Lưu Confusion Matrix (model tốt nhất) và ROC Curve (tất cả model)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import auc, roc_curve
    except ImportError:
        log.warning("matplotlib chưa cài — bỏ qua vẽ biểu đồ.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    cm_arr = np.array(cm_data)
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "Parkinson"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Control", "Parkinson"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {best_model_name}\n(nested CV theo subject)", fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center",
                    color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        lw = 2.5 if name == best_model_name else 1.2
        ax.plot(fpr, tpr, lw=lw, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve — nested CV theo subject")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def _group_cv(y: pd.Series, groups: pd.Series, max_splits: int, random_state: int = RANDOM_STATE):
    """StratifiedGroupKFold với số fold không vượt quá số subject của lớp nhỏ nhất."""
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = int(min(max_splits, groups.groupby(y).nunique().min()))
    if n_splits < 2:
        raise ValueError(
            "Cần ít nhất 2 subject cho mỗi lớp (Parkinson/Control) để chia dữ liệu theo bệnh nhân."
        )
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _nested_cv_proba(pipe, grid, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                     outer_splits: int = 5) -> np.ndarray:
    """
    Nested CV theo subject: vòng ngoài ước lượng hiệu năng, vòng trong GridSearchCV.
    Trả về xác suất out-of-fold cho mọi bản ghi — mỗi bản ghi được dự đoán bởi model
    chưa từng thấy bệnh nhân đó.
    """
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV

    oof = np.full(len(y), np.nan)
    for tr, te in _group_cv(y, groups, outer_splits).split(X, y, groups):
        y_tr, g_tr = y.iloc[tr], groups.iloc[tr]
        gs = GridSearchCV(clone(pipe), grid, scoring="roc_auc",
                          cv=_group_cv(y_tr, g_tr, 4), n_jobs=-1)
        gs.fit(X.iloc[tr], y_tr, groups=g_tr)
        oof[te] = gs.predict_proba(X.iloc[te])[:, 1]
    return oof


def group_train_test_split(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                           n_splits: int = 4, random_state: int = RANDOM_STATE):
    """
    Chia train/test theo bệnh nhân, giữ tỉ lệ lớp (StratifiedGroupKFold, lấy fold đầu làm test).
    n_splits=4 → ~25% subject vào test (UCI chỉ có 8 người Control).

    Trả về (train_idx, test_idx). Đảm bảo không subject nào xuất hiện ở cả hai tập.
    """
    train_idx, test_idx = next(_group_cv(y, groups, n_splits, random_state).split(X, y, groups))

    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert not overlap, f"Data leakage: subject xuất hiện ở cả train và test: {overlap}"
    return train_idx, test_idx


def _vn_speech_dirs() -> list:
    return [
        _SPEECH_DIR / "hf_fleurs",
        _DATA_DIR / "pronunciation_demo",
        _SPEECH_DIR,
        RAW_PARKINSON_DIR,
    ]


def _fit_transfer_kit(X_source: pd.DataFrame, verbose: bool = True) -> FeatureTransferKit:
    """Fit CORAL EN→VN: nguồn UCI/EN, đích FLEURS/speech VN. pitch_range không căn."""
    import json as _json

    kit = FeatureTransferKit(skip_columns=TRANSFER_SKIP, use_log_scale=True).fit_source(
        X_source, feature_names=list(X_source.columns)
    )
    vn = collect_vietnamese_feature_rows(
        speech_dirs=_vn_speech_dirs(),
        extract_fn=extract_features_from_file,
        audio_to_uci=_AUDIO_TO_UCI,
        feature_names=list(X_source.columns),
        max_files=80,
        min_voiced_ratio=0.2,
    )
    if vn is not None:
        kit.fit_target(vn)
        if verbose:
            m = kit.alignment_metrics
            print(
                f"🔁 CORAL EN→VN: source={kit.n_source} EN → target={kit.n_target} VN "
                f"| mean_dist {m.get('mean_distance_before')} → {m.get('mean_distance_after')} "
                f"(log_scaled={m.get('n_log_scaled')})"
            )
    elif verbose:
        print("🔁 Transfer kit: chỉ có miền EN (chưa đủ wav VN — identity)")
    joblib.dump(kit, _TRANSFER_PATH)
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _TRANSFER_METRICS_PATH.write_text(
        _json.dumps(kit.info(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return kit


def _calibrate_threshold(y_true, y_proba, min_specificity: float = 0.2) -> Tuple[float, Dict]:
    """Chọn ngưỡng tối đa Youden với specificity ≥ min_specificity trên oof nested-CV."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y_true, y_proba)
    spe = 1.0 - fpr
    youden = tpr + spe - 1.0
    ok = np.where(spe >= min_specificity)[0]
    if len(ok) == 0:
        return 0.5, {"threshold": 0.5, "feasible": False}
    i = ok[int(np.argmax(youden[ok]))]
    t = float(thr[i]) if math.isfinite(float(thr[i])) else 0.5
    metrics = _evaluate(y_true, (y_proba >= t).astype(int), y_proba, "calibrated")
    return t, {
        "threshold": round(t, 4),
        "feasible": True,
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "roc_auc": metrics["roc_auc"],
        "youden": round(float(youden[i]), 4),
    }


def train_parkinson_model(verbose: bool = True, deploy_model: str = "SVM") -> TrainResult:
    """
    Huấn luyện LR / SVM / RF / GB; triển khai SVM nếu specificity đủ.

    1. Little 2009 (+ Sakar nguyên âm) theo subject.
    2. CORAL EN→VN (FLEURS/speech) rồi train trên miền Việt.
    3. GridSearch + nested CV; hiệu chỉnh ngưỡng SVM (Youden, spe≥0.2).
    4. SymptomWeights VHI; lưu bundle + transfer metrics.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = _load_uci_dataset()
    dataset_type = "uci"
    if data is not None:
        sakar = _load_sakar_vowels()
        if sakar is not None:
            X0, y0, g0 = data
            Xs, ys, gs = sakar
            data = (
                pd.concat([X0, Xs], ignore_index=True),
                pd.concat([y0, ys], ignore_index=True),
                pd.concat([g0, gs], ignore_index=True),
            )
            dataset_type = "uci+sakar2013"
    if data is None:
        data = _load_audio_dataset()
        dataset_type = "audio"
    if data is None:
        raise FileNotFoundError(
            "Không tìm thấy dataset Parkinson. Hãy đặt file 'parkinsons.data' vào data/ hoặc "
            "audio recordings vào data/raw/parkinson/{parkinson,control}/."
        )
    X, y, groups = data
    X = X.reset_index(drop=True); y = y.reset_index(drop=True); groups = groups.reset_index(drop=True)
    if {"MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"} <= set(X.columns):
        X = _report_feature_frame(X)

    # CORAL: kéo đặc trưng EN về phân bố VN trước khi học classifier
    transfer = _fit_transfer_kit(X, verbose=verbose)
    transfer_direction = "none"
    if getattr(transfer, "fitted_target", False):
        X = transfer.transform_source_to_target_df(X)
        transfer_direction = "en_to_vn"
        if verbose:
            print("🔁 Train trên đặc trưng EN đã map → miền VN (CORAL)")

    train_idx, test_idx = group_train_test_split(X, y, groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = groups.iloc[train_idx]

    if verbose:
        print(f"📂 Dataset ({dataset_type}): {len(y)} bản ghi, {groups.nunique()} subject "
              f"({int(y.sum())} Parkinson / {int((y == 0).sum())} Control bản ghi)")
        print(f"   Train: {len(y_train)} bản ghi / {g_train.nunique()} subject | "
              f"Test: {len(y_test)} bản ghi / {groups.iloc[test_idx].nunique()} subject")

    inner_cv = _group_cv(y_train, g_train, 4)

    all_metrics: List[Dict] = []
    fitted: Dict[str, object] = {}
    nested_probas: Dict[str, np.ndarray] = {}

    for name, (clf, grid) in _build_models().items():
        if verbose:
            print(f"\n🔄 {name}: GridSearchCV ({inner_cv.n_splits}-fold theo subject) + nested CV...")
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("symptom", SymptomWeights(weights=VN_SYMPTOM_WEIGHT, columns=list(X.columns))),
            ("clf",     clf),
        ])
        try:
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_cv, n_jobs=-1)
            gs.fit(X_train, y_train, groups=g_train)
            oof = _nested_cv_proba(pipe, grid, X, y, groups)
        except Exception as e:
            log.warning("%s thất bại: %s", name, e)
            if verbose:
                print(f"   ❌ {name}: {e}")
            continue

        best = gs.best_estimator_
        y_proba = best.predict_proba(X_test)[:, 1]
        metrics = _evaluate(y_test, (y_proba >= 0.5).astype(int), y_proba, name)
        metrics["cv_roc_auc"] = float(gs.best_score_)
        metrics["best_params"] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        nested = _evaluate(y, (oof >= 0.5).astype(int), oof, name)
        metrics["nested_cv"] = {k: v for k, v in nested.items() if k not in ("model", "report")}
        all_metrics.append(metrics)
        fitted[name] = best
        nested_probas[name] = oof

        if verbose:
            n = metrics["nested_cv"]
            print(f"   Inner CV-AUC={metrics['cv_roc_auc']:.4f} | Test: AUC={metrics['roc_auc']:.4f} "
                  f"Sen={metrics['sensitivity']:.4f} Spe={metrics['specificity']:.4f} | "
                  f"Nested CV: AUC={n['roc_auc']:.4f} Sen={n['sensitivity']:.4f} "
                  f"Spe={n['specificity']:.4f} | {metrics['best_params']}")

    if not all_metrics:
        raise RuntimeError("Tất cả model đều thất bại khi huấn luyện.")

    by_name = {m["model"]: m for m in all_metrics}
    decision_threshold = 0.5
    svm_calib = None
    if "SVM" in nested_probas:
        t_svm, svm_calib = _calibrate_threshold(y.values, nested_probas["SVM"])
        if svm_calib.get("feasible"):
            oof = nested_probas["SVM"]
            nested_cal = _evaluate(y, (oof >= t_svm).astype(int), oof, "SVM")
            by_name["SVM"]["nested_cv"] = {
                k: v for k, v in nested_cal.items() if k not in ("model", "report")
            }
            by_name["SVM"]["decision_threshold"] = round(t_svm, 4)
            by_name["SVM"]["threshold_calibration"] = svm_calib
            if verbose:
                print(f"\n🎯 SVM threshold={t_svm:.3f} → nested Spe="
                      f"{nested_cal['specificity']:.3f} Sen={nested_cal['sensitivity']:.3f}")

    collapsed = (
        deploy_model in by_name
        and by_name[deploy_model]["nested_cv"]["specificity"] < 0.2
    )
    if deploy_model and deploy_model in fitted and not collapsed:
        best_result = by_name[deploy_model]
        best_pipeline = fitted[deploy_model]
        decision_threshold = float(best_result.get("decision_threshold", 0.5))
        if verbose:
            print(f"\n📌 Deploy: {deploy_model} (threshold={decision_threshold})")
    else:
        best_result = max(all_metrics, key=lambda m: m["nested_cv"]["roc_auc"])
        best_pipeline = fitted[best_result["model"]]
        decision_threshold = 0.5
        if verbose and collapsed:
            print(f"\n📌 {deploy_model} specificity "
                  f"{by_name[deploy_model]['nested_cv']['specificity']:.3f} — "
                  f"deploy {best_result['model']} thay thế")

    comp_rows = [{
        "Model"      : m["model"],
        "Accuracy"   : round(m["accuracy"],    4),
        "Precision"  : round(m["precision"],   4),
        "Recall"     : round(m["recall"],      4),
        "F1"         : round(m["f1"],          4),
        "ROC-AUC"    : round(m["roc_auc"],     4),
        "Sensitivity": round(m["sensitivity"], 4),
        "Specificity": round(m["specificity"], 4),
        "Inner_CV_ROC-AUC"    : round(m["cv_roc_auc"], 4),
        "NestedCV_Accuracy"   : round(m["nested_cv"]["accuracy"],    4),
        "NestedCV_F1"         : round(m["nested_cv"]["f1"],          4),
        "NestedCV_ROC-AUC"    : round(m["nested_cv"]["roc_auc"],     4),
        "NestedCV_Sensitivity": round(m["nested_cv"]["sensitivity"], 4),
        "NestedCV_Specificity": round(m["nested_cv"]["specificity"], 4),
        "Decision_Threshold": m.get("decision_threshold", 0.5),
        "Best_Params": str(m["best_params"]),
    } for m in all_metrics]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(COMPARISON_CSV_PATH, index=False)
    if verbose:
        print(f"\n📊 Bảng so sánh:\n{comp_df.drop(columns='Best_Params').T.to_string(header=False)}")
        print(f"💾 {COMPARISON_CSV_PATH}")

    _save_plots(y, nested_probas, best_result["nested_cv"]["confusion_matrix"],
                best_result["model"], _RESULTS_DIR)

    split_info = {
        "train_size": int(len(y_train)), "test_size": int(len(y_test)),
        "train_subjects": int(g_train.nunique()),
        "test_subjects": int(groups.iloc[test_idx].nunique()),
        "strategy": "StratifiedGroupKFold (subject-wise)",
    }
    try:
        import sklearn as _sk
        _sklearn_ver = _sk.__version__
    except Exception:
        _sklearn_ver = None
    bundle = {
        "pipeline"     : best_pipeline,
        "model_name"   : best_result["model"],
        "feature_names": list(X.columns),
        "metrics"      : {k: v for k, v in best_result.items() if k != "report"},
        "comparison"   : comp_rows,
        "dataset_type" : dataset_type,
        "split"        : split_info,
        "transfer"     : transfer,
        "transfer_info": transfer.info(),
        "transfer_direction": transfer_direction,
        "principle"    : 19,
        "decision_threshold": decision_threshold,
        "clinical_profile": CLINICAL_PROFILE,
        "svm_threshold_calibration": svm_calib,
        "sklearn_version": _sklearn_ver,
    }
    joblib.dump(bundle, PARKINSON_MODEL_PATH)
    if verbose:
        print(f"\n✅ Deploy model: {best_result['model']} "
              f"(nested-CV AUC={best_result['nested_cv']['roc_auc']:.4f}, "
              f"test AUC={best_result['roc_auc']:.4f})")
        print(f"💾 {PARKINSON_MODEL_PATH}")
        print(f"💾 {_TRANSFER_PATH}")

    return TrainResult(
        model_name       = best_result["model"],
        accuracy         = best_result["accuracy"],
        precision        = best_result["precision"],
        recall           = best_result["recall"],
        f1               = best_result["f1"],
        roc_auc          = best_result["roc_auc"],
        sensitivity      = best_result["sensitivity"],
        specificity      = best_result["specificity"],
        cv_roc_auc       = best_result["cv_roc_auc"],
        train_size       = split_info["train_size"],
        test_size        = split_info["test_size"],
        train_subjects   = split_info["train_subjects"],
        test_subjects    = split_info["test_subjects"],
        model_path       = str(PARKINSON_MODEL_PATH),
        report           = best_result["report"],
        confusion_matrix = best_result["confusion_matrix"],
        best_params      = best_result["best_params"],
        nested_cv        = best_result["nested_cv"],
        comparison       = comp_rows,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 6 — INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def load_parkinson_bundle() -> Dict:
    """Tải model bundle từ disk."""
    if not PARKINSON_MODEL_PATH.exists():
        raise FileNotFoundError("Parkinson model is not trained yet.")
    return joblib.load(PARKINSON_MODEL_PATH)


def is_model_trained() -> bool:
    return PARKINSON_MODEL_PATH.exists()


def get_model_info() -> Dict:
    """Thông tin model đã train (tên, metrics, bảng so sánh, transfer, cách chia dữ liệu)."""
    b = load_parkinson_bundle()
    return {
        "model": b["model_name"],
        "dataset_type": b.get("dataset_type"),
        "n_features": len(b["feature_names"]),
        "metrics": json_safe(b.get("metrics", {})),
        "comparison": json_safe(b.get("comparison", [])),
        "split": b.get("split"),
        "transfer": json_safe(b.get("transfer_info") or (
            b["transfer"].info() if b.get("transfer") is not None else None
        )),
        "transfer_direction": b.get("transfer_direction", "en_to_vn"),
        "principle": b.get("principle", 19),
        "decision_threshold": b.get("decision_threshold", 0.5),
        "clinical_profile": b.get("clinical_profile", CLINICAL_PROFILE),
        "svm_threshold_calibration": json_safe(b.get("svm_threshold_calibration")),
        "sklearn_version": b.get("sklearn_version"),
    }


def build_model_input(audio_feats: Dict[str, float], bundle: Dict) -> pd.DataFrame:
    """Ánh xạ đặc trưng audio sang đúng thứ tự cột model đã train. Cột thiếu → NaN (imputer)."""
    feat_names = bundle["feature_names"]
    uci_names = set(_AUDIO_TO_UCI.values()) | {"pitch_range"}
    if uci_names & set(feat_names):
        source = {uci: audio_feats.get(a, np.nan) for a, uci in _AUDIO_TO_UCI.items()}
        hi, lo = audio_feats.get("f0_max"), audio_feats.get("f0_min")
        span = audio_feats.get("f0_range")
        if span is None or not math.isfinite(float(span)):
            span = (hi - lo) if hi is not None and lo is not None else np.nan
        source["pitch_range"] = span
    else:
        source = audio_feats
    return pd.DataFrame([{c: source.get(c, np.nan) for c in feat_names}], columns=feat_names)


def json_safe(v):
    """NaN/Inf → None, numpy → Python (JSON chuẩn không có NaN)."""
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    return v


def _round(v: Optional[float], nd: int) -> Optional[float]:
    return round(float(v), nd) if v is not None and math.isfinite(float(v)) else None


def _features_summary(f: Dict[str, float]) -> Dict[str, Optional[float]]:
    """MFCC + jitter + shimmer (nguyên lý 19) cùng F0/HNR."""
    summary = {
        "f0_mean"      : _round(f.get("f0_mean"), 2),
        "f0_std"       : _round(f.get("f0_std"), 2),
        "jitter_local" : _round(f.get("jitter_local"), 6),
        "shimmer_local": _round(f.get("shimmer_local"), 6),
        "mfcc_1_mean"  : _round(f.get("mfcc_1_mean"), 3),
        "mfcc_2_mean"  : _round(f.get("mfcc_2_mean"), 3),
        "hnr"          : _round(f.get("hnr"), 2),
        "nhr"          : _round(f.get("nhr"), 6),
        "voiced_ratio" : _round(f.get("voiced_ratio"), 3),
        "duration_sec" : _round(f.get("duration_sec"), 2),
    }
    return summary


def _quality_warnings(f: Dict[str, float]) -> List[str]:
    warns = []
    if f.get("duration_sec", 0) < 1.0:
        warns.append("Đoạn ghi âm quá ngắn (< 1 giây) — nên nói 'Aaaa' kéo dài 3–5 giây.")
    if f.get("voiced_ratio", 0) < 0.3 or not math.isfinite(f.get("jitter_local", float("nan"))):
        warns.append("Không phát hiện đủ đoạn hữu thanh ổn định — kết quả kém tin cậy. "
                     "Hãy ngân nguyên âm /a/ đều giọng trong môi trường yên tĩnh.")
    return warns


def _audio_info(audio_path, feats: Dict[str, float]) -> Dict:
    try:
        original_sr = int(librosa.get_samplerate(str(audio_path)))
    except Exception:
        original_sr = None
    return {
        "duration_sec": _round(feats.get("duration_sec"), 2),
        "sample_rate": SR,
        "original_sample_rate": original_sr,
    }


def predict_parkinson(
    audio_path: str | Path,
    bundle: Optional[Dict] = None,
    use_transfer: bool = True,
) -> Dict:
    """
    Suy luận Parkinson từ file audio (Flask + Raspberry Pi / INMP441).

    Praat MDVP + pitch_range → CORAL (nếu use_transfer) → pipeline → ngưỡng quyết định.
    """
    if bundle is None:
        bundle = load_parkinson_bundle()
    pipeline = bundle["pipeline"]
    thr = float(bundle.get("decision_threshold", 0.5))

    audio_feats = extract_features_from_file(audio_path)
    X_input = build_model_input(audio_feats, bundle)

    transfer = bundle.get("transfer")
    transfer_applied = False
    direction = bundle.get("transfer_direction") or getattr(transfer, "direction", None)
    if transfer is None and _TRANSFER_PATH.exists():
        try:
            transfer = joblib.load(_TRANSFER_PATH)
            direction = direction or getattr(transfer, "direction", None)
        except Exception:
            transfer = None
    # en_to_vn: model đã học trên miền VN → input VN raw.
    # vn_to_en / legacy: map VN→EN lúc suy luận (ablation checkbox).
    if use_transfer and transfer is not None and getattr(transfer, "fitted_target", False):
        if direction == "en_to_vn":
            transfer_applied = True  # domain matched at train
        else:
            X_input = transfer.transform_df(X_input)
            transfer_applied = True

    proba = float(pipeline.predict_proba(X_input)[0][1])
    label = "Parkinson" if proba >= thr else "Control"

    return {
        "prediction"      : label,
        "probability"     : round(proba, 4),
        "model"           : bundle["model_name"],
        "risk_pct"        : round(proba * 100, 2),
        "decision_threshold": thr,
        "features_summary": _features_summary(audio_feats),
        "audio_info"      : _audio_info(audio_path, audio_feats),
        "warnings"        : _quality_warnings(audio_feats),
        "transfer_applied": transfer_applied,
        "transfer_direction": direction or "none",
        "use_transfer"    : use_transfer,
        "transfer"        : json_safe(transfer.info() if transfer is not None else None),
        "clinical_profile": bundle.get("clinical_profile", CLINICAL_PROFILE),
        "model_metrics"   : json_safe({k: bundle.get("metrics", {}).get("nested_cv", {}).get(k)
                                        for k in ("roc_auc", "sensitivity", "specificity")}),
        "disclaimer"      : DISCLAIMER_EN,
        "disclaimer_vi"   : DISCLAIMER_VI,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  BACKWARD COMPAT — screen_parkinson() cho /api/parkinson/screen
# ══════════════════════════════════════════════════════════════════════════════

def _risk_level(risk_pct: float) -> Tuple[str, str]:
    if risk_pct >= 60:
        return ("⚠️ Nguy cơ cao",
                "Phát hiện nhiều dấu hiệu bất thường. Khuyến nghị tham khảo bác sĩ chuyên khoa thần kinh.")
    if risk_pct >= 30:
        return ("🔶 Nguy cơ trung bình",
                "Một số đặc trưng giọng nói bất thường nhẹ. Nên theo dõi định kỳ và tham vấn bác sĩ.")
    return ("✅ Nguy cơ thấp",
            "Giọng nói trong phạm vi bình thường. Không phát hiện dấu hiệu Parkinson rõ rệt.")


def screen_parkinson(audio_path) -> Dict:
    """
    Điểm vào cho /api/parkinson/screen.

    Model ML đã train → predict_parkinson. Chưa train (hoặc lỗi model) → rule-based theo ngưỡng MDVP.
    """
    if is_model_trained():
        try:
            result = predict_parkinson(audio_path)
            level_vi, advice = _risk_level(result["risk_pct"])
            return {
                **result,
                "risk_score"   : result["risk_pct"],
                "risk_level_vi": level_vi,
                "advice"       : advice,
                "features"     : result["features_summary"],
            }
        except Exception as e:
            log.warning("ML Parkinson predict lỗi, dùng rule-based: %s", e)

    return _rule_based_screen(audio_path)


def _rule_based_screen(audio_path) -> Dict:
    """
    Rule-based screening dựa trên ngưỡng bệnh lý MDVP (Kay Elemetrics):
    Jitter local 1.04%, Shimmer local 3.81%, NHR 0.19; HNR < 20 dB được coi là giảm.
    """
    feats = extract_features_from_file(audio_path)
    indicators: List[Dict] = []
    risk_score = 0.0

    def _add(feature, detail, severity, weight):
        indicators.append({"feature": feature, "detail": detail,
                           "severity": severity, "weight": weight})
        return weight

    jit, shim = feats.get("jitter_local", np.nan), feats.get("shimmer_local", np.nan)
    hnr, nhr = feats.get("hnr", np.nan), feats.get("nhr", np.nan)

    if jit > 0.0208:
        risk_score += _add("Jitter cao", f"Jitter = {jit*100:.2f}% (ngưỡng MDVP 1.04%)", "cao", 0.25)
    elif jit > 0.0104:
        risk_score += _add("Jitter vượt ngưỡng", f"Jitter = {jit*100:.2f}%", "trung bình", 0.15)

    if shim > 0.0762:
        risk_score += _add("Shimmer cao", f"Shimmer = {shim*100:.2f}% (ngưỡng MDVP 3.81%)", "cao", 0.25)
    elif shim > 0.0381:
        risk_score += _add("Shimmer vượt ngưỡng", f"Shimmer = {shim*100:.2f}%", "trung bình", 0.15)

    if hnr < 12:
        risk_score += _add("HNR rất thấp — giọng khàn/thở", f"HNR = {hnr:.1f} dB (bình thường > 20 dB)",
                           "cao", 0.25)
    elif hnr < 20:
        risk_score += _add("HNR thấp", f"HNR = {hnr:.1f} dB", "trung bình", 0.15)

    if nhr > 0.19:
        risk_score += _add("Tỷ lệ nhiễu/hài cao (NHR)", f"NHR = {nhr:.3f} (ngưỡng MDVP 0.19)",
                           "trung bình", 0.15)

    risk_score = min(risk_score, 1.0)
    risk_pct = round(risk_score * 100, 1)
    level_vi, advice = _risk_level(risk_pct)

    return {
        "prediction"      : "Parkinson" if risk_pct >= 60 else "Control",
        "probability"     : round(risk_score, 4),
        "risk_score"      : risk_pct,
        "risk_pct"        : risk_pct,
        "risk_level_vi"   : level_vi,
        "advice"          : advice,
        "indicators"      : indicators,
        "model"           : "Rule-based (chưa train ML)",
        "features"        : json_safe({k: round(v, 6) for k, v in feats.items()}),
        "features_summary": _features_summary(feats),
        "audio_info"      : _audio_info(audio_path, feats),
        "warnings"        : _quality_warnings(feats),
        "disclaimer"      : DISCLAIMER_EN,
        "disclaimer_vi"   : DISCLAIMER_VI,
    }
