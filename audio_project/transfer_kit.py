"""
Kit transfer miền giọng Việt → không gian đặc trưng tiếng Anh (UCI).

Nguyên lý đề án 19: train SVM trên data UCI (Anh), lúc suy luận ánh xạ
đặc trưng ghi từ giọng Việt / INMP441 về phân bố nguồn trước khi classify.

Phương pháp: CORAL (Correlation Alignment) — chỉnh mean + covariance
của miền đích (VN) khớp miền nguồn (EN). Không cần nhãn Parkinson tiếng Việt.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_EPS = 1e-5


def _cov(X: np.ndarray) -> np.ndarray:
    """Covariance có chỉnh diag để luôn khả nghịch."""
    n = max(X.shape[0], 2)
    C = np.cov(X, rowvar=False)
    if C.ndim == 0:
        C = np.array([[float(C)]])
    return C + np.eye(C.shape[0]) * _EPS


def _matmul_sqrt(C: np.ndarray, inv: bool = False) -> np.ndarray:
    """C^{1/2} hoặc C^{-1/2} qua eigen-decomposition."""
    w, V = np.linalg.eigh(C)
    w = np.clip(w, _EPS, None)
    if inv:
        w = 1.0 / np.sqrt(w)
    else:
        w = np.sqrt(w)
    return (V * w) @ V.T


class FeatureTransferKit:
    """
    Ánh xạ X_vn → không gian X_en bằng CORAL + căn mean nguồn.

    fit_source(X_en) bắt buộc.
    fit_target(X_vn) tùy chọn — không có thì transform() = identity (vẫn chạy được).
    """

    def __init__(self, skip_columns: Sequence[str] | None = None):
        self.feature_names: List[str] = []
        self.skip_columns: List[str] = list(skip_columns or [])
        self._align_idx: List[int] = []
        self.mu_src: Optional[np.ndarray] = None
        self.mu_tgt: Optional[np.ndarray] = None
        self.A: Optional[np.ndarray] = None  # Ct^{-1/2} @ Cs^{1/2}, chỉ cột align
        self.fitted_target: bool = False
        self.n_source: int = 0
        self.n_target: int = 0
        self.alignment_metrics: Dict = {}

    def fit_source(self, X: pd.DataFrame | np.ndarray, feature_names: Sequence[str] | None = None):
        X_df = self._as_df(X, feature_names)
        self.feature_names = list(X_df.columns)
        self._align_idx = [i for i, n in enumerate(self.feature_names) if n not in self.skip_columns]
        if not self._align_idx:
            raise ValueError("Transfer kit: không còn cột nào để align.")
        Xs = self._impute(X_df.values.astype(float))[:, self._align_idx]
        self.mu_src = Xs.mean(axis=0)
        self._Cs_sqrt = _matmul_sqrt(_cov(Xs), inv=False)
        self.n_source = len(Xs)
        self.mu_tgt = self.mu_src.copy()
        self.A = np.eye(len(self._align_idx))
        self.fitted_target = False
        return self

    def fit_target(self, X: pd.DataFrame | np.ndarray):
        if self.mu_src is None:
            raise RuntimeError("Gọi fit_source() trước fit_target().")
        X_df = self._as_df(X, self.feature_names)
        Xt = self._impute(X_df[self.feature_names].values.astype(float))[:, self._align_idx]
        if len(Xt) < 2:
            log.warning("Transfer kit: <2 mẫu VN — giữ identity.")
            return self
        self.mu_tgt = Xt.mean(axis=0)
        Ct_inv_sqrt = _matmul_sqrt(_cov(Xt), inv=True)
        self.A = Ct_inv_sqrt @ self._Cs_sqrt
        self.n_target = len(Xt)
        self.fitted_target = True
        before = float(np.linalg.norm(self.mu_tgt - self.mu_src))
        aligned = (Xt - self.mu_tgt) @ self.A + self.mu_src
        after = float(np.linalg.norm(aligned.mean(axis=0) - self.mu_src))
        self.alignment_metrics = {
            "mean_distance_before": round(before, 6),
            "mean_distance_after": round(after, 6),
            "reduction_ratio": round(after / before, 4) if before > 0 else None,
        }
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.mu_src is None:
            raise RuntimeError("Transfer kit chưa fit_source().")
        X_df = self._as_df(X, self.feature_names)
        raw = X_df[self.feature_names].values.astype(float)
        mask = ~np.isfinite(raw)
        filled = self._impute(raw)
        out = filled.copy()
        if self.fitted_target:
            idx = self._align_idx
            out[:, idx] = (filled[:, idx] - self.mu_tgt) @ self.A + self.mu_src
        out[mask] = np.nan  # giữ NaN để SimpleImputer trong pipeline xử lý
        return out

    def transform_df(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = self.transform(X)
        return pd.DataFrame(arr, columns=self.feature_names, index=X.index)

    def info(self) -> Dict:
        return {
            "method": "CORAL",
            "fitted_target": self.fitted_target,
            "n_source": self.n_source,
            "n_target": self.n_target,
            "n_features": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "skip_columns": list(self.skip_columns),
            "alignment_metrics": dict(self.alignment_metrics),
        }

    @staticmethod
    def _as_df(X, feature_names) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        if feature_names is None:
            raise ValueError("Cần feature_names khi X là ndarray.")
        return pd.DataFrame(np.asarray(X), columns=list(feature_names))

    @staticmethod
    def _impute(X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        for j in range(X.shape[1]):
            col = X[:, j]
            good = np.isfinite(col)
            fill = float(np.median(col[good])) if good.any() else 0.0
            col[~good] = fill
            X[:, j] = col
        return X


def collect_vietnamese_feature_rows(
    speech_dirs: Sequence[Path],
    extract_fn,
    audio_to_uci: Dict[str, str],
    feature_names: Sequence[str],
    max_files: int = 12,
) -> Optional[pd.DataFrame]:
    """
    Trích đặc trưng từ wav giọng Việt (hoặc calibration mic) → cột UCI.

    extract_fn(path) → dict audio feats (có jitter/shimmer/MFCC…).
    """
    audio_ext = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
    paths: List[Path] = []
    for d in speech_dirs:
        if not d.exists():
            continue
        paths.extend(sorted(p for p in d.rglob("*") if p.suffix.lower() in audio_ext))
    paths = paths[:max_files]
    if not paths:
        return None

    rows = []
    for p in paths:
        try:
            feats = extract_fn(p)
        except Exception as e:
            log.warning("Transfer calibration bỏ qua %s: %s", p.name, e)
            continue
        row = {uci: feats.get(audio, np.nan) for audio, uci in audio_to_uci.items()}
        if "pitch_range" in feature_names:
            row["pitch_range"] = feats.get("f0_range", np.nan)
        rows.append(row)

    if len(rows) < 2:
        return None
    return pd.DataFrame(rows).reindex(columns=list(feature_names))
