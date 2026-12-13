"""
Kit transfer miền — CORAL (Correlation Alignment).

Train: ánh xạ đặc trưng EN (UCI) → phân bố VN (FLEURS / speech) rồi học classifier.
Predict: giọng VN đã cùng miền → không cần map lại (direction=en_to_vn).

Ablation cũ (vn_to_en): map VN → EN lúc suy luận vẫn hỗ trợ qua transform().
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_EPS = 1e-5

# Cột tỉ lệ — log1p trước CORAL cho ổn định số học
_LOG_SCALE_HINTS = ("Jitter", "Shimmer", "NHR", "RAP", "PPQ", "DDP", "APQ", "DDA")


def _cov(X: np.ndarray) -> np.ndarray:
    n = max(X.shape[0], 2)
    C = np.cov(X, rowvar=False)
    if C.ndim == 0:
        C = np.array([[float(C)]])
    return C + np.eye(C.shape[0]) * _EPS


def _matmul_sqrt(C: np.ndarray, inv: bool = False) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    w = np.clip(w, _EPS, None)
    w = 1.0 / np.sqrt(w) if inv else np.sqrt(w)
    return (V * w) @ V.T


class FeatureTransferKit:
    """
    CORAL hai chiều:
      transform()                 : VN → EN  (legacy / ablation)
      transform_source_to_target(): EN → VN  (train domain conversion)
    """

    def __init__(self, skip_columns: Sequence[str] | None = None, use_log_scale: bool = True):
        self.feature_names: List[str] = []
        self.skip_columns: List[str] = list(skip_columns or [])
        self.use_log_scale = use_log_scale
        self._align_idx: List[int] = []
        self._log_idx: List[int] = []
        self.mu_src: Optional[np.ndarray] = None
        self.mu_tgt: Optional[np.ndarray] = None
        self.A: Optional[np.ndarray] = None          # Ct^{-1/2} Cs^{1/2}  (tgt→src)
        self.A_inv: Optional[np.ndarray] = None      # Cs^{-1/2} Ct^{1/2}  (src→tgt)
        self.fitted_target: bool = False
        self.n_source: int = 0
        self.n_target: int = 0
        self.alignment_metrics: Dict = {}
        self.direction: str = "none"  # en_to_vn | vn_to_en | none

    def fit_source(self, X: pd.DataFrame | np.ndarray, feature_names: Sequence[str] | None = None):
        X_df = self._as_df(X, feature_names)
        self.feature_names = list(X_df.columns)
        self._align_idx = [i for i, n in enumerate(self.feature_names) if n not in self.skip_columns]
        if not self._align_idx:
            raise ValueError("Transfer kit: không còn cột nào để align.")
        self._log_idx = [
            j for j, i in enumerate(self._align_idx)
            if self.use_log_scale and any(h in self.feature_names[i] for h in _LOG_SCALE_HINTS)
        ]
        Xs = self._prep(self._impute(X_df.values.astype(float))[:, self._align_idx])
        self._Xs_align = Xs
        self.mu_src = Xs.mean(axis=0)
        self._Cs_sqrt = _matmul_sqrt(_cov(Xs), inv=False)
        self._Cs_inv_sqrt = _matmul_sqrt(_cov(Xs), inv=True)
        self.n_source = len(Xs)
        self.mu_tgt = self.mu_src.copy()
        self.A = np.eye(len(self._align_idx))
        self.A_inv = np.eye(len(self._align_idx))
        self.fitted_target = False
        self.direction = "none"
        return self

    def fit_target(self, X: pd.DataFrame | np.ndarray):
        if self.mu_src is None:
            raise RuntimeError("Gọi fit_source() trước fit_target().")
        X_df = self._as_df(X, self.feature_names)
        Xt = self._prep(self._impute(X_df[self.feature_names].values.astype(float))[:, self._align_idx])
        if len(Xt) < 2:
            log.warning("Transfer kit: <2 mẫu VN — giữ identity.")
            return self
        self.mu_tgt = Xt.mean(axis=0)
        Ct = _cov(Xt)
        Ct_inv_sqrt = _matmul_sqrt(Ct, inv=True)
        Ct_sqrt = _matmul_sqrt(Ct, inv=False)
        self.A = Ct_inv_sqrt @ self._Cs_sqrt          # VN → EN
        self.A_inv = self._Cs_inv_sqrt @ Ct_sqrt      # EN → VN
        self.n_target = len(Xt)
        self.fitted_target = True
        self.direction = "en_to_vn"
        before = float(np.linalg.norm(self.mu_tgt - self.mu_src))
        Xs = getattr(self, "_Xs_align", None)
        if Xs is not None:
            Xs_aligned = (Xs - self.mu_src) @ self.A_inv + self.mu_tgt
            after = float(np.linalg.norm(Xs_aligned.mean(axis=0) - self.mu_tgt))
        else:
            after = 0.0
        Xt_to_en = (Xt - self.mu_tgt) @ self.A + self.mu_src
        after_vn2en = float(np.linalg.norm(Xt_to_en.mean(axis=0) - self.mu_src))
        self.alignment_metrics = {
            "mean_distance_before": round(before, 6),
            "mean_distance_after_en_to_vn": round(after, 6),
            "mean_distance_after_vn_to_en": round(after_vn2en, 6),
            "mean_distance_after": round(after, 6),
            "reduction_ratio": round(after / before, 4) if before > 0 else None,
            "n_log_scaled": len(self._log_idx),
        }
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """VN → EN (ablation / legacy)."""
        return self._apply(X, src_to_tgt=False)

    def transform_source_to_target(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """EN → VN — dùng lúc train."""
        return self._apply(X, src_to_tgt=True)

    def transform_df(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.transform(X), columns=self.feature_names, index=X.index)

    def transform_source_to_target_df(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            self.transform_source_to_target(X), columns=self.feature_names, index=X.index
        )

    def _apply(self, X, src_to_tgt: bool) -> np.ndarray:
        if self.mu_src is None:
            raise RuntimeError("Transfer kit chưa fit_source().")
        X_df = self._as_df(X, self.feature_names)
        raw = X_df[self.feature_names].values.astype(float)
        mask = ~np.isfinite(raw)
        filled = self._impute(raw)
        out = filled.copy()
        if self.fitted_target:
            idx = self._align_idx
            block = self._prep(filled[:, idx])
            if src_to_tgt:
                mapped = (block - self.mu_src) @ self.A_inv + self.mu_tgt
            else:
                mapped = (block - self.mu_tgt) @ self.A + self.mu_src
            out[:, idx] = self._unprep(mapped)
        out[mask] = np.nan
        return out

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        for j in self._log_idx:
            X[:, j] = np.log1p(np.clip(X[:, j], 0.0, None))
        return X

    def _unprep(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        for j in self._log_idx:
            X[:, j] = np.expm1(np.clip(X[:, j], -20.0, 20.0))
            X[:, j] = np.clip(X[:, j], 0.0, None)
        return X

    def info(self) -> Dict:
        return {
            "method": "CORAL",
            "direction": self.direction,
            "fitted_target": self.fitted_target,
            "n_source": self.n_source,
            "n_target": self.n_target,
            "n_features": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "skip_columns": list(self.skip_columns),
            "use_log_scale": self.use_log_scale,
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
    max_files: int = 80,
    min_voiced_ratio: float = 0.25,
) -> Optional[pd.DataFrame]:
    """
    Trích đặc trưng từ wav giọng Việt → cột UCI.
    Ưu tiên file hữu thanh (voiced_ratio) — gần nguyên âm /a/ hơn đọc câu.
    """
    audio_ext = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
    paths: List[Path] = []
    for d in speech_dirs:
        if not d or not Path(d).exists():
            continue
        d = Path(d)
        paths.extend(sorted(p for p in d.rglob("*") if p.suffix.lower() in audio_ext))
    # Ưu tiên FLEURS / pronunciation_demo trước wav speech linh tinh
    def _rank(p: Path) -> tuple:
        s = str(p).lower()
        pri = 0 if "hf_fleurs" in s else 1 if "pronunciation" in s else 2
        return (pri, str(p))

    paths = sorted(set(paths), key=_rank)
    if not paths:
        return None

    scored: List[tuple] = []
    for p in paths[: max_files * 3]:
        try:
            feats = extract_fn(p)
        except Exception as e:
            log.warning("Transfer calibration bỏ qua %s: %s", p.name, e)
            continue
        vr = float(feats.get("voiced_ratio") or 0.0)
        if vr < min_voiced_ratio:
            continue
        row = {uci: feats.get(audio, np.nan) for audio, uci in audio_to_uci.items()}
        if "pitch_range" in feature_names:
            row["pitch_range"] = feats.get("f0_range", np.nan)
        scored.append((vr, row))
        if len(scored) >= max_files:
            break

    if len(scored) < 2:
        return None
    scored.sort(key=lambda t: -t[0])
    rows = [r for _, r in scored[:max_files]]
    return pd.DataFrame(rows).reindex(columns=list(feature_names))
