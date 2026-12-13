"""CORAL EN→VN: map source mean about equals target mean after adapt."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_project.transfer_kit import FeatureTransferKit  # noqa: E402


def test_en_to_vn_aligns_means():
    rng = np.random.default_rng(0)
    cols = ["a", "b", "pitch_range"]
    # EN source
    Xs = pd.DataFrame(rng.normal(0, 1, size=(40, 3)) + np.array([2.0, -1.0, 0.5]), columns=cols)
    # VN target — shifted / scaled
    Xt = pd.DataFrame(rng.normal(0, 1.5, size=(25, 3)) + np.array([-3.0, 4.0, 1.0]), columns=cols)
    kit = FeatureTransferKit(skip_columns=["pitch_range"], use_log_scale=False)
    kit.fit_source(Xs).fit_target(Xt)
    assert kit.fitted_target
    assert kit.direction == "en_to_vn"
    mapped = kit.transform_source_to_target_df(Xs)
    # pitch_range skipped — unchanged mean roughly
    np.testing.assert_allclose(mapped["a"].mean(), Xt["a"].mean(), atol=0.35)
    np.testing.assert_allclose(mapped["b"].mean(), Xt["b"].mean(), atol=0.35)
