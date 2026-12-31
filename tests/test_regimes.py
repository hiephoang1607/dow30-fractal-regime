"""
Unit tests kiểm thử logic Lunde-Timmermann labeling, Causal Filtered HMM, Baseline, và Evaluation.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
import numpy as np
from src.regimes import (
    lunde_timmermann_labels,
    GaussianHMMRegimeDetector,
    RuleBasedMA200Baseline,
    evaluate_regime_predictions,
    compute_regime_stats
)


def test_lunde_timmermann_labels():
    prices = pd.Series([100, 125, 130, 100, 95, 75, 80, 105, 110])
    labels = lunde_timmermann_labels(prices, trend_threshold=0.20)

    assert len(labels) == len(prices)
    assert set(labels.unique()).issubset({0, 1, 2})


def test_gaussian_hmm_causal_filtered():
    np.random.seed(42)
    # Tạo dữ liệu giả lập 3 cụm trạng thái
    r_bear = np.random.normal(-0.02, 0.02, 100)
    r_side = np.random.normal(0.00, 0.005, 100)
    r_bull = np.random.normal(0.02, 0.01, 100)

    returns = np.concatenate([r_bear, r_side, r_bull])
    vols = np.abs(returns) * np.sqrt(252) + 0.1
    hursts = np.random.uniform(0.4, 0.6, 300)

    X = np.column_stack([returns, vols, hursts])

    detector = GaussianHMMRegimeDetector(n_components=3, random_state=42)
    detector.fit(X, return_col_idx=0)

    probs = detector.predict_proba(X)
    preds = detector.predict(X)

    assert probs.shape == (300, 3)
    assert len(preds) == 300
    # Tổng xác suất mỗi dòng phải bằng 1
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_rule_based_ma200_baseline():
    prices = pd.Series(
        [1, 2, 3, 4, 5, 4, 3, 2],
        index=pd.date_range("2024-01-01", periods=8, freq="D")
    )
    baseline = RuleBasedMA200Baseline(window=3, slope_window=1)

    predictions = baseline.predict(prices)
    expected = pd.Series([1, 1, 1, 2, 2, 1, 0, 0], index=prices.index)

    pd.testing.assert_series_equal(predictions, expected)


def test_evaluate_regime_predictions():
    y_true = pd.Series([0, 0, 1, 1, 2, 2, 2, 1, 0, 2])
    y_pred = pd.Series([0, 0, 1, 1, 2, 2, 1, 1, 0, 2])

    res = evaluate_regime_predictions(y_true, y_pred, model_name="Test_Model")

    assert res["accuracy"] >= 0.8
    assert "accuracy_ci_95" in res
    assert "macro_f1" in res
    assert res["confusion_matrix"].shape == (3, 3)


def test_compute_regime_stats():
    df = pd.DataFrame({
        "return": [0.01, -0.02, 0.02, 0.00, -0.01, 0.03],
        "volatility": [0.15, 0.25, 0.12, 0.10, 0.20, 0.14],
        "regime": [2, 0, 2, 1, 0, 2]
    })
    stats_df = compute_regime_stats(df, regime_col="regime")

    assert len(stats_df) == 3
    assert "annualized_return" in stats_df.columns
    assert "annualized_volatility" in stats_df.columns

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
