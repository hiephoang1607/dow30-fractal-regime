"""
Unit tests kiểm thử logic tính toán 5 Volatility Estimators và Realized Volatility Benchmark.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
import numpy as np
from src.volatility import (
    close_to_close_volatility,
    parkinson_volatility,
    rogers_satchell_volatility,
    overnight_volatility,
    yang_zhang_volatility,
    evaluate_volatility_estimators
)


@pytest.fixture
def sample_ohlc_data():
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    price = 100.0 * np.exp(np.random.normal(0, 0.01, 100).cumsum())

    open_ = price * (1 + np.random.uniform(-0.003, 0.003, 100))
    high = price * (1 + np.random.uniform(0.001, 0.010, 100))
    low = price * (1 - np.random.uniform(0.001, 0.010, 100))
    close = price

    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close
    }, index=dates)


def test_volatility_estimators_non_negative(sample_ohlc_data):
    df = sample_ohlc_data
    v_c2c = close_to_close_volatility(df["close"], window=20)
    v_park = parkinson_volatility(df["high"], df["low"], window=20)
    v_rs = rogers_satchell_volatility(df["open"], df["high"], df["low"], df["close"], window=20)
    v_overnight = overnight_volatility(df["open"], df["close"], window=20)
    v_yz = yang_zhang_volatility(df["open"], df["high"], df["low"], df["close"], window=20)

    # Kiểm tra không có giá trị âm
    assert (v_c2c.dropna() >= 0).all()
    assert (v_park.dropna() >= 0).all()
    assert (v_rs.dropna() >= 0).all()
    assert (v_overnight.dropna() >= 0).all()
    assert (v_yz.dropna() >= 0).all()


def test_yang_zhang_greater_than_zero(sample_ohlc_data):
    df = sample_ohlc_data
    v_yz = yang_zhang_volatility(df["open"], df["high"], df["low"], df["close"], window=20)
    assert len(v_yz.dropna()) == 100 - 20
    assert v_yz.dropna().iloc[0] > 0.0


def test_evaluate_volatility_estimators():
    df = pd.DataFrame({
        "realized_vol_5m": [0.20, 0.22, 0.18, 0.25],
        "vol_yz_20": [0.21, 0.23, 0.17, 0.24]
    })
    eval_df = evaluate_volatility_estimators(
        df, benchmark_col="realized_vol_5m", min_observations=4, bootstrap_samples=100
    )

    assert len(eval_df) == 1
    assert "bias_mean_error" in eval_df.columns
    assert "rmse" in eval_df.columns
    assert eval_df.iloc[0]["rmse"] >= 0.0
    assert eval_df.iloc[0]["n_observations"] == 4
    assert eval_df.iloc[0]["bias_ci_lower"] <= eval_df.iloc[0]["bias_ci_upper"]
    assert eval_df.iloc[0]["rmse_ci_lower"] <= eval_df.iloc[0]["rmse_ci_upper"]


def test_evaluate_volatility_estimators_requires_minimum_observations():
    df = pd.DataFrame({
        "realized_vol_5m": np.linspace(0.1, 0.2, 30),
        "vol_yz_20": np.linspace(0.11, 0.21, 30),
    })

    eval_df = evaluate_volatility_estimators(df, bootstrap_samples=100)

    assert len(eval_df) == 1
    assert eval_df.iloc[0]["n_observations"] == 30
    assert eval_df.iloc[0]["bootstrap_method"] == "circular_moving_block"


def test_evaluate_volatility_estimators_excludes_insufficient_samples():
    df = pd.DataFrame({
        "realized_vol_5m": np.linspace(0.1, 0.2, 29),
        "vol_yz_20": np.linspace(0.11, 0.21, 29),
    })

    eval_df = evaluate_volatility_estimators(df, bootstrap_samples=100)

    assert eval_df.empty
    assert "n_observations" in eval_df.columns

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))