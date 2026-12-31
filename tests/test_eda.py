"""
Unit tests kiểm thử logic tính Stylized Facts, Stationarity, và Volume Profile.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
import numpy as np
from src.eda import (
    compute_stylized_facts,
    check_stationarity,
    compute_volume_profile
)


def test_compute_stylized_facts():
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0, 0.01, 1000))
    facts = compute_stylized_facts(returns)

    assert facts["count"] == 1000
    assert abs(facts["skewness"]) < 0.2
    assert abs(facts["excess_kurtosis"]) < 0.5


def test_check_stationarity():
    np.random.seed(42)
    stationary_series = pd.Series(np.random.normal(0, 1, 200))
    res = check_stationarity(stationary_series)

    assert res["adf_is_stationary"] is True


def test_compute_volume_profile():
    df = pd.DataFrame({
        "close": [10.0, 10.0, 10.0, 20.0, 30.0],
        "volume": [1000, 1000, 1000, 100, 100]
    })
    prof = compute_volume_profile(df, price_col="close", vol_col="volume", n_bins=10, va_pct=0.70)

    assert prof["poc_price"] == pytest.approx(10.0, abs=2.0)
    assert prof["vah_price"] >= prof["poc_price"]
    assert prof["val_price"] <= prof["poc_price"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))