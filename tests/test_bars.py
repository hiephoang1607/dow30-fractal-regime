"""
Unit tests kiểm thử logic dựng Volume Bars và Dollar Bars.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd

from src.bars import construct_volume_bars, construct_dollar_bars, calculate_dynamic_thresholds


def test_construct_volume_bars():
    times = pd.date_range("2024-01-01 09:00", periods=10, freq="1min")
    df = pd.DataFrame({
        "time": times,
        "close": [10.0] * 10,
        "volume": [100] * 10  # Tổng volume = 1000
    })

    # Ngưỡng 250 -> Dự kiến tạo 4 bars (1000 / 250)
    bars = construct_volume_bars(df, volume_per_bar=250)
    assert len(bars) == 4
    assert bars.iloc[0]["volume"] == 300  # 3 ticks x 100
    assert bars.iloc[0]["open"] == 10.0


def test_construct_dollar_bars():
    times = pd.date_range("2024-01-01 09:00", periods=5, freq="1min")
    df = pd.DataFrame({
        "time": times,
        "close": [10.0, 20.0, 30.0, 40.0, 50.0],
        "volume": [10, 10, 10, 10, 10]  # Dollar = [100, 200, 300, 400, 500], Tổng = 1500
    })

    # Ngưỡng 500
    bars = construct_dollar_bars(df, dollar_per_bar=500)
    assert len(bars) >= 2


def test_calculate_dynamic_thresholds():
    df_daily = pd.DataFrame({
        "close": [100.0, 100.0],
        "volume": [100000, 100000]
    })
    res = calculate_dynamic_thresholds(df_daily, target_bars_per_day=10)
    assert res["volume_threshold"] == 10000.0
    assert res["dollar_threshold"] == 1000000.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
