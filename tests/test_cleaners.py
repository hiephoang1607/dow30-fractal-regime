"""
Unit tests kiểm thử logic làm sạch giờ giao dịch và bad ticks.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd

from src.cleaners import (
    filter_trading_hours,
    remove_bad_ticks_and_duplicates,
    filter_price_spikes
)

def test_filter_trading_hours():
    df = pd.DataFrame({
        "time": pd.to_datetime([
            "2024-01-02 09:29:00",  # Trước giờ mở cửa
            "2024-01-02 09:30:00",  # Mở cửa
            "2024-01-02 12:00:00",  # Giữa phiên, không nghỉ trưa
            "2024-01-02 14:00:00",  # Giữa phiên
            "2024-01-02 16:01:00"   # Sau giờ đóng cửa
        ])
    })
    filtered = filter_trading_hours(df, time_col="time")
    assert len(filtered) == 3  # Giữ 09:30, 12:00 và 14:00

def test_remove_bad_ticks_and_duplicates():
    df = pd.DataFrame({
        "symbol": ["AAPL", "AAPL", "AAPL"],
        "time": pd.to_datetime(["2024-01-02 09:00:00", "2024-01-02 09:00:00", "2024-01-02 09:01:00"]),
        "close": [10.0, 10.0, -5.0],  # -5.0 là giá xấu
        "volume": [100, 100, 50]
    })
    cleaned = remove_bad_ticks_and_duplicates(df, time_col="time")
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["close"] == 10.0

def test_filter_price_spikes():
    df = pd.DataFrame({
        "close": [100.0, 100.5, 150.0, 100.2, 100.1]  # 150.0 là nhiễu spike
    })
    cleaned = filter_price_spikes(df, price_col="close", threshold=0.1)
    assert 150.0 not in cleaned["close"].values


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))