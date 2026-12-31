"""
Unit tests kiểm thử logic xử lý Corporate Actions và lợi suất bất thường.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
import numpy as np

from src.corp_actions import (
    cash_dividend_factor,
    stock_dividend_split_factor,
    terp_rights_factor,
    calculate_daily_adj_factor,
    flag_extreme_returns
)

def test_cash_dividend_factor():
    # Giá 50k, cổ tức 2k -> factor = (50 - 2) / 50 = 0.96
    factor = cash_dividend_factor(50000, 2000)
    assert pytest.approx(factor, 0.0001) == 0.96

def test_stock_dividend_split_factor():
    # Chia thưởng 20% (0.2) -> factor = 1 / 1.2 = 0.8333...
    factor = stock_dividend_split_factor(0.2)
    assert pytest.approx(factor, 0.0001) == 1.0 / 1.2

def test_terp_rights_factor():
    # Giá 30k, phát hành 10k tỉ lệ 1:1 (1.0) -> TERP = (30 + 10)/2 = 20k -> factor = 20/30 = 0.6666...
    factor = terp_rights_factor(30000, 10000, 1.0)
    assert pytest.approx(factor, 0.0001) == 20000 / 30000

def test_calculate_daily_adj_factor():
    df = pd.DataFrame({
        "symbol": ["NVDA", "NVDA"],
        "date": ["2024-01-01", "2024-01-02"],
        "close": [20.0, 25.0],
        "adj_close": [16.0, 20.0]
    })
    res = calculate_daily_adj_factor(df)
    assert "adj_factor" in res.columns
    np.testing.assert_allclose(res["adj_factor"].values, [0.8, 0.8])

def test_flag_extreme_returns():
    df = pd.DataFrame({
        "symbol": ["AAPL", "AAPL", "AAPL"],
        "return": [0.01, 0.08, -0.02]  # 0.08 vượt ngưỡng 7%
    })
    flagged = flag_extreme_returns(df, threshold=0.07)
    assert len(flagged) == 1
    assert flagged.iloc[0]["return"] == 0.08


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))