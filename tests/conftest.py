"""Pytest Fixtures & Setup."""
import pytest
import pandas as pd
import numpy as np
from src.config import SETTINGS, set_seed

@pytest.fixture(autouse=True)
def run_around_tests():
    """Tự động reset random seed trước mỗi test case."""
    set_seed(SETTINGS.SEED)
    yield

@pytest.fixture
def sample_daily_data():
    """Tạo dữ liệu giả lập daily cho kiểm thử."""
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    np.random.seed(SETTINGS.SEED)
    price = 100 * np.exp(np.random.normal(0, 0.01, size=100).cumsum())
    df = pd.DataFrame({
        "open": price * (1 + np.random.uniform(-0.005, 0.005, 100)),
        "high": price * (1 + np.random.uniform(0.001, 0.01, 100)),
        "low": price * (1 - np.random.uniform(0.001, 0.01, 100)),
        "close": price,
        "volume": np.random.randint(1000, 10000, 100)
    }, index=dates)
    return df
