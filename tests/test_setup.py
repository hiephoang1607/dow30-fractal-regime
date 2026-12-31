"""Bài kiểm thử tự động xác minh cấu hình Giai đoạn 0."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
from src.config import SETTINGS, set_seed

def test_directories_exist():
    """Kiểm tra sự tồn tại của các thư mục quan trọng."""
    assert SETTINGS.RAW_DATA_DIR.exists()
    assert SETTINGS.INTERIM_DATA_DIR.exists()
    assert SETTINGS.PROCESSED_DATA_DIR.exists()

def test_seed_reproducibility():
    """Kiểm tra tính tái lập của random seed."""
    set_seed(42)
    a = np.random.randn(5)
    set_seed(42)
    b = np.random.randn(5)
    np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
