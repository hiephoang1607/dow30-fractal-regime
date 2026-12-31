"""Cấu hình toàn cục cho dự án Dow Jones 30 Fractal."""
import os
import random
from pathlib import Path
import numpy as np

# Đường dẫn dự án
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FIGURES_DIR = BASE_DIR / "figures"

# Cấu hình thị trường & múi giờ
DEFAULT_TIMEZONE = "America/New_York"
TRADING_DAYS_PER_YEAR = 252
# Cổ phiếu Mỹ không có biên độ giá ngày cố định. Ngưỡng này chỉ để đánh dấu các phiên cần
# kiểm tra lại (lỗi chia tách, spin-off), không phải giới hạn của sàn.
EXTREME_DAILY_RETURN = 0.25

# Cấu hình Random Seed cố định
RANDOM_SEED = 42

class Settings:
    BASE_DIR: Path = BASE_DIR
    RAW_DATA_DIR: Path = RAW_DATA_DIR
    INTERIM_DATA_DIR: Path = INTERIM_DATA_DIR
    PROCESSED_DATA_DIR: Path = PROCESSED_DATA_DIR
    FIGURES_DIR: Path = FIGURES_DIR
    TIMEZONE: str = DEFAULT_TIMEZONE
    SEED: int = RANDOM_SEED
    TRADING_DAYS: int = TRADING_DAYS_PER_YEAR
    EXTREME_RETURN: float = EXTREME_DAILY_RETURN

SETTINGS = Settings()

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định random seed cho tính toán tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[] Random seed fixed to: {seed}")
