"""
Sinh dữ liệu giả lập để kiểm thử pipeline (python run_stage1.py --mock).
Không phải dữ liệu thị trường. Daily và 1-min được sinh từ cùng một đường giá nên khớp nhau.
"""
from typing import Tuple
import numpy as np
import pandas as pd

MOCK_START_PRICES = {"DJI": 25000.0, "AAPL": 90.0, "NVDA": 60.0, "JPM": 110.0}
MAX_DAILY_LOG_MOVE = 0.065  # giữ đường giá giả lập ổn định


def _session_minutes() -> pd.TimedeltaIndex:
    # Giống Yahoo: nến 1 phút ghi theo giờ bắt đầu, từ 09:30 đến 15:59 giờ New York
    return pd.timedelta_range("09:30:00", "15:59:00", freq="1min")


def generate_mock_data(
    start: str = "2018-01-01",
    end: str = "2025-12-31",
    intraday_sessions: int = 120,
    split_symbol: str = "NVDA",
    split_date: str = "2024-06-03",
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Trả về (daily, intraday_1m) ở dạng thô: giá gốc, kèm adj_close cho daily.
    split_symbol có một lần chia tách 2:1 để kiểm tra bước điều chỉnh giá.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    minutes = _session_minutes()
    n_days, n_min = len(dates), len(minutes)
    daily_frames, intraday_frames = [], []

    for symbol, start_price in MOCK_START_PRICES.items():
        # Xu hướng và biến động đổi theo từng đoạn 60-180 phiên
        drift, vol = np.empty(n_days), np.empty(n_days)
        i = 0
        while i < n_days:
            j = i + int(rng.integers(60, 181))
            drift[i:j] = rng.choice([-0.0020, 0.0, 0.0020])
            vol[i:j] = rng.choice([0.008, 0.012, 0.018])
            i = j

        overnight = rng.normal(0.0, 0.35 * vol)
        steps = rng.normal(size=(n_days, n_min)) * (0.93 * vol / np.sqrt(n_min))[:, None]
        steps += (drift / n_min)[:, None]
        steps[:, 0] = 0.0  # phút đầu tiên là giá mở cửa

        # Thu nhỏ các ngày vượt giới hạn
        total = overnight + steps.sum(axis=1)
        scale = np.minimum(1.0, MAX_DAILY_LOG_MOVE / np.maximum(np.abs(total), 1e-12))
        overnight, steps, total = overnight * scale, steps * scale[:, None], total * scale

        prev_close = np.log(start_price) + np.r_[0.0, np.cumsum(total)[:-1]]
        close = np.exp((prev_close + overnight)[:, None] + np.cumsum(steps, axis=1))
        open_ = np.column_stack([close[:, 0], close[:, :-1]])

        adj_factor = np.ones(n_days)
        if symbol == split_symbol:
            adj_factor[dates < pd.Timestamp(split_date)] = 0.5
        raw = 1.0 / adj_factor

        # Thanh khoản dạng chữ U trong ngày
        u_shape = 1.0 + 1.5 * np.linspace(-1.0, 1.0, n_min) ** 2
        volume = np.maximum(rng.poisson(2000 * u_shape, size=(n_days, n_min)), 1) * 10

        daily_frames.append(pd.DataFrame({
            "symbol": symbol,
            "date": dates,
            "open": open_[:, 0] * raw,
            "high": np.maximum(open_, close).max(axis=1) * raw,
            "low": np.minimum(open_, close).min(axis=1) * raw,
            "close": close[:, -1] * raw,
            "adj_close": close[:, -1],
            "volume": volume.sum(axis=1)
        }))

        k = max(n_days - intraday_sessions, 0)
        o, c = (open_[k:] * raw[k:, None]).ravel(), (close[k:] * raw[k:, None]).ravel()
        intraday_frames.append(pd.DataFrame({
            "symbol": symbol,
            "time": (dates[k:].to_numpy()[:, None] + minutes.to_numpy()[None, :]).ravel(),
            "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c,
            "volume": volume[k:].ravel()
        }))

    daily = pd.concat(daily_frames, ignore_index=True)
    # Sắp theo thời gian, các mã xen kẽ nhau, giống dữ liệu tick thường gặp
    intraday = pd.concat(intraday_frames, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True)
    return daily, intraday
