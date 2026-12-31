"""
Module dựng các loại Bars theo hướng dẫn Marcos López de Prado (AFML Ch2):
- Time Bars (khung thời gian cố định)
- Volume Bars (ngưỡng khối lượng cố định)
- Dollar Bars (ngưỡng giá trị giao dịch cố định)
"""
import numpy as np
import pandas as pd


def _aggregate_bar_chunk(
    df_chunk: pd.DataFrame,
    time_col: str = "time",
    price_col: str = "close",
    vol_col: str = "volume"
) -> dict:
    """
    Gom một chunk dữ liệu thành 1 thanh nến (OHLCV).
    Nếu đầu vào là nến 1 phút thì lấy open/high/low thật của nến, không suy từ giá đóng cửa.
    """

    prices = df_chunk[price_col].values
    volumes = df_chunk[vol_col].values if vol_col in df_chunk.columns else np.zeros(len(prices))

    open_p = df_chunk["open"].iloc[0] if "open" in df_chunk.columns else prices[0]
    high_p = df_chunk["high"].max() if "high" in df_chunk.columns else np.max(prices)
    low_p = df_chunk["low"].min() if "low" in df_chunk.columns else np.min(prices)
    close_p = prices[-1]
    total_vol = np.sum(volumes)
    if "dollar_value" in df_chunk.columns:
        total_dollar = df_chunk["dollar_value"].sum()
    else:
        total_dollar = np.sum(prices * volumes)

    start_time = df_chunk[time_col].iloc[0]
    end_time = df_chunk[time_col].iloc[-1]

    return {
        "timestamp": end_time,
        "start_time": start_time,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": total_vol,
        "dollar_value": total_dollar,
        "ticks_count": len(df_chunk)
    }


def construct_volume_bars(
    df: pd.DataFrame,
    volume_per_bar: float,
    time_col: str = "time",
    price_col: str = "close",
    vol_col: str = "volume"
) -> pd.DataFrame:
    """
    Dựng Volume Bars từ intraday data dựa trên ngưỡng volume_per_bar.
    """
    if df.empty or volume_per_bar <= 0:
        return pd.DataFrame()

    bars = []
    accumulated_vol = 0.0
    start_idx = 0

    volumes = df[vol_col].values

    for i, vol in enumerate(volumes):
        accumulated_vol += vol
        if accumulated_vol >= volume_per_bar:
            chunk = df.iloc[start_idx : i + 1]
            bars.append(_aggregate_bar_chunk(chunk, time_col, price_col, vol_col))
            accumulated_vol = 0.0
            start_idx = i + 1

    # Chunk dư cuối cùng 
    if start_idx < len(df) and accumulated_vol > 0:
        chunk = df.iloc[start_idx:]
        bars.append(_aggregate_bar_chunk(chunk, time_col, price_col, vol_col))

    res_df = pd.DataFrame(bars)
    if not res_df.empty:
        res_df.set_index("timestamp", inplace=True)
    return res_df


def construct_dollar_bars(
    df: pd.DataFrame,
    dollar_per_bar: float,
    time_col: str = "time",
    price_col: str = "close",
    vol_col: str = "volume"
) -> pd.DataFrame:
    """
    Dựng Dollar Bars từ intraday data dựa trên ngưỡng dollar_per_bar (Giá * Khối lượng).
    """
    if df.empty or dollar_per_bar <= 0:
        return pd.DataFrame()

    bars = []
    accumulated_dollar = 0.0
    start_idx = 0

    prices = df[price_col].values
    volumes = df[vol_col].values if vol_col in df.columns else np.ones(len(prices))
    # Cột dollar_value (giá trị giao dịch thực) được ưu tiên khi giá đã điều chỉnh cổ tức/chia tách.
    dollar_values = df["dollar_value"].values if "dollar_value" in df.columns else prices * volumes

    for i, dv in enumerate(dollar_values):
        accumulated_dollar += dv
        if accumulated_dollar >= dollar_per_bar:
            chunk = df.iloc[start_idx : i + 1]
            bars.append(_aggregate_bar_chunk(chunk, time_col, price_col, vol_col))
            accumulated_dollar = 0.0
            start_idx = i + 1

    if start_idx < len(df) and accumulated_dollar > 0:
        chunk = df.iloc[start_idx:]
        bars.append(_aggregate_bar_chunk(chunk, time_col, price_col, vol_col))

    res_df = pd.DataFrame(bars)
    if not res_df.empty:
        res_df.set_index("timestamp", inplace=True)
    return res_df


def calculate_dynamic_thresholds(
    df_daily: pd.DataFrame,
    target_bars_per_day: int = 50
) -> dict:
    """
    Tính toán tự động ngưỡng Volume Bar và Dollar Bar dựa trên trung bình ngày
    để đạt khoảng `target_bars_per_day` bars mỗi ngày trading.
    """
    if "volume" not in df_daily.columns or df_daily.empty:
        raise ValueError("Dữ liệu daily thiếu cột 'volume'")

    # Giá trị giao dịch thực = giá gốc x khối lượng (không dùng giá điều chỉnh).
    if "dollar_value" in df_daily.columns:
        dollar_val = df_daily["dollar_value"]
    else:
        dollar_val = df_daily["close"] * df_daily["volume"]

    avg_daily_volume = df_daily["volume"].mean()
    avg_daily_dollar = dollar_val.mean()

    volume_threshold = avg_daily_volume / target_bars_per_day
    dollar_threshold = avg_daily_dollar / target_bars_per_day

    return {
        "volume_threshold": volume_threshold,
        "dollar_threshold": dollar_threshold,
        "avg_daily_volume": avg_daily_volume,
        "avg_daily_dollar": avg_daily_dollar
    }


def prepare_adjusted_intraday(df_intraday: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Lấy nến 1 phút của MỘT mã, sắp theo thời gian, với OHLC đã điều chỉnh.
    dollar_value giữ giá trị giao dịch thực (giá gốc x khối lượng).
    """
    sub = df_intraday[df_intraday["symbol"] == symbol].sort_values("time").copy()
    sub["dollar_value"] = sub["close"].astype("float64") * sub["volume"]
    for col in ["open", "high", "low", "close"]:
        if f"adj_{col}" in sub.columns:
            sub[col] = sub[f"adj_{col}"]
    return sub


def construct_bars_by_symbol(
    df_intraday: pd.DataFrame,
    kind: str = "dollar",
    target_bars_per_day: int = 30
) -> pd.DataFrame:
    """
    Dựng Volume/Dollar Bars riêng cho từng mã, ngưỡng tính theo thanh khoản của chính mã đó.
    Ngưỡng tính từ chính tổng khối lượng 1 phút mỗi phiên, không phải khối lượng ngày: nến 1 phút của Yahoo
    thiếu một phần khối lượng, nên ngưỡng theo khối lượng ngày cho ít bar hơn mục tiêu. Kết quả có cột `symbol`.
    """
    if kind not in {"volume", "dollar"}:
        raise ValueError("kind phải là 'volume' hoặc 'dollar'.")

    frames = []
    for symbol in sorted(df_intraday["symbol"].astype(str).unique()):
        sub = prepare_adjusted_intraday(df_intraday, symbol)
        session_totals = sub.groupby(sub["time"].dt.date)[["volume", "dollar_value"]].sum()
        limits = calculate_dynamic_thresholds(session_totals, target_bars_per_day)
        if kind == "volume":
            bars = construct_volume_bars(sub, limits["volume_threshold"])
        else:
            bars = construct_dollar_bars(sub, limits["dollar_threshold"])
        bars.insert(0, "symbol", symbol)
        frames.append(bars)
    return pd.concat(frames) if frames else pd.DataFrame()


def construct_time_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Gộp nến 1 phút của MỘT mã thành nến `minutes` phút, để so với volume/dollar bars cùng tần suất."""
    bars = df.set_index("time").resample(f"{minutes}min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    })
    return bars.dropna(subset=["close"])


def intraday_bar_returns(bars: pd.DataFrame) -> pd.Series:
    """Lợi suất giữa hai bar liên tiếp trong cùng một phiên (bỏ gap qua đêm). Index của bars là thời gian."""
    days = pd.DatetimeIndex(bars.index).date
    return bars["close"].groupby(days).pct_change().dropna()
