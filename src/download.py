"""
Tải dữ liệu Dow Jones 30 từ Yahoo Finance bằng yfinance và đưa về định dạng của dự án.
yfinance không phải sản phẩm của Yahoo; dữ liệu chỉ dùng cho nghiên cứu, học tập cá nhân.

Quy ước giá của Yahoo (auto_adjust=False):
- open/high/low/close: đã điều chỉnh chia tách, CHƯA điều chỉnh cổ tức.
- adj_close: đã điều chỉnh cả chia tách và cổ tức.
"""
from typing import List, Optional
import pandas as pd

from src.config import SETTINGS
from src.universe import YAHOO_TICKERS

DAILY_START = "2015-01-01"
INTRADAY_LOOKBACK_DAYS = 29   # Yahoo chỉ giữ nến 1 phút khoảng 30 ngày gần nhất
INTRADAY_CHUNK_DAYS = 7       # và mỗi lần chỉ trả tối đa khoảng 8 ngày
MARKET_CLOSE = pd.Timedelta(hours=16, minutes=15)
MAX_SCALE_GAP = 0.20

PRICE_COLUMNS = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close",
    "Adj Close": "adj_close", "Volume": "volume"
}


def to_long_format(wide: Optional[pd.DataFrame], time_name: str) -> pd.DataFrame:
    """Đổi bảng (Ticker, Price) của yf.download(group_by="ticker") thành bảng dài theo mã."""
    frames = []
    if wide is not None and not wide.empty:
        for ticker in wide.columns.get_level_values(0).unique():
            if ticker not in YAHOO_TICKERS:
                continue
            sub = wide[ticker].rename(columns=PRICE_COLUMNS)
            sub = sub[[c for c in PRICE_COLUMNS.values() if c in sub.columns]]
            sub = sub.dropna(subset=["open", "high", "low", "close"])
            if sub.empty:
                continue
            sub = sub.rename_axis(time_name).reset_index()
            sub.columns.name = None
            sub.insert(0, "symbol", YAHOO_TICKERS[ticker])
            sub["volume"] = sub["volume"].fillna(0).astype("int64")
            frames.append(sub)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def drop_unfinished_session(df: pd.DataFrame, time_col: str, now: pd.Timestamp) -> pd.DataFrame:
    """Bỏ phiên hôm nay nếu thị trường Mỹ chưa đóng cửa, vì nến ngày khi đó chưa hoàn chỉnh."""
    now = now.tz_convert(SETTINGS.TIMEZONE)
    today = now.tz_localize(None).normalize()
    if df.empty or now.tz_localize(None) >= today + MARKET_CLOSE:
        return df
    days = df[time_col]
    if days.dt.tz is not None:
        days = days.dt.tz_convert(SETTINGS.TIMEZONE).dt.tz_localize(None)
    return df[days.dt.normalize() < today].reset_index(drop=True)


def _download(yf, tickers: List[str], **kwargs) -> Optional[pd.DataFrame]:
    return yf.download(
        tickers, auto_adjust=False, group_by="ticker", progress=False, multi_level_index=True, **kwargs
    )


def download_daily(yf, now: pd.Timestamp, start: str = DAILY_START) -> pd.DataFrame:
    """Giá ngày của chỉ số và 30 mã. Mã nào Yahoo không trả về thì được thử lại một lần."""
    tickers = list(YAHOO_TICKERS)
    # end không bao gồm chính ngày đó, nên phải là ngày mai theo giờ New York
    end = (now.tz_convert(SETTINGS.TIMEZONE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    daily = to_long_format(_download(yf, tickers, start=start, end=end, interval="1d"), "date")
    received = set(daily["symbol"]) if not daily.empty else set()
    retry = [t for t in tickers if YAHOO_TICKERS[t] not in received]
    if retry and received:
        extra = to_long_format(_download(yf, retry, start=start, end=end, interval="1d", threads=False), "date")
        daily = pd.concat([daily, extra], ignore_index=True)
    if daily.empty:
        return daily
    return drop_unfinished_session(daily, "date", now).sort_values(["symbol", "date"], ignore_index=True)


def download_intraday(yf, now: pd.Timestamp) -> pd.DataFrame:
    """Nến 1 phút khoảng 30 ngày gần nhất, tải theo từng đoạn 7 ngày."""
    end = now.tz_convert(SETTINGS.TIMEZONE).normalize() + pd.Timedelta(days=1)
    cursor = end - pd.Timedelta(days=INTRADAY_LOOKBACK_DAYS)
    frames = []
    while cursor < end:
        stop = min(cursor + pd.Timedelta(days=INTRADAY_CHUNK_DAYS), end)
        chunk = to_long_format(_download(
            yf, list(YAHOO_TICKERS), interval="1m", prepost=False,
            start=cursor.strftime("%Y-%m-%d"), end=stop.strftime("%Y-%m-%d")
        ), "time")
        if not chunk.empty:
            frames.append(chunk.drop(columns="adj_close", errors="ignore"))
        cursor = stop
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(SETTINGS.TIMEZONE)
    df = drop_unfinished_session(df, "time", now)
    return df.drop_duplicates(["symbol", "time"], keep="last").sort_values(["symbol", "time"], ignore_index=True)


def merge_intraday(old: Optional[pd.DataFrame], new: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """
    Nối nến 1 phút mới vào phần đã lưu, để lịch sử dài dần qua mỗi lần tải.
    Ngày cũ có giá lệch hẳn so với giá ngày hiện tại (thường do mã vừa chia tách sau khi lưu)
    bị bỏ, vì không còn cùng thang giá.
    """
    frames = [f for f in (old, new) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(SETTINGS.TIMEZONE)
    df = df.drop_duplicates(["symbol", "time"], keep="last").sort_values(["symbol", "time"], ignore_index=True)

    df["date"] = df["time"].dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    last = df.groupby(["symbol", "date"], as_index=False)["close"].last()
    reference = daily[["symbol", "date", "close"]].copy()
    reference["date"] = reference["date"].astype("datetime64[ns]")
    check = last.merge(reference, on=["symbol", "date"], how="left", suffixes=("", "_daily"))
    bad = check[(check["close"] / check["close_daily"] - 1.0).abs() > MAX_SCALE_GAP]
    if len(bad):
        print(f"[WARNING] Bỏ {len(bad)} ngày-mã nến 1 phút khác thang giá với daily: "
              f"{', '.join(sorted(bad['symbol'].unique()))}")
        keys = pd.MultiIndex.from_frame(df[["symbol", "date"]])
        df = df[~keys.isin(pd.MultiIndex.from_frame(bad[["symbol", "date"]]))]
    return df.drop(columns="date").reset_index(drop=True)
