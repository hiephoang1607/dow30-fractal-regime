"""Kiểm thử bước tải dữ liệu Dow Jones 30, dùng yfinance giả."""
from pathlib import Path
import sys
import types

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

import download_data
import run_stage1
from src.config import SETTINGS
from src.download import download_daily, download_intraday, drop_unfinished_session, merge_intraday
from src.io import read_parquet_optimized, write_parquet_atomic
from src.universe import DOW30_SYMBOLS, INDEX_SYMBOL, YAHOO_TICKERS

NOW = pd.Timestamp("2024-03-08 23:00", tz="UTC")  # 18:00 New York, đã đóng cửa


class FakeYahoo(types.SimpleNamespace):
    """Trả bảng cùng dạng với yf.download(group_by="ticker", auto_adjust=False)."""

    def __init__(self, drop_first=()):
        super().__init__(calls=[], drop_first=set(drop_first))

    def download(self, tickers, interval, start, end, **kwargs):
        assert kwargs["auto_adjust"] is False
        self.calls.append((interval, start, end))
        days = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
        if interval == "1d":
            index = days
        else:
            assert (pd.Timestamp(end) - pd.Timestamp(start)).days <= 7
            index = pd.DatetimeIndex(np.concatenate(
                [pd.date_range(d + pd.Timedelta("09:30:00"), periods=390, freq="1min") for d in days]
            )).tz_localize("America/New_York").tz_convert("UTC") if len(days) else pd.DatetimeIndex([], tz="UTC")
        frames = {}
        for t in tickers:
            frame = pd.DataFrame({
                "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Adj Close": 98.0, "Volume": 1000.0
            }, index=index)
            if t in self.drop_first:
                frame[:] = np.nan
            frames[t] = frame
        self.drop_first = set()
        return pd.concat(frames, axis=1, names=["Ticker", "Price"])


def test_universe_has_index_and_thirty_unique_symbols():
    assert len(DOW30_SYMBOLS) == len(set(DOW30_SYMBOLS)) == 30
    assert YAHOO_TICKERS["^DJI"] == INDEX_SYMBOL


def test_daily_download_renames_and_retries_missing_symbols():
    yahoo = FakeYahoo(drop_first=["AAPL", "^DJI"])
    daily = download_daily(yahoo, NOW, start="2024-03-01")
    assert len(yahoo.calls) == 2
    assert set(daily["symbol"]) == {INDEX_SYMBOL, *DOW30_SYMBOLS}
    assert run_stage1.DAILY_REQUIRED | {"adj_close"} == set(daily.columns)
    assert daily["date"].max() == pd.Timestamp("2024-03-08")


def test_unfinished_session_is_dropped():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-03-07", "2024-03-08"])})
    during = pd.Timestamp("2024-03-08 11:00", tz="America/New_York")
    assert len(drop_unfinished_session(df, "date", during)) == 1
    assert len(drop_unfinished_session(df, "date", NOW)) == 2


def test_intraday_accumulates_and_drops_rows_on_old_price_scale():
    yahoo = FakeYahoo()
    daily = download_daily(yahoo, NOW, start="2024-01-01")
    new = download_intraday(yahoo, NOW)
    assert "adj_close" not in new.columns
    assert str(new["time"].dt.tz) == SETTINGS.TIMEZONE

    old_time = pd.Timestamp("2024-01-10 10:00", tz="America/New_York")
    old = pd.DataFrame({"symbol": ["AAPL", "NVDA"], "time": old_time, "open": [100.0, 1000.0],
                        "high": [100.0, 1000.0], "low": [100.0, 1000.0], "close": [100.0, 1000.0], "volume": 5})
    merged = merge_intraday(old, new, daily)
    assert merged.loc[merged["time"] == old_time, "symbol"].tolist() == ["AAPL"]  # NVDA còn ở giá trước chia tách
    assert len(merged) == len(new) + 1
    assert len(merge_intraday(merged, new, daily)) == len(merged)


def test_downloaded_files_feed_stage1(tmp_path, monkeypatch):
    monkeypatch.setattr(type(SETTINGS), "RAW_DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr(type(SETTINGS), "PROCESSED_DATA_DIR", tmp_path / "processed")
    monkeypatch.setitem(__import__("sys").modules, "yfinance", FakeYahoo())
    download_data.main(start="2026-01-01")
    run_stage1.run_pipeline()
    clean = read_parquet_optimized(tmp_path / "processed" / "intraday_1m_clean.parquet")
    assert clean["symbol"].nunique() == 31
    assert clean["time"].dt.strftime("%H:%M").min() == "09:30"
    assert clean["adj_close"].iloc[0] == pytest.approx(98.0)


def test_interrupted_write_keeps_old_file(tmp_path, monkeypatch):
    path = tmp_path / "minute.parquet"
    old = pd.DataFrame({"close": [1.0, 2.0]})
    write_parquet_atomic(old, path)

    def broken_write(self, target, **kwargs):
        target.write_bytes(b"PAR1")  # ghi dở rồi hỏng
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, "to_parquet", broken_write)
        with pytest.raises(OSError):
            write_parquet_atomic(pd.DataFrame({"close": [3.0]}), path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), old)

    write_parquet_atomic(pd.DataFrame({"close": [3.0]}), path)
    assert pd.read_parquet(path)["close"].tolist() == [3.0]
    assert [p.name for p in tmp_path.iterdir()] == ["minute.parquet"]


def test_download_fails_clearly_without_index(tmp_path, monkeypatch):
    monkeypatch.setattr(type(SETTINGS), "RAW_DATA_DIR", tmp_path / "raw")
    empty = types.SimpleNamespace(download=lambda *a, **k: pd.DataFrame())
    monkeypatch.setitem(__import__("sys").modules, "yfinance", empty)
    with pytest.raises(RuntimeError, match="Dow Jones"):
        download_data.main()
    assert not (tmp_path / "raw" / run_stage1.DAILY_RAW_FILE).exists()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))