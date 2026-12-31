"""
Tải dữ liệu Dow Jones 30 miễn phí từ Yahoo Finance vào data/raw/.

Cách chạy:
    python download_data.py                # giá ngày từ 2015 + nến 1 phút khoảng 30 ngày gần nhất
    python download_data.py --daily-only   # chỉ giá ngày

Chạy lại định kỳ (ít nhất 3-4 tuần một lần) để nối dài lịch sử nến 1 phút.
"""
import argparse
import sys

import pandas as pd

from src.config import SETTINGS
from src.download import DAILY_START, download_daily, download_intraday, merge_intraday
from src.io import write_parquet_atomic
from src.universe import INDEX_SYMBOL, YAHOO_TICKERS
from run_stage1 import DAILY_RAW_FILE, INTRADAY_RAW_FILE


def _report(df: pd.DataFrame, time_col: str, name: str) -> None:
    print(f"  -> {name}: {len(df):,} dòng, {df['symbol'].nunique()} mã, "
          f"{df[time_col].min():%d/%m/%Y} - {df[time_col].max():%d/%m/%Y}")
    missing = sorted(set(YAHOO_TICKERS.values()) - set(df["symbol"]))
    if missing:
        print(f"[Cảnh báo] {name} thiếu {len(missing)} mã: {', '.join(missing)}. Chạy lại sau ít phút.")


def main(start: str = DAILY_START, daily_only: bool = False) -> None:
    import yfinance as yf

    raw_dir = SETTINGS.RAW_DATA_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")

    print(f"[1/2] Tải giá ngày Dow Jones 30 từ {start}")
    daily = download_daily(yf, now, start)
    if daily.empty or INDEX_SYMBOL not in set(daily["symbol"]):
        raise RuntimeError(
            "Yahoo không trả về dữ liệu của chỉ số Dow Jones. Kiểm tra mạng, chờ ít phút rồi chạy lại, "
            "hoặc cập nhật thư viện: pip install -U yfinance"
        )
    write_parquet_atomic(daily, raw_dir / DAILY_RAW_FILE)
    _report(daily, "date", "Giá ngày")

    if daily_only:
        return
    print("[2/2] Tải nến 1 phút khoảng 30 ngày gần nhất")
    path = raw_dir / INTRADAY_RAW_FILE
    old = pd.read_parquet(path) if path.exists() else None
    new = download_intraday(yf, now)
    if new.empty:
        print("[Cảnh báo] Yahoo không trả về nến 1 phút. Giữ nguyên dữ liệu 1 phút đã có.")
        return
    intraday = merge_intraday(old, new, daily)
    write_parquet_atomic(intraday, path)
    _report(intraday, "time", "Nến 1 phút")
    days = set(intraday["time"].dt.tz_localize(None).dt.normalize())
    gaps = sorted(d for d in days - set(daily["date"]) if d >= daily["date"].min())
    if gaps:
        print(f"[Cảnh báo] Yahoo chưa có giá ngày cho {', '.join(f'{d:%d/%m/%Y}' for d in gaps)} "
              f"dù đã có nến 1 phút. Chạy lại sau để bổ sung.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tải dữ liệu Dow Jones 30 từ Yahoo Finance")
    parser.add_argument("--start", default=DAILY_START, help="ngày bắt đầu của giá ngày, dạng YYYY-MM-DD")
    parser.add_argument("--daily-only", action="store_true", help="không tải nến 1 phút")
    args = parser.parse_args()
    try:
        main(args.start, args.daily_only)
    except RuntimeError as err:
        sys.exit(f"[Lỗi] {err}")
    print("\n[V] Đã tải xong. Bước tiếp theo: python run_stage1.py")
