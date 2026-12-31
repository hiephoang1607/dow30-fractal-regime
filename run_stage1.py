"""
Script chạy toàn bộ Pipeline Giai đoạn 1:
- Đọc dữ liệu Daily & Intraday 1-min thô từ data/raw/.
- Tính adj_factor và kiểm tra lỗi corporate actions.
- Làm sạch bad ticks, giờ giao dịch, và lọc spike.
- Lưu file daily_clean.parquet và intraday_1m_clean.parquet.

Cách chạy:
    python download_data.py       # tải dữ liệu thật từ Yahoo Finance trước
    python run_stage1.py          # dữ liệu thật, thiếu file thì dừng
    python run_stage1.py --mock   # dữ liệu giả lập để kiểm thử pipeline
"""
import argparse
import shutil
import sys

import pandas as pd

from src.config import SETTINGS, set_seed
from src.io import read_parquet_optimized, save_parquet_partitioned, normalize_trading_date
from src.corp_actions import (
    calculate_daily_adj_factor,
    apply_adj_factor_to_intraday,
    flag_extreme_returns
)
from src.cleaners import (
    check_intraday_volume,
    filter_trading_hours,
    remove_bad_ticks_and_duplicates,
    filter_price_spikes
)
from src.mock_data import generate_mock_data
from src.provenance import clear_derived_files, warn_if_mock, write_data_source

DAILY_RAW_FILE = "dow30_daily_raw.parquet"
INTRADAY_RAW_FILE = "dow30_1m_raw.parquet"
DAILY_REQUIRED = {"symbol", "date", "open", "high", "low", "close", "volume"}
INTRADAY_REQUIRED = {"symbol", "time", "open", "high", "low", "close", "volume"}


def _require_columns(df: pd.DataFrame, required: set, name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} thiếu cột bắt buộc: {', '.join(missing)}")


def clean_daily(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch daily: chuẩn hóa ngày, bỏ giá/volume xấu và dòng trùng, bổ sung adj_close."""
    df = daily_df.copy()
    if "date" not in df.columns and "time" in df.columns:
        df = df.rename(columns={"time": "date"})
    _require_columns(df, DAILY_REQUIRED, "Dữ liệu daily")

    if "adj_close" not in df.columns:
        print("[Cảnh báo] Daily không có 'adj_close': coi 'close' là giá đã điều chỉnh. Tự xác minh với nguồn dữ liệu.")
        df["adj_close"] = df["close"]

    df["date"] = normalize_trading_date(df["date"])
    n_before = len(df)
    df = remove_bad_ticks_and_duplicates(
        df, time_col="date", price_cols=["open", "high", "low", "close", "adj_close"]
    )
    print(f"  -> Daily: giữ {len(df):,}/{n_before:,} dòng sau khi bỏ giá xấu và trùng lặp")
    return df.sort_values(["symbol", "date"], ignore_index=True)


def clean_intraday(intraday_df: pd.DataFrame, adj_factors_df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch 1-min: bad tick, giờ giao dịch, spike theo từng mã, rồi áp hệ số điều chỉnh."""
    _require_columns(intraday_df, INTRADAY_REQUIRED, "Dữ liệu intraday")
    step1 = remove_bad_ticks_and_duplicates(intraday_df)
    step2 = filter_trading_hours(step1, time_col="time")
    step3 = filter_price_spikes(step2, price_col="close")

    before = step2["symbol"].astype(str).value_counts()
    after = step3["symbol"].astype(str).value_counts().reindex(before.index, fill_value=0)
    for symbol in before.index:
        removed = 1.0 - after[symbol] / before[symbol]
        print(f"  -> {symbol}: giữ {after[symbol]:,}/{before[symbol]:,} dòng sau lọc spike")
        if removed > 0.01:
            print(f"[Cảnh báo] {symbol} bị lọc spike {removed:.1%} số dòng. Hãy kiểm tra dữ liệu thô.")

    return apply_adj_factor_to_intraday(step3, adj_factors_df)


def run_pipeline(use_mock: bool = False) -> None:
    set_seed(SETTINGS.SEED)
    print("Bắt đầu Pipeline Giai đoạn 1: Load và làm sạch dữ liệu")

    raw_dir = SETTINGS.RAW_DATA_DIR
    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. ĐỌC DỮ LIỆU
    if use_mock:
        print("\n[1/4] Sinh DỮ LIỆU GIẢ LẬP")
        daily_df, intraday_df = generate_mock_data(seed=SETTINGS.SEED)
    else:
        daily_raw_path = raw_dir / DAILY_RAW_FILE
        if not daily_raw_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {daily_raw_path}. Hãy chạy `python download_data.py` để tải dữ liệu, "
                "hoặc chạy `python run_stage1.py --mock` để kiểm thử bằng dữ liệu giả lập."
            )
        print(f"\n[1/4] Loading dữ liệu thô từ {raw_dir}")
        daily_df = read_parquet_optimized(daily_raw_path, downcast_float32=False)
        intraday_raw_path = raw_dir / INTRADAY_RAW_FILE
        intraday_df = (
            read_parquet_optimized(intraday_raw_path, downcast_float32=False)
            if intraday_raw_path.exists() else None
        )

    # 2. DAILY
    print("\n[2/4] Làm sạch Daily và kiểm tra Corporate Actions")
    daily_clean = clean_daily(daily_df)
    adj_factors_df = calculate_daily_adj_factor(daily_clean)
    flagged = flag_extreme_returns(daily_clean)
    print(f"  -> Số phiên có |lợi suất| > {SETTINGS.EXTREME_RETURN:.0%} sau điều chỉnh, cần kiểm tra lại: {len(flagged)}")
    if len(flagged):
        print(flagged[["symbol", "date", "return_pct"]].head(10).to_string(index=False))

    # 3. INTRADAY 1-MIN 
    print("\n[3/4] Làm sạch Intraday 1-min")
    intraday_clean = None
    if intraday_df is not None:
        intraday_clean = clean_intraday(intraday_df, adj_factors_df)
        volume_quality = check_intraday_volume(intraday_clean, daily_clean)
        unreliable = volume_quality[~volume_quality["reliable"]]
        if len(unreliable):
            print(f"[Cảnh báo] Khối lượng 1 phút không khớp khối lượng ngày ở {len(unreliable)}/{len(volume_quality)} mã. "
                  "Các mã này bị loại khỏi volume bars, dollar bars, volume profile và đường chữ U (giá vẫn dùng được):")
            print("   " + ", ".join(unreliable["symbol"]))
    else:
        print(f"[Cảnh báo] Không có {INTRADAY_RAW_FILE}: bỏ qua bars, volume profile và benchmark 5 phút.")

    # 4. LƯU 
    print("\n[4/4] Lưu dữ liệu clean")
    clear_derived_files(processed_dir)
    save_parquet_partitioned(daily_clean, processed_dir / "daily_clean.parquet", partition_cols=["symbol"])
    intraday_path = processed_dir / "intraday_1m_clean.parquet"
    if intraday_clean is not None:
        save_parquet_partitioned(intraday_clean, intraday_path, partition_cols=["symbol"])
        volume_quality.to_parquet(processed_dir / "intraday_volume_quality.parquet")
    elif intraday_path.exists():
        shutil.rmtree(intraday_path)

    write_data_source(
        processed_dir,
        is_mock=use_mock,
        daily_rows=len(daily_clean),
        intraday_rows=0 if intraday_clean is None else len(intraday_clean),
        first_date=str(daily_clean["date"].min().date()),
        last_date=str(daily_clean["date"].max().date())
    )
    warn_if_mock(processed_dir)
    print("\n[V] Hoàn thành Pipeline Giai đoạn 1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Giai đoạn 1: load và làm sạch dữ liệu")
    parser.add_argument("--mock", action="store_true", help="dùng dữ liệu giả lập để kiểm thử")
    try:
        run_pipeline(use_mock=parser.parse_args().mock)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"[Lỗi] {err}")
