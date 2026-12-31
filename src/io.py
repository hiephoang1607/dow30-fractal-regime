"""
Module đọc/ghi dữ liệu hiệu năng cao với PyArrow và tối ưu bộ nhớ.
"""
import os
import shutil
from pathlib import Path
from typing import List, Optional, Union
import pandas as pd
import pyarrow.dataset as ds

from src.config import SETTINGS
from src.universe import INDEX_SYMBOL


def normalize_trading_date(dates: pd.Series, target_tz: str = SETTINGS.TIMEZONE) -> pd.Series:
    """Đưa cột ngày về datetime64[ns] không múi giờ, lúc 00:00."""
    out = pd.to_datetime(dates)
    if out.dt.tz is not None:
        out = out.dt.tz_convert(target_tz).dt.tz_localize(None)
    return out.dt.normalize().astype("datetime64[ns]")


def get_symbol_daily(df_daily: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Lấy chuỗi daily của một mã: sắp theo ngày, mỗi ngày một dòng, index là ngày.
    open/high/low/close trả về là giá ĐÃ ĐIỀU CHỈNH; giá gốc nằm ở cột raw_close.
    """
    sub = df_daily[df_daily["symbol"] == symbol].copy()
    sub["date"] = normalize_trading_date(sub["date"])
    sub = sub.drop_duplicates()
    if sub["date"].duplicated().any():
        bad = sub.loc[sub["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d").tolist()[:5]
        raise ValueError(f"Mã {symbol} có nhiều dòng khác nhau cho cùng một ngày: {bad}")
    sub = sub.sort_values("date").set_index("date")

    sub["raw_close"] = sub["close"]
    if "adj_close" in sub.columns:
        factor = sub["adj_close"] / sub["close"]
        for col in ["open", "high", "low"]:
            if col in sub.columns:
                sub[col] = sub[col] * factor
        sub["close"] = sub["adj_close"]
    return sub


def default_symbol(df_daily: pd.DataFrame) -> str:
    """Chỉ số Dow Jones (DJI) nếu có, ngược lại là mã đầu tiên."""
    symbols = df_daily["symbol"].astype(str).unique()
    return INDEX_SYMBOL if INDEX_SYMBOL in symbols else sorted(symbols)[0]


def read_parquet_optimized(
    file_path: Union[str, Path],
    columns: Optional[List[str]] = None,
    filters: Optional[ds.Expression] = None,
    downcast_float32: bool = True,
    categorical_symbols: bool = True,
    target_tz: str = SETTINGS.TIMEZONE
) -> pd.DataFrame:
    """
    Đọc Parquet siêu nhanh sử dụng PyArrow dataset, chỉ load các cột và dòng thỏa bộ lọc.
    Đồng thời ép kiểu dữ liệu để giảm dung lượng RAM và chuẩn hóa múi giờ.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File không tồn tại: {path}")

    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=columns, filter=filters)
    df = table.to_pandas()

    if df.empty:
        return df

    # 1. Ép kiểu Float64 -> Float32 để giảm 50% RAM
    if downcast_float32:
        float_cols = df.select_dtypes(include=["float64"]).columns
        df[float_cols] = df[float_cols].astype("float32")

    # 2. Ép kiểu Symbol -> Categorical/Dictionary
    if categorical_symbols and "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype("category")

    # 3. Chuẩn hóa Múi giờ America/New_York
    # Cột "date" là ngày giao dịch (không có giờ): luôn để không múi giờ, để ghép bảng không bị lệch kiểu.
    if "date" in df.columns:
        df["date"] = normalize_trading_date(df["date"], target_tz)

    time_cols = [c for c in ["time", "datetime", "timestamp"] if c in df.columns]
    for col in time_cols:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            if df[col].dt.tz is None:
                df[col] = df[col].dt.tz_localize(target_tz, ambiguous="NaT", nonexistent="shift_forward")
            else:
                df[col] = df[col].dt.tz_convert(target_tz)

    return df


def write_parquet_atomic(df: pd.DataFrame, output_path: Union[str, Path]) -> None:
    """
    Ghi một file Parquet qua file tạm rồi mới đổi tên đè lên file cũ.
    Nếu ghi lỗi hoặc bị ngắt giữa chừng thì file cũ vẫn còn nguyên.
    """
    path = Path(output_path)
    tmp_path = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)


def save_parquet_partitioned(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    partition_cols: List[str] = ["symbol", "year"]
) -> None:
    """
    Lưu DataFrame ra định dạng Parquet được phân vùng theo symbol và year.
    Mỗi lần lưu THAY THẾ toàn bộ dataset cũ, nên chạy lại pipeline không nhân bản dữ liệu.
    Dữ liệu mới được ghi xong vào thư mục tạm rồi mới đổi chỗ, tránh mất dữ liệu nếu ghi lỗi.
    """
    out_dir = Path(output_path)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    df_to_save = df.copy()

    # Tạo cột year ảo để phân vùng nếu cần
    if "year" in partition_cols and "year" not in df_to_save.columns:
        time_col = next((c for c in ["time", "datetime", "date"] if c in df_to_save.columns), None)
        if time_col:
            df_to_save["year"] = pd.to_datetime(df_to_save[time_col]).dt.year

    df_to_save.to_parquet(
        tmp_dir,
        partition_cols=partition_cols,
        engine="pyarrow",
        compression="snappy",
        index=False
    )
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    elif out_dir.exists():
        out_dir.unlink()
    tmp_dir.rename(out_dir)
    print(f"[] Đã lưu dữ liệu phân vùng tại: {out_dir}")
