"""
Module xử lý các sự kiện doanh nghiệp (Corporate Actions):
- Khai báo công thức lý thuyết (Cổ tức tiền, cổ phiếu thưởng, chia tách, TERP).
- Phương pháp thực dụng: Tính adj_factor = adj_close / raw_close từ daily và áp lên tick/1-min.
- Đánh dấu các phiên có lợi suất bất thường để rà soát chia tách, spin-off.
"""
import numpy as np
import pandas as pd
from src.config import SETTINGS


# 1. CÔNG THỨC LÝ THUYẾT

def cash_dividend_factor(price_pre: float, dividend: float) -> float:
    """Hệ số điều chỉnh cổ tức tiền mặt: (P - D) / P"""
    if price_pre <= 0 or dividend < 0:
        raise ValueError("Giá trị giá trước GDHQ hoặc cổ tức không hợp lệ.")
    return (price_pre - dividend) / price_pre


def stock_dividend_split_factor(ratio: float) -> float:
    """
    Hệ số điều chỉnh chia tách / cổ phiếu thưởng / cổ tức cổ phiếu: 1 / (1 + r)
    Với ratio (r) là tỉ lệ (VD: 20% -> 0.2)
    """
    if ratio < 0:
        raise ValueError("Tỉ lệ không được âm.")
    return 1.0 / (1.0 + ratio)


def terp_rights_factor(price_pre: float, issue_price: float, ratio: float) -> float:
    """
    Giá tham chiếu ngày GDHQ phát hành thêm (TERP - Theoretical Ex-Rights Price)
    TERP = (P + r * P_issue) / (1 + r)
    Hệ số = TERP / P
    """
    if price_pre <= 0 or ratio < 0:
        raise ValueError("Thông số không hợp lệ.")
    terp = (price_pre + ratio * issue_price) / (1.0 + ratio)
    return terp / price_pre


# 2. PHƯƠNG PHÁP THỰC DỤNG TÍNH ADJ_FACTOR

def calculate_daily_adj_factor(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính hệ số điều chỉnh adj_factor = adj_close / raw_close từ dữ liệu daily.
    Yêu cầu daily_df có các cột: ['symbol', 'date', 'close', 'adj_close'] (hoặc 'raw_close').
    """
    df = daily_df.copy()
    raw_col = "raw_close" if "raw_close" in df.columns else "close"
    
    if "adj_close" not in df.columns:
        raise KeyError("Thiếu cột 'adj_close' để tính hệ số điều chỉnh.")

    # Tính hệ số adj_factor
    df["adj_factor"] = df["adj_close"] / df[raw_col]
    
    # Xử lý các giá trị vô lý / NaN
    df["adj_factor"] = df["adj_factor"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    
    return df[["symbol", "date", "adj_factor"]]


def apply_adj_factor_to_intraday(
    intraday_df: pd.DataFrame,
    adj_factors_df: pd.DataFrame,
    price_cols: list = ["open", "high", "low", "close", "price"]
) -> pd.DataFrame:
    """
    Áp dụng hệ số adj_factor từ daily lên dữ liệu tick / 1-min (thường là giá thô).
    """
    df = intraday_df.copy()
    
    # Đảm bảo có cột 'date' chuẩn dạng YYYY-MM-DD
    time_col = next((c for c in ["time", "datetime", "timestamp"] if c in df.columns), None)
    if time_col:
        df["date"] = pd.to_datetime(df[time_col]).dt.date
    else:
        raise KeyError("Không tìm thấy cột thời gian trong intraday_df.")

    # Convert date bên adj_factors sang object date nếu là Timestamp
    adj_df = adj_factors_df.copy()
    adj_df["date"] = pd.to_datetime(adj_df["date"]).dt.date

    # Merge hệ số adj_factor theo symbol & date
    merged = pd.merge(df, adj_df, on=["symbol", "date"], how="left")
    n_missing = int(merged["adj_factor"].isna().sum())
    if n_missing:
        print(f"[WARNING] {n_missing} dòng intraday không có adj_factor từ daily, tạm dùng hệ số 1.0.")
    merged["adj_factor"] = merged["adj_factor"].fillna(1.0)

    # Điều chỉnh giá
    for col in price_cols:
        if col in merged.columns:
            merged[f"adj_{col}"] = merged[col] * merged["adj_factor"]

    # Xóa cột tạm
    merged.drop(columns=["date"], inplace=True)
    return merged


# 3. ĐÁNH DẤU LỢI SUẤT BẤT THƯỜNG

def flag_extreme_returns(
    df: pd.DataFrame,
    return_col: str = "return",
    threshold: float = SETTINGS.EXTREME_RETURN
) -> pd.DataFrame:
    """
    Đánh dấu các phiên có |lợi suất| vượt ngưỡng (mặc định 25%).
    Sàn Mỹ không có biên độ giá ngày, nên đây là ứng viên cần kiểm tra (chia tách hoặc spin-off
    chưa điều chỉnh), không chắc là lỗi: kết quả kinh doanh cũng có thể gây biến động lớn.
    """
    df_check = df.copy()
    if return_col not in df_check.columns:
        if "adj_close" in df_check.columns:
            df_check["return"] = df_check.groupby("symbol", observed=True)["adj_close"].pct_change()
        elif "close" in df_check.columns:
            df_check["return"] = df_check.groupby("symbol", observed=True)["close"].pct_change()
        return_col = "return"

    flagged = df_check[df_check[return_col].abs() > threshold].copy()
    flagged["return_pct"] = flagged[return_col] * 100.0
    return flagged
