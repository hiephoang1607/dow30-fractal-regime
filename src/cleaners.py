"""
Module làm sạch dữ liệu Tick / Intraday 1-min:
- Tạo bảng quy ước phiên giao dịch NYSE / Nasdaq.
- Lọc bỏ bad tick, duplicate, giá <= 0.
- Lọc spike bất thường.
"""
import pandas as pd


# 1. BẢNG QUY ƯỚC PHIÊN GIAO DỊCH NYSE / NASDAQ (giờ New York) 

US_TRADING_SESSIONS = {
    "PRE_MARKET": ("04:00:00", "09:30:00"),
    "REGULAR": ("09:30:00", "16:00:00"),  # Liên tục cả ngày, không nghỉ trưa
    "AFTER_HOURS": ("16:00:00", "20:00:00")
}


def get_session_type(time_obj) -> str:
    """
    Xác định loại phiên giao dịch từ python time object.
    """
    t_str = time_obj.strftime("%H:%M:%S")
    # Mốc 16:00:00 là lệnh khớp phiên đóng cửa (closing auction), thuộc về phiên chính.
    if t_str == "16:00:00":
        return "REGULAR"
    for session, (start, end) in US_TRADING_SESSIONS.items():
        if start <= t_str < end:
            return session
    return "OUT_OF_MARKET"


def filter_trading_hours(
    df: pd.DataFrame,
    time_col: str = "time",
    include_extended: bool = False
) -> pd.DataFrame:
    """
    Lọc dữ liệu nằm trong phiên chính 09:30-16:00 giờ New York.
    include_extended=True giữ cả phiên trước và sau giờ (04:00-20:00).
    """
    res = df.copy()
    sessions = pd.to_datetime(res[time_col]).dt.time.apply(get_session_type)
    keep = set(US_TRADING_SESSIONS) if include_extended else {"REGULAR"}
    mask = sessions.isin(keep)
    filtered_df = res[mask].copy()
    filtered_df["session"] = sessions[mask]
    return filtered_df


# 2. LÀM SẠCH BAD TICK & DUPLICATES 

def remove_bad_ticks_and_duplicates(
    df: pd.DataFrame,
    time_col: str = "time",
    symbol_col: str = "symbol",
    price_cols: list = ["open", "high", "low", "close", "price"]
) -> pd.DataFrame:
    """
    Lọc bỏ:
    - Trùng lặp (duplicate) theo symbol & timestamp.
    - Bad ticks: giá <= 0, volume < 0.
    """
    res = df.copy()

    # 1. Bỏ trùng lặp
    res = res.drop_duplicates(subset=[symbol_col, time_col], keep="first")

    # 2. Bỏ giá <= 0
    for col in price_cols:
        if col in res.columns:
            res = res[res[col] > 0]

    # 3. Bỏ volume âm
    if "volume" in res.columns:
        res = res[res["volume"] >= 0]

    return res


# 2b. KIỂM TRA KHỐI LƯỢNG 1 PHÚT 

MIN_GOOD_SHARE = 0.95   # tỷ lệ phiên tốt tối thiểu để tin khối lượng 1 phút của một mã


def check_intraday_volume(
    intraday_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    max_total_ratio: float = 1.02,
    max_minute_share: float = 0.08,
    min_good_share: float = MIN_GOOD_SHARE
) -> pd.DataFrame:
    """
    Đối chiếu khối lượng 1 phút với khối lượng ngày, theo từng mã.
    Một phiên bị coi là hỏng nếu tổng các phút vượt khối lượng cả ngày, hoặc một phút giữa phiên
    (09:36-15:49) chiếm quá max_minute_share khối lượng ngày. Yahoo hay có lỗi này ở nến 1 phút.
    Mã đáng tin (reliable) khi ít nhất min_good_share số phiên đối chiếu được là tốt.
    """
    time = pd.to_datetime(intraday_df["time"])
    df = pd.DataFrame({
        "symbol": intraday_df["symbol"].astype(str),
        "date": time.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]"),
        "clock": time.dt.strftime("%H:%M"),
        "volume": intraday_df["volume"].astype("float64")
    })
    reference = pd.DataFrame({
        "symbol": daily_df["symbol"].astype(str),
        "date": daily_df["date"].astype("datetime64[ns]"),
        "daily_volume": daily_df["volume"].astype("float64")
    })
    df = df.merge(reference[reference["daily_volume"] > 0], on=["symbol", "date"], how="inner")
    df["share"] = df["volume"] / df["daily_volume"]
    df["mid_share"] = df["share"].where(df["clock"].between("09:36", "15:49"), 0.0)

    days = df.groupby(["symbol", "date"]).agg(total=("share", "sum"), peak=("mid_share", "max"))
    days["bad"] = (days["total"] > max_total_ratio) | (days["peak"] > max_minute_share)
    out = days.groupby("symbol").agg(
        sessions=("bad", "size"), bad_sessions=("bad", "sum"), median_total_ratio=("total", "median")
    )
    out = out.reindex(sorted(intraday_df["symbol"].astype(str).unique()))
    out[["sessions", "bad_sessions"]] = out[["sessions", "bad_sessions"]].fillna(0).astype(int)
    out["reliable"] = (out["sessions"] > 0) & (out["bad_sessions"] <= (1 - min_good_share) * out["sessions"])
    return out.rename_axis("symbol").reset_index()


# 3. LỌC SPIKE BẤT THƯỜNG 

def filter_price_spikes(
    df: pd.DataFrame,
    price_col: str = "close",
    threshold: float = 0.05,
    window: int = 5,
    symbol_col: str = "symbol",
    time_col: str = "time"
) -> pd.DataFrame:
    """
    Loại bỏ nhiễu spike (tăng/giảm đột ngột bất thường rồi lập tức quay về)
    dựa trên sai lệch % so với rolling median, tính RIÊNG cho từng mã theo thứ tự thời gian.
    """
    res = df.copy()
    if price_col not in res.columns or res.empty:
        return res

    sort_cols = [c for c in (symbol_col, time_col) if c in res.columns]
    if sort_cols:
        res = res.sort_values(sort_cols, kind="stable")

    def _median(s: pd.Series) -> pd.Series:
        return s.rolling(window=window, center=True, min_periods=1).median()

    if symbol_col in res.columns:
        rolling_median = res.groupby(symbol_col, observed=True)[price_col].transform(_median)
    else:
        rolling_median = _median(res[price_col])
    pct_diff = (res[price_col] - rolling_median).abs() / rolling_median

    # Giữ lại các điểm không vi phạm ngưỡng spike (VD: > 5% nhảy vọt trong 5 ticks)
    valid_mask = pct_diff <= threshold
    return res[valid_mask].copy()
