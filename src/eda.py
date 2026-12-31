"""
Module chứa các hàm phân tích EDA & Stylized Facts chuẩn mực:
- Statistical Properties (Kurtosis, Skewness, Jarque-Bera)
- Volatility Clustering (ACF của r so với |r|)
- Leverage Effect
- Stationarity Tests (ADF & KPSS)
- Volume Profile 30 ngày (POC, VAH, VAL 70%)
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tools.sm_exceptions import InterpolationWarning


def compute_stylized_facts(returns: pd.Series) -> dict:
    """
    Tính toán các Stylized Facts chuẩn của chuỗi lợi suất:
    Kurtosis (>3 thể hiện đuôi béo - fat tails), Skewness, Jarque-Bera test.
    """
    clean_ret = returns.dropna()
    if len(clean_ret) < 10:
        return {}

    mean_v = np.mean(clean_ret)
    std_v = np.std(clean_ret, ddof=1)
    skew_v = stats.skew(clean_ret)
    kurt_v = stats.kurtosis(clean_ret)  # Excess kurtosis (Normal = 0)
    jb_stat, jb_pval = stats.jarque_bera(clean_ret)

    return {
        "count": len(clean_ret),
        "mean": mean_v,
        "std": std_v,
        "skewness": skew_v,
        "excess_kurtosis": kurt_v,
        "jarque_bera_stat": jb_stat,
        "jarque_bera_pvalue": jb_pval,
        "is_normal_5pct": jb_pval > 0.05
    }


def compute_acf_comparison(returns: pd.Series, max_lag: int = 40) -> pd.DataFrame:
    """
    So sánh Tự tương quan (ACF) của Lợi suất r_t so với Lợi suất tuyệt đối |r_t|.
    Minh chứng cho đặc trưng Volatility Clustering (AFML / Financial Econometrics).
    """
    clean_ret = returns.dropna()
    abs_ret = clean_ret.abs()

    acf_r = acf(clean_ret, nlags=max_lag, fft=True)
    acf_abs_r = acf(abs_ret, nlags=max_lag, fft=True)

    df_acf = pd.DataFrame({
        "lag": np.arange(len(acf_r)),
        "acf_raw_returns": acf_r,
        "acf_abs_returns": acf_abs_r
    })
    return df_acf


def compute_leverage_effect(returns: pd.Series, max_lag: int = 20) -> pd.DataFrame:
    """
    Tính toán Hiệu ứng đòn bẩy (Leverage Effect):
    Tương quan chéo giữa return âm r_t với biến động tương lai |r_{t+k}|.
    """
    clean_ret = returns.dropna()
    abs_ret = clean_ret.abs()

    corrs = []
    lags = list(range(-max_lag, max_lag + 1))

    for lag in lags:
        if lag < 0:
            c = clean_ret.corr(abs_ret.shift(-lag))
        elif lag > 0:
            c = clean_ret.corr(abs_ret.shift(-lag))
        else:
            c = clean_ret.corr(abs_ret)
        corrs.append(c)

    return pd.DataFrame({"lag": lags, "correlation": corrs})


def check_stationarity(series: pd.Series) -> dict:
    """
    Thực hiện kiểm định tính dừng (Stationarity) hai chiều:
    1. ADF Test (H0: Chuỗi có unit root - KHÔNG dừng)
    2. KPSS Test (H0: Chuỗi DỪNG)
    """
    clean_s = series.dropna()
    
    # 1. ADF Test
    adf_res = adfuller(clean_s, autolag="AIC", result_object=False)
    
    # 2. KPSS Test
    kpss_pvalue_is_capped = False
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", InterpolationWarning)
            kpss_res = kpss(clean_s, regression="c", nlags="auto", result_object=False)
        kpss_stat, kpss_p = kpss_res[0], kpss_res[1]
        kpss_pvalue_is_capped = bool(caught_warnings) and kpss_p >= 0.1
        if caught_warnings and not kpss_pvalue_is_capped:
            for caught_warning in caught_warnings:
                warnings.warn(caught_warning.message, caught_warning.category)
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan

    return {
        "adf_stat": adf_res[0],
        "adf_pvalue": adf_res[1],
        "adf_is_stationary": adf_res[1] < 0.05,
        "kpss_stat": kpss_stat,
        "kpss_pvalue": kpss_p,
        "kpss_pvalue_is_capped": kpss_pvalue_is_capped,
        "kpss_is_stationary": kpss_p > 0.05 if not np.isnan(kpss_p) else False
    }


def last_n_sessions(df_intraday: pd.DataFrame, n_sessions: int = 30, time_col: str = "time") -> pd.DataFrame:
    """Giữ lại n phiên giao dịch gần nhất."""
    days = pd.to_datetime(df_intraday[time_col]).dt.date
    keep = sorted(days.unique())[-n_sessions:]
    return df_intraday[days.isin(keep)]


def compute_volume_profile(
    df_intraday: pd.DataFrame,
    price_col: str = "close",
    vol_col: str = "volume",
    n_bins: int = 50,
    va_pct: float = 0.70
) -> dict:
    """
    Tính Volume Profile 30 ngày / khung trượt:
    - Point of Control (POC): Mức giá có khối lượng giao dịch lớn nhất.
    - Value Area High (VAH) & Value Area Low (VAL): Vùng giá chiếm 70% tổng volume.
    """
    if df_intraday.empty or price_col not in df_intraday.columns:
        return {}

    prices = df_intraday[price_col].values
    vols = df_intraday[vol_col].values if vol_col in df_intraday.columns else np.ones(len(prices))

    # Dựng Histogram Volume theo n_bins
    counts, bin_edges = np.histogram(prices, bins=n_bins, weights=vols)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # 1. Point of Control (POC)
    poc_idx = np.argmax(counts)
    poc_price = bin_centers[poc_idx]

    # 2. Value Area (70% tổng volume)
    total_volume = np.sum(counts)
    target_va_vol = total_volume * va_pct

    # Thuật toán mở rộng từ POC sang 2 bên để lấy đủ 70% volume
    va_indices = {poc_idx}
    accumulated_vol = counts[poc_idx]

    left = poc_idx - 1
    right = poc_idx + 1

    while accumulated_vol < target_va_vol and (left >= 0 or right < len(counts)):
        left_vol = counts[left] if left >= 0 else -1
        right_vol = counts[right] if right < len(counts) else -1

        if right_vol > left_vol:
            va_indices.add(right)
            accumulated_vol += right_vol
            right += 1
        else:
            va_indices.add(left)
            accumulated_vol += left_vol
            left -= 1

    va_bins = bin_centers[list(va_indices)]
    vah_price = np.max(va_bins)
    val_price = np.min(va_bins)

    return {
        "poc_price": poc_price,
        "vah_price": vah_price,
        "val_price": val_price,
        "total_volume": total_volume,
        "profile_bins": bin_centers,
        "profile_volumes": counts
    }


def compute_intraday_u_shape(
    df_intraday: pd.DataFrame,
    time_col: str = "time",
    vol_col: str = "volume"
) -> pd.DataFrame:
    """
    Tính khối lượng giao dịch trung bình theo từng phút trong ngày
    để vẽ biểu đồ hình chữ U (U-Shape / Smiles Curve Intraday Pattern).
    """
    df = df_intraday.copy()
    df["minute_of_day"] = pd.to_datetime(df[time_col]).dt.strftime("%H:%M")
    u_shape = df.groupby("minute_of_day")[vol_col].mean().reset_index()
    return u_shape
