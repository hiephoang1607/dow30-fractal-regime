"""
Module tính toán các estimator ước lượng biến động (Volatility Estimators)
và Benchmark so sánh với 5-min Realized Volatility:
- Close-to-Close Volatility
- Parkinson Volatility
- Rogers-Satchell Volatility
- Overnight Volatility
- Yang-Zhang Volatility
- Realized Volatility từ 5-min Intraday Returns
- Evaluation Metrics (Bias & RMSE)
"""
from typing import Optional
import numpy as np
import pandas as pd

from src.config import SETTINGS


# 1. CÁC CÔNG THỨC UỚC LƯỢNG BIẾN ĐỘNG (ESTIMATORS)

def close_to_close_volatility(
    close: pd.Series,
    window: int = 20,
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.Series:
    """
    Close-to-Close Volatility (Annualized):
    sigma = std(ln(C_t / C_{t-1})) * sqrt(trading_periods)
    """
    log_ret = np.log(close / close.shift(1))
    rolling_vol = log_ret.rolling(window=window).std(ddof=1) * np.sqrt(trading_periods)
    return rolling_vol


def parkinson_volatility(
    high: pd.Series,
    low: pd.Series,
    window: int = 20,
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.Series:
    """
    Parkinson Volatility (Annualized):
    sigma^2 = (1 / (4 * ln(2))) * mean(ln(H_i / L_i)^2)
    """
    log_hl = np.log(high / low)
    rs_sq = (log_hl ** 2) / (4.0 * np.log(2.0))
    rolling_var = rs_sq.rolling(window=window).mean()
    rolling_vol = np.sqrt(np.maximum(rolling_var, 0.0)) * np.sqrt(trading_periods)
    return rolling_vol


def rogers_satchell_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.Series:
    """
    Rogers-Satchell Volatility (Annualized):
    sigma_RS^2 = mean[ln(H/C)*ln(H/O) + ln(L/C)*ln(L/O)]
    """
    log_ho = np.log(high / open_)
    log_hc = np.log(high / close)
    log_lo = np.log(low / open_)
    log_lc = np.log(low / close)

    rs_term = log_hc * log_ho + log_lc * log_lo
    rolling_var = rs_term.rolling(window=window).mean()
    rolling_vol = np.sqrt(np.maximum(rolling_var, 0.0)) * np.sqrt(trading_periods)
    return rolling_vol


def overnight_volatility(
    open_: pd.Series,
    close: pd.Series,
    window: int = 20,
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.Series:
    """
    Overnight Volatility (Annualized):
    sigma_o = std(ln(O_t / C_{t-1})) * sqrt(trading_periods)
    """
    prev_close = close.shift(1)
    log_overnight = np.log(open_ / prev_close)
    rolling_vol = log_overnight.rolling(window=window).std(ddof=1) * np.sqrt(trading_periods)
    return rolling_vol


def yang_zhang_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.Series:
    """
    Yang-Zhang Volatility Estimator (Annualized):
    sigma_YZ^2 = sigma_o^2 + k * sigma_c^2 + (1 - k) * sigma_RS^2
    Voi k = 0.34 / (1.34 + (n + 1) / (n - 1))
    """
    n = window
    if n <= 1:
        return pd.Series(index=close.index, dtype=float)

    prev_close = close.shift(1)

    # 1. Log Overnight return u_i = ln(O_i / C_{i-1})
    u = np.log(open_ / prev_close)

    # 2. Log Open-to-Close return c_i = ln(C_i / O_i)
    c = np.log(close / open_)

    # 3. Overnight Variance sigma_o^2
    var_o = u.rolling(window=n).var(ddof=1)

    # 4. Open-to-Close Variance sigma_c^2
    var_c = c.rolling(window=n).var(ddof=1)

    # 5. Rogers-Satchell Variance sigma_RS^2
    log_ho = np.log(high / open_)
    log_hc = np.log(high / close)
    log_lo = np.log(low / open_)
    log_lc = np.log(low / close)
    rs_term = log_hc * log_ho + log_lc * log_lo
    var_rs = rs_term.rolling(window=n).mean()

    # 6. Trong so k
    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))

    # 7. Tong hop Yang-Zhang Variance
    var_yz = var_o + k * var_c + (1.0 - k) * var_rs
    vol_yz = np.sqrt(np.maximum(var_yz, 0.0)) * np.sqrt(trading_periods)

    return vol_yz


# 2. REALIZED VOLATILITY BENCHMARK (5-MIN INTRADAY)

def calculate_realized_volatility_5m(
    intraday_df: pd.DataFrame,
    time_col: str = "time",
    price_col: str = "close",
    symbol_col: str = "symbol",
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.DataFrame:
    """
    Tính Realized Volatility từ dữ liệu intraday 5-min:
    RV_day = sqrt(sum(r_{5m}^2) * trading_periods)
    Nếu có cột open, lợi suất của nến đầu ngày được tính từ giá mở cửa của nến đó.
    """
    df = intraday_df.copy()
    df["time"] = pd.to_datetime(df[time_col])
    local = df["time"].dt.tz_localize(None) if df["time"].dt.tz is not None else df["time"]
    df["date"] = local.dt.normalize().astype("datetime64[ns]")
    df.sort_values(by=[symbol_col, "time"], inplace=True)

    keys = [symbol_col, "date"]
    previous = df.groupby(keys, observed=True)[price_col].shift(1)
    if "open" in df.columns:
        previous = previous.fillna(df["open"])
    df["sq_ret"] = np.log(df[price_col] / previous) ** 2

    rv_daily = df.groupby(keys, observed=True)["sq_ret"].sum().reset_index()
    rv_daily["realized_vol_5m"] = np.sqrt(rv_daily.pop("sq_ret") * trading_periods)
    return rv_daily


def rolling_realized_benchmark(
    daily: pd.DataFrame,
    rv_daily: pd.Series,
    window: int,
    include_overnight: bool,
    trading_periods: int = SETTINGS.TRADING_DAYS
) -> pd.Series:
    """
    Benchmark cùng cửa sổ và cùng định nghĩa với estimator (annualized):
    căn của trung bình `window` phiên của phương sai realized trong ngày,
    cộng bình phương gap qua đêm nếu include_overnight=True.
    daily có index ngày và các cột open, close; rv_daily là RV annualized theo ngày.
    """
    variance = rv_daily.reindex(daily.index) ** 2
    if include_overnight:
        gap = np.log(daily["open"] / daily["close"].shift(1))
        variance = variance + gap ** 2 * trading_periods
    return np.sqrt(variance.rolling(window, min_periods=window).mean())


# 3. BENCHMARK EVALUATION (BIAS & RMSE)

def evaluate_volatility_estimators(
    est_df: pd.DataFrame,
    benchmark_col: str = "realized_vol_5m",
    min_observations: int = 30,
    bootstrap_samples: int = 1000,
    block_size: int = 60,
    confidence_level: float = 0.95,
    random_state: Optional[int] = 42
) -> pd.DataFrame:
    """
    Tính Bias (Mean Error) và RMSE của từng estimator so với Realized Volatility benchmark.
    Bias = Mean(Estimator - Benchmark)
    RMSE = Sqrt(Mean((Estimator - Benchmark)^2))
    Mặc định chỉ báo cáo estimator có ít nhất 30 cặp hợp lệ. Khoảng tin cậy
    dùng circular moving block bootstrap để giữ một phần phụ thuộc thời gian;
    số quan sát vẫn là số cặp thô, không phải số quan sát độc lập.
    """
    if benchmark_col not in est_df.columns:
        raise KeyError(f"Thiếu cột benchmark '{benchmark_col}' trong DataFrame.")
    if min_observations < 1:
        raise ValueError("min_observations phải lớn hơn 0.")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples phải lớn hơn 0.")
    if block_size < 1:
        raise ValueError("block_size phải lớn hơn 0.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level phải nằm giữa 0 và 1.")

    results = []
    rng = np.random.default_rng(random_state)
    bench = est_df[benchmark_col]

    est_cols = [
        c for c in est_df.columns
        if c.startswith("vol_") and c != benchmark_col
    ]

    for col in est_cols:
        clean_mask = est_df[col].notna() & bench.notna()
        n_observations = int(clean_mask.sum())
        if n_observations < min_observations:
            continue

        pred = est_df.loc[clean_mask, col].to_numpy(dtype=float)
        true = bench.loc[clean_mask].to_numpy(dtype=float)

        error = pred - true
        bias = float(np.mean(error))
        rmse = float(np.sqrt(np.mean(error ** 2)))
        mae = float(np.mean(np.abs(error)))
        corr = float(np.corrcoef(pred, true)[0, 1]) if len(pred) > 2 else np.nan

        n_blocks = int(np.ceil(n_observations / block_size))
        block_offsets = np.arange(block_size)
        bootstrap_bias = np.empty(bootstrap_samples)
        bootstrap_rmse = np.empty(bootstrap_samples)
        for i in range(bootstrap_samples):
            starts = rng.integers(0, n_observations, size=n_blocks)
            indices = ((starts[:, None] + block_offsets) % n_observations).ravel()[:n_observations]
            bootstrap_error = error[indices]
            bootstrap_bias[i] = np.mean(bootstrap_error)
            bootstrap_rmse[i] = np.sqrt(np.mean(bootstrap_error ** 2))

        tail_probability = (1.0 - confidence_level) / 2.0
        bias_ci_lower, bias_ci_upper = np.quantile(
            bootstrap_bias, [tail_probability, 1.0 - tail_probability]
        )
        rmse_ci_lower, rmse_ci_upper = np.quantile(
            bootstrap_rmse, [tail_probability, 1.0 - tail_probability]
        )
        results.append({
            "estimator": col,
            "n_observations": n_observations,
            "bias_mean_error": bias,
            "bias_ci_lower": float(bias_ci_lower),
            "bias_ci_upper": float(bias_ci_upper),
            "rmse": rmse,
            "rmse_ci_lower": float(rmse_ci_lower),
            "rmse_ci_upper": float(rmse_ci_upper),
            "mae": mae,
            "correlation_with_rv": corr,
            "confidence_level": confidence_level,
            "bootstrap_method": "circular_moving_block",
            "bootstrap_block_size": block_size,
            "bootstrap_samples": bootstrap_samples,
            "sample_dependence_note": (
                "Daily rolling estimators overlap; observations are not independent."
            ),
        })

    return pd.DataFrame(results, columns=[
        "estimator", "n_observations", "bias_mean_error", "bias_ci_lower",
        "bias_ci_upper", "rmse", "rmse_ci_lower", "rmse_ci_upper", "mae",
        "correlation_with_rv", "confidence_level", "bootstrap_method",
        "bootstrap_block_size", "bootstrap_samples", "sample_dependence_note",
    ])
