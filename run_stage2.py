"""
Script chạy toàn bộ Pipeline Giai đoạn 2: EDA & AFML Ch2 Bars:
- Load dữ liệu Clean từ Giai đoạn 1.
- Dựng Volume Bars và Dollar Bars (AFML Ch2).
- So sánh phân phối Lợi suất (Time Bars vs Dollar Bars cùng tần suất).
- Phân tích Stylized Facts, Volatility Clustering, Stationarity.
- Tính 30-day Volume Profile (POC, VAH, VAL 70%).
- Lưu dữ liệu Bars vào data/processed/ và Hình 3 (chất lượng khối lượng 1 phút), Hình 4 (phân phối lợi suất),
  Hình 5 (ACF), Hình 6 (kurtosis của bars), Hình 7 (khối lượng trong ngày) vào figures/.
"""
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import SETTINGS, set_seed
from src.io import read_parquet_optimized, get_symbol_daily, default_symbol
from src.provenance import warn_if_mock
from src.bars import (
    construct_bars_by_symbol,
    construct_time_bars,
    intraday_bar_returns,
    prepare_adjusted_intraday
)
from src.figures import (
    plot_acf, plot_bars_kurtosis, plot_intraday_volume_share, plot_return_distribution, plot_volume_quality, save_figure
)
from src.universe import INDEX_SYMBOL
from src.eda import (
    compute_stylized_facts,
    compute_acf_comparison,
    check_stationarity,
    compute_volume_profile,
    last_n_sessions
)


def run_bar_analysis(df_1m: pd.DataFrame, processed_dir: Path) -> None:
    """Dựng bars và so sánh phân phối lợi suất, riêng cho từng mã."""
    print("\n[2/5] Dựng Volume Bars và Dollar Bars theo AFML Ch2")
    vol_bars = construct_bars_by_symbol(df_1m, kind="volume", target_bars_per_day=30)
    # Điểm số của chỉ số nhân khối lượng không phải giá trị giao dịch, nên không dựng dollar bars cho DJI.
    stocks_1m = df_1m[df_1m["symbol"] != INDEX_SYMBOL]
    dollar_bars = construct_bars_by_symbol(stocks_1m, kind="dollar", target_bars_per_day=30)

    print(f"  -> Tổng số Time Bars (1-min): {len(df_1m):,}")
    print(f"  -> Tổng số Volume Bars dựng được: {len(vol_bars):,}")
    print(f"  -> Tổng số Dollar Bars dựng được: {len(dollar_bars):,}")

    if not vol_bars.empty:
        vol_bars.to_parquet(processed_dir / "volume_bars.parquet")
    if dollar_bars.empty:
        print("Không có cổ phiếu nào có khối lượng 1 phút đáng tin: bỏ qua Dollar Bars và bước 3.")
        return
    dollar_bars.to_parquet(processed_dir / "dollar_bars.parquet")

    print("\n[3/5] So sánh Excess Kurtosis của Dollar Bars và Time Bars cùng tần suất (bỏ gap qua đêm)")
    rows = []
    for symbol, bars in dollar_bars.groupby("symbol"):
        minute_bars = prepare_adjusted_intraday(df_1m, symbol)
        n_days = minute_bars["time"].dt.date.nunique()
        minutes = max(1, round(len(minute_bars) / len(bars)))
        time_ret = intraday_bar_returns(construct_time_bars(minute_bars, minutes))
        k_time = compute_stylized_facts(time_ret).get("excess_kurtosis", np.nan)
        k_dollar = compute_stylized_facts(intraday_bar_returns(bars)).get("excess_kurtosis", np.nan)
        if np.isnan(k_time) or np.isnan(k_dollar):
            verdict = "không đủ dữ liệu để so sánh"
        else:
            verdict = "Dollar Bars gần chuẩn hơn" if abs(k_dollar) < abs(k_time) else "Dollar Bars không gần chuẩn hơn"
        print(f"  -> {symbol} ({len(bars) / n_days:.0f} bar/phiên): Time Bars {minutes} phút {k_time:.4f} | "
              f"Dollar Bars {k_dollar:.4f} => {verdict}")
        rows.append({"symbol": symbol, "bars_per_day": len(bars) / n_days, "time_bar_minutes": minutes,
                     "kurtosis_time_bars": k_time, "kurtosis_dollar_bars": k_dollar})
    kurtosis = pd.DataFrame(rows)
    kurtosis.to_parquet(processed_dir / "bars_kurtosis.parquet")
    if kurtosis[["kurtosis_time_bars", "kurtosis_dollar_bars"]].notna().all(axis=1).any():
        save_figure("Hinh_06_kurtosis_dollar_bars_va_time_bars", plot_bars_kurtosis, kurtosis)


def run_stage2_pipeline():
    set_seed(SETTINGS.SEED)
    print("Bắt đầu Pipeline Giai đoạn 2: EDA & AFML Ch2 Bars Analysis")

    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    warn_if_mock(processed_dir)
    daily_clean_path = processed_dir / "daily_clean.parquet"
    intraday_clean_path = processed_dir / "intraday_1m_clean.parquet"

    if not daily_clean_path.exists():
        print("[Lỗi] Không tìm thấy daily_clean.parquet. Chạy run_stage1.py trước!")
        return

    # 1. LOAD DỮ LIỆU CLEAN 
    print("\n[1/5] Đọc dữ liệu Daily Clean và Intraday 1-min Clean")
    df_daily = read_parquet_optimized(daily_clean_path)

    if intraday_clean_path.exists():
        df_1m = read_parquet_optimized(intraday_clean_path)
        quality = pd.read_parquet(processed_dir / "intraday_volume_quality.parquet")
        save_figure("Hinh_03_chat_luong_khoi_luong_1_phut", plot_volume_quality, quality)
        good = quality.loc[quality["reliable"], "symbol"]
        df_1m = df_1m[df_1m["symbol"].isin(good)]
        print(f"  -> {len(good)}/{len(quality)} mã có khối lượng 1 phút đáng tin: {', '.join(good) or 'không có'}")
        if df_1m.empty:
            df_1m = None
        else:
            run_bar_analysis(df_1m, processed_dir)
    else:
        df_1m = None
        print("[Cảnh báo] Không có intraday_1m_clean.parquet: bỏ qua bước 2, 3 và 5.")

    # 4. KIỂM ĐỊNH TÍNH DỪNG & VOLATILITY CLUSTERING 
    print("\n[4/5] Kiểm định tính dừng (ADF & KPSS) và Volatility Clustering")
    sym = "AAPL" if "AAPL" in df_daily["symbol"].values else default_symbol(df_daily)
    returns = get_symbol_daily(df_daily, sym)["close"].pct_change().dropna()
    print(f"  -> Mã phân tích: {sym} (giá điều chỉnh, {len(returns)} phiên)")

    stationarity = check_stationarity(returns)
    print(f"  -> ADF Test p-value: {stationarity['adf_pvalue']:.4e} (Dừng: {stationarity['adf_is_stationary']})")
    kpss_pvalue = stationarity["kpss_pvalue"]
    kpss_pvalue_text = f">= {kpss_pvalue:.4f}" if stationarity["kpss_pvalue_is_capped"] else f"{kpss_pvalue:.4f}"
    print(f"  -> KPSS Test p-value: {kpss_pvalue_text} (Dừng: {stationarity['kpss_is_stationary']})")

    acf_comp = compute_acf_comparison(returns, max_lag=10)
    print("\n  -> So sánh ACF r_t vs |r_t| (10 lags đầu):")
    print(acf_comp.to_string(index=False))

    # Hình 4 và 5: lợi suất ngày của chỉ số
    index_sym = default_symbol(df_daily)
    index_returns = get_symbol_daily(df_daily, index_sym)["close"].pct_change().dropna()
    save_figure("Hinh_04_phan_phoi_loi_suat_va_QQ", plot_return_distribution, index_returns, index_sym)
    save_figure("Hinh_05_tu_tuong_quan_ACF", plot_acf, compute_acf_comparison(index_returns), len(index_returns))

    # 5. VOLUME PROFILE 30 PHIÊN (POC, VAH, VAL 70%) 
    if df_1m is not None:
        print("\n[5/5] Tính toán Volume Profile 30 phiên gần nhất cho từng mã")
        for symbol in sorted(df_1m["symbol"].astype(str).unique()):
            window = last_n_sessions(prepare_adjusted_intraday(df_1m, symbol), 30)
            prof = compute_volume_profile(window, price_col="close", vol_col="volume", n_bins=30, va_pct=0.70)
            if prof:
                n_days = window["time"].dt.date.nunique()
                print(f"  -> {symbol} ({n_days} phiên): POC {prof['poc_price']:,.2f} | "
                      f"VAL {prof['val_price']:,.2f} | VAH {prof['vah_price']:,.2f}")

        # Hình 7: chỉ tính cổ phiếu, khối lượng của chỉ số không cùng ý nghĩa
        stocks_1m = df_1m[df_1m["symbol"] != INDEX_SYMBOL]
        if not stocks_1m.empty:
            save_figure("Hinh_07_khoi_luong_trong_ngay_chu_U", plot_intraday_volume_share, stocks_1m)

    print("\n[V] Hoàn thành xuất sắc Pipeline Giai đoạn 2: EDA & Bars Analysis!")


if __name__ == "__main__":
    run_stage2_pipeline()
