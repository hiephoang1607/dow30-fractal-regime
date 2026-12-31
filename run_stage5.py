"""
Script chạy toàn bộ Pipeline Giai đoạn 5: Volatility Estimators & Benchmark:
1. Load dữ liệu Daily Clean & Intraday 1-min Clean từ Giai đoạn 1.
2. Dựng dữ liệu Intraday 5-min và tính 5-min Realized Volatility làm Benchmark.
3. Tính toán 5 Volatility Estimators (Close-to-Close, Parkinson, Rogers-Satchell, Overnight, Yang-Zhang)
   cho cả 2 cửa sổ trượt: 20 phiên và 60 phiên.
4. Đánh giá Bias và RMSE của từng Estimator so với Realized Volatility.
5. Lưu ý về giá mở cửa và gap qua đêm của thị trường Mỹ.
6. Lưu kết quả ra file data/processed/volatility_estimates.parquet và volatility_benchmark.parquet,
   và Hình 16 (chênh lệch giữa estimator và realized volatility) vào figures/.
"""
import pandas as pd

from src.config import SETTINGS, set_seed
from src.io import read_parquet_optimized, get_symbol_daily, default_symbol
from src.provenance import warn_if_mock
from src.bars import prepare_adjusted_intraday
from src.figures import plot_estimator_gap, save_figure
from src.universe import INDEX_SYMBOL
from src.volatility import (
    close_to_close_volatility,
    parkinson_volatility,
    rogers_satchell_volatility,
    overnight_volatility,
    yang_zhang_volatility,
    calculate_realized_volatility_5m,
    rolling_realized_benchmark,
    evaluate_volatility_estimators
)

MIN_EVALUATION_OBSERVATIONS = 30


WINDOWS = [20, 60]
# Estimator và việc nó có tính gap qua đêm hay không
INCLUDES_OVERNIGHT = {"c2c": True, "yang_zhang": True, "parkinson": False, "rs": False}
ESTIMATOR_NAMES = {"c2c": "Close-to-Close", "parkinson": "Parkinson", "rs": "Rogers–Satchell", "yang_zhang": "Yang–Zhang"}
GAP_WINDOW = 20   # cửa sổ của Hình 16


def compute_estimators(daily: pd.DataFrame) -> pd.DataFrame:
    """Tính 5 estimator cho mọi cửa sổ trong WINDOWS, trên giá điều chỉnh."""
    res = daily[["open", "high", "low", "close"]].astype("float64").copy()
    o, h, l, c = (res[col] for col in ["open", "high", "low", "close"])
    for w in WINDOWS:
        res[f"vol_c2c_{w}"] = close_to_close_volatility(c, window=w)
        res[f"vol_parkinson_{w}"] = parkinson_volatility(h, l, window=w)
        res[f"vol_rs_{w}"] = rogers_satchell_volatility(o, h, l, c, window=w)
        res[f"vol_overnight_{w}"] = overnight_volatility(o, c, window=w)
        res[f"vol_yang_zhang_{w}"] = yang_zhang_volatility(o, h, l, c, window=w)
    return res


def realized_volatility_for_symbol(df_1m: pd.DataFrame, symbol: str) -> pd.Series:
    """RV 5 phút theo ngày của một mã (annualized), index là ngày."""
    sub = prepare_adjusted_intraday(df_1m, symbol).set_index("time")
    bars_5m = sub.resample("5min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna().reset_index()
    bars_5m["symbol"] = symbol
    return calculate_realized_volatility_5m(bars_5m).set_index("date")["realized_vol_5m"]


def evaluate_against_realized(estimates: pd.DataFrame, rv_daily: pd.Series) -> pd.DataFrame:
    """So từng estimator với benchmark realized cùng cửa sổ và cùng phạm vi (có/không gap qua đêm)."""
    reports = []
    for w in WINDOWS:
        for name, with_overnight in INCLUDES_OVERNIGHT.items():
            col = f"vol_{name}_{w}"
            pair = pd.DataFrame({
                col: estimates[col],
                "realized_vol_5m": rolling_realized_benchmark(estimates, rv_daily, w, with_overnight)
            })
            report = evaluate_volatility_estimators(pair, min_observations=MIN_EVALUATION_OBSERVATIONS)
            if not report.empty:
                report["benchmark"] = f"RV 5 phút {w} phiên" + (" + gap qua đêm" if with_overnight else "")
                reports.append(report)
    return pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()


def save_estimator_gap_figure(df_daily: pd.DataFrame, df_1m: pd.DataFrame) -> None:
    """Hình 16: tại phiên cuối có đủ GAP_WINDOW phiên intraday, so từng estimator với benchmark cùng phạm vi."""
    rows, last_dates = {}, []
    for symbol in sorted(set(df_1m["symbol"].astype(str)) - {INDEX_SYMBOL}):
        estimates = compute_estimators(get_symbol_daily(df_daily, symbol))
        realized = realized_volatility_for_symbol(df_1m, symbol)
        row = {}
        for name, with_overnight in INCLUDES_OVERNIGHT.items():
            benchmark = rolling_realized_benchmark(estimates, realized, GAP_WINDOW, with_overnight).dropna()
            if not benchmark.empty:
                row[name] = estimates.loc[benchmark.index[-1], f"vol_{name}_{GAP_WINDOW}"] - benchmark.iloc[-1]
                last_dates.append(benchmark.index[-1])
        if row:
            rows[symbol] = row
    if not rows:
        print(f"  [BỎ QUA] Hình 16: cần ít nhất {GAP_WINDOW} phiên có nến 1 phút.")
        return
    save_figure("Hinh_16_uoc_luong_bien_dong_so_voi_RV", plot_estimator_gap, pd.DataFrame.from_dict(rows, orient="index"),
                ESTIMATOR_NAMES, f"{GAP_WINDOW} phiên đến {max(last_dates):%d/%m/%Y}")


def run_stage5_pipeline():
    set_seed(SETTINGS.SEED)
    print("Bắt đầu Pipeline Giai đoạn 5: Volatility Estimators & Benchmark")

    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    warn_if_mock(processed_dir)
    daily_clean_path = processed_dir / "daily_clean.parquet"
    intraday_clean_path = processed_dir / "intraday_1m_clean.parquet"

    if not daily_clean_path.exists():
        print("[Lỗi] Thiếu file daily_clean.parquet. Vui lòng chạy run_stage1.py trước!")
        return

    # 1. LOAD DỮ LIỆU CLEAN
    print("\n[1/5] Load dữ liệu Daily Clean và Intraday 1-min Clean")
    df_daily = read_parquet_optimized(daily_clean_path)
    sym = default_symbol(df_daily)
    df_1m = read_parquet_optimized(intraday_clean_path) if intraday_clean_path.exists() else None

    # 2. TÍNH ESTIMATORS
    print(f"\n[2/5] Tính các Volatility Estimators cho {sym} (Windows = {WINDOWS} phiên)")
    res_df = compute_estimators(get_symbol_daily(df_daily, sym))

    # 3. CHỌN MÃ BENCHMARK VÀ TÍNH REALIZED VOLATILITY
    print("\n[3/5] Tính Realized Volatility từ dữ liệu Intraday 5-min")
    eval_report = pd.DataFrame()
    if df_1m is None:
        print("  [Cảnh báo] Không có dữ liệu intraday: không có benchmark, bỏ qua bước đánh giá.")
    else:
        available = sorted(set(df_1m["symbol"].astype(str)) & set(df_daily["symbol"].astype(str)))
        bench_sym = sym if sym in available else available[0]
        if bench_sym != sym:
            print(f"   {sym} không có intraday, dùng {bench_sym} để đánh giá estimator.")
        rv_daily = realized_volatility_for_symbol(df_1m, bench_sym)
        print(f"  -> {bench_sym}: {len(rv_daily)} phiên có Realized Volatility 5-min")

        # 4. ĐÁNH GIÁ BIAS / RMSE
        print("\n[4/5] Đánh giá Bias (Mean Error) và RMSE so với Realized Volatility")
        bench_est = res_df if bench_sym == sym else compute_estimators(get_symbol_daily(df_daily, bench_sym))
        eval_report = evaluate_against_realized(bench_est, rv_daily)
        if eval_report.empty:
            print(
                "  [Cảnh báo] Không có estimator nào đạt ngưỡng tối thiểu "
                f"{MIN_EVALUATION_OBSERVATIONS} quan sát hợp lệ."
            )
        else:
            eval_report.insert(0, "symbol", bench_sym)
            eval_report["benchmark_source"] = "intraday_5m"
            print(eval_report[[
                "symbol", "estimator", "benchmark", "n_observations",
                "bias_mean_error", "rmse", "correlation_with_rv"
            ]].to_string(index=False))

    # 5. LƯU KẾT QUẢ RA PARQUET 
    print("\n[5/5] Lưu kết quả Volatility Estimators và Benchmark ra file")
    out_est_path = processed_dir / "volatility_estimates.parquet"
    out_eval_path = processed_dir / "volatility_benchmark.parquet"

    res_df.to_parquet(out_est_path)
    if eval_report.empty:
        out_eval_path.unlink(missing_ok=True)
    else:
        eval_report.to_parquet(out_eval_path)

    print(f"  -> Đã lưu Volatility Estimates tại: {out_est_path}")
    if not eval_report.empty:
        print(f"  -> Đã lưu Volatility Benchmark Evaluation tại: {out_eval_path}")

    if df_1m is not None:
        save_estimator_gap_figure(df_daily, df_1m)

    print("\n Lưu ý chung về thị trường Mỹ:")
    print(" 1. Sàn Mỹ không có biên độ giá ngày, nên High/Low không bị cắt cụt như trên HOSE.")
    print(" 2. Kết quả kinh doanh thường công bố ngoài giờ: Parkinson và Rogers-Satchell bỏ sót gap qua đêm này.")
    print(" 3. Giá mở cửa của chỉ số có thể tính khi nhiều cổ phiếu chưa khớp lệnh đầu phiên, nên gap qua đêm")
    print("     của chỉ số có thể bị ước lượng thấp. Hãy đối chiếu với từng cổ phiếu.")

    print("\n[V] Hoàn thành xuất sắc Pipeline Giai đoạn 5: Volatility Analysis!")


if __name__ == "__main__":
    run_stage5_pipeline()
