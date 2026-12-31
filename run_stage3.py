"""
Script chạy toàn bộ Pipeline Giai đoạn 3: Hurst & Fractal Analysis:
1. Validation thuật toán trên dữ liệu tổng hợp (fGn H=0.3, 0.5, 0.7 & Binomial Cascade).
2. Tính Hurst Exponent trên Dow Jones 30 Daily & Dollar Bars (R/S vs DFA).
3. So sánh Hurst của Return r_t vs Absolute Return |r_t| (Long Memory Volatility).
4. Phân tích bóc tách nguồn Đa Fractal (Original vs Shuffled vs Phase Surrogate),
   lấy trung vị Δα của 200 lần xáo trộn và 200 lần ngẫu nhiên hóa pha.
5. Tính Rolling Hurst (250 phiên) và lưu kết quả ra data/processed/.
Hình 10 (MFDFA) được lưu vào figures/.
"""
from typing import Callable, Tuple

import pandas as pd
import numpy as np
from joblib import Parallel, delayed

from src.config import SETTINGS, set_seed
from src.io import read_parquet_optimized, get_symbol_daily, default_symbol
from src.provenance import warn_if_mock
from src.figures import plot_mfdfa, save_figure
from src.fractal import (
    hurst_null_band,
    generate_fgn,
    generate_binomial_cascade,
    binomial_cascade_hq,
    shuffle_series,
    phase_randomized_surrogate,
    rs_hurst,
    dfa_hurst,
    mfdfa,
    compute_rolling_hurst
)


N_SURROGATES = 200   # Δα của một lần xáo trộn dao động mạnh theo seed


def median_surrogate_mfdfa(returns: np.ndarray, make: Callable, n_runs: int = N_SURROGATES) -> Tuple[dict, np.ndarray]:
    """
    MFDFA trên n_runs chuỗi make(returns, seed=...), mỗi chuỗi một seed.
    Trả về lần chạy có Δα đứng giữa (trung vị dưới khi n_runs chẵn, nên Δα và đường vẽ cùng một chuỗi),
    kèm "seed" để dựng lại chuỗi đó, và Δα của mọi lần.
    """
    runs = Parallel(n_jobs=-1)(
        delayed(lambda seed: mfdfa(make(returns, seed=seed)))(SETTINGS.SEED + i) for i in range(n_runs)
    )
    widths = np.array([run["delta_alpha"] for run in runs])
    middle = int(np.argsort(widths)[(n_runs - 1) // 2])
    return {**runs[middle], "seed": SETTINGS.SEED + middle}, widths


def run_stage3_pipeline():
    set_seed(SETTINGS.SEED)
    print("Bắt đầu Pipeline Giai đoạn 3: Hurst Exponent & Fractal Analysis")

    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    warn_if_mock(processed_dir)
    daily_clean_path = processed_dir / "daily_clean.parquet"
    dollar_bars_path = processed_dir / "dollar_bars.parquet"

    # BƯỚC 1: VALIDATION TRÊN DỮ LIỆU TỔNG HỢP (SYNTHETIC VALIDATION)
    print("\n[1/5] Kiểm chứng thuật toán (Validation) trên fGn Synthetic Data")
    target_hursts = [0.3, 0.5, 0.7]

    for target_h in target_hursts:
        fgn_data = generate_fgn(n_samples=2500, H=target_h, seed=42)
        h_rs, _ = rs_hurst(fgn_data, anis_lloyd_correct=True)
        h_dfa, _ = dfa_hurst(fgn_data, order=1)

        err_rs = abs(h_rs - target_h)
        err_dfa = abs(h_dfa - target_h)

        print(f"  * Target H = {target_h:.1f} | R/S (Anis-Lloyd): {h_rs:.3f} (Err: {err_rs:.3f}) | DFA-1: {h_dfa:.3f} (Err: {err_dfa:.3f})")
        assert err_dfa < 0.10, f"Lỗi DFA vượt ngưỡng cho phép trên fGn H={target_h}"

    q_check = np.array([-2.0, -1.0, 1.0, 2.0])
    h_cascade = mfdfa(generate_binomial_cascade(n_levels=12, p=0.6), q_list=q_check)["h_q"]
    h_theory = binomial_cascade_hq(q_check, p=0.6)
    for q, h_est, h_true in zip(q_check, h_cascade, h_theory):
        print(f"  * Binomial cascade q = {q:+.0f} | MFDFA h(q): {h_est:.3f} | Lý thuyết: {h_true:.3f}")
    assert np.max(np.abs(h_cascade - h_theory)) < 0.10, "Lỗi MFDFA vượt ngưỡng cho phép trên binomial cascade"

    print("  => VALIDATION PASSED: Thuật toán khôi phục đúng tham số Hurst lý thuyết!")

    # BƯỚC 2: TÍNH HURST TRÊN DOW JONES 30 DAILY & DOLLAR BARS
    print("\n[2/5] Tính Hurst Exponent trên dữ liệu daily Dow Jones 30")

    if not daily_clean_path.exists():
        print("[Lỗi] Không tìm thấy daily_clean.parquet. Chạy run_stage1.py trước!")
        return

    df_daily = read_parquet_optimized(daily_clean_path)
    # Lấy một mã tiêu biểu hoặc chỉ số DJI
    sym = default_symbol(df_daily)
    s_ret = get_symbol_daily(df_daily, sym)["close"].pct_change().dropna()
    returns = s_ret.to_numpy(dtype=float)

    h_rs_raw, rs_det = rs_hurst(returns, anis_lloyd_correct=True, bootstrap_ci=True, n_boot=50)
    h_dfa_raw, dfa_det = dfa_hurst(returns, order=1)

    print(f"  * {sym} Daily Return Hurst R/S: {h_rs_raw:.4f} [95% CI: ({rs_det['ci_lower']:.3f}, {rs_det['ci_upper']:.3f})]")
    print(f"  * {sym} Daily Return Hurst DFA: {h_dfa_raw:.4f} (R2 = {dfa_det['r2']:.4f})")

    # BƯỚC 3: HURST CỦA RETURN r_t VS ABSOLUTE RETURN |r_t| (LONG MEMORY VOLATILITY)
    print("\n[3/5] So sánh Long Memory: Hurst(r) vs Hurst(|r|)")
    abs_returns = np.abs(returns)

    h_ret_dfa, _ = dfa_hurst(returns, order=1)
    h_abs_dfa, _ = dfa_hurst(abs_returns, order=1)

    print(f"  * Hurst của Return r_t    : {h_ret_dfa:.4f} (0.5 = Random Walk)")
    print(f"  * Hurst của Abs Return |r|: {h_abs_dfa:.4f} (> 0.65 mới gợi ý Volatility Long Memory)")

    null_full = hurst_null_band(returns)
    null_rolling = hurst_null_band(returns, window=250)
    inside = null_full["low"] <= h_ret_dfa <= null_full["high"]
    print(f"  * Vùng nhiễu 95% của DFA khi không có trí nhớ: ({null_full['low']:.3f}, {null_full['high']:.3f}) -> "
          f"Hurst của r_t {'chưa khác 0.5 rõ ràng' if inside else 'khác 0.5'}")

    # BƯỚC 4: PHÂN TÍCH BÓC TÁCH NGUỒN ĐA FRACTAL (MFDFA SURROGATE ANALYSIS)
    print("\n[4/5] Phân tích bóc tách nguồn Đa Fractal (Original vs Shuffle vs Phase Surrogate)")

    mf_orig = mfdfa(returns)
    mf_shuf, shuf_widths = median_surrogate_mfdfa(returns, shuffle_series)
    mf_surr, surr_widths = median_surrogate_mfdfa(returns, phase_randomized_surrogate)

    print(f"  * Gốc (Original)    : Spectrum Width Delta Alpha = {mf_orig['delta_alpha']:.4f}")
    print(f"  * Shuffled (Xáo trộn): Spectrum Width Delta Alpha = {mf_shuf['delta_alpha']:.4f} (Bóc tách Đuôi dày)")
    print(f"  * Phase Surrogate   : Spectrum Width Delta Alpha = {mf_surr['delta_alpha']:.4f} (Giữ Tương quan Tuyến tính, xóa phi tuyến)")
    for name, widths in (("Shuffled", shuf_widths), ("Phase Surrogate", surr_widths)):
        low, high = np.percentile(widths, [5, 95])
        print(f"    {name}: trung vị của {len(widths)} lần, khoảng 5-95% ({low:.3f}, {high:.3f}); "
              f"{(widths >= mf_orig['delta_alpha']).mean():.1%} số lần có Δα không nhỏ hơn chuỗi gốc")
    save_figure("Hinh_10_MFDFA_hq_va_pho_da_fractal", plot_mfdfa,
                {"Chuỗi gốc": mf_orig, "Xáo trộn": mf_shuf, "Ngẫu nhiên hóa pha": mf_surr})

    # BƯỚC 5: ROLLING HURST & LƯU KẾT QUẢ
    print("\n[5/5] Tính Rolling Hurst (250 phiên) và lưu kết quả")
    # step=1: giai đoạn 6 cần Hurst cho mọi phiên
    df_rolling = compute_rolling_hurst(s_ret, window=250, step=1, method="dfa")
    in_band = df_rolling["hurst"].between(null_rolling["low"], null_rolling["high"]).mean()
    print(f"  -> {len(df_rolling)} giá trị Hurst trên {len(s_ret)} phiên; {in_band:.0%} nằm trong vùng nhiễu "
          f"({null_rolling['low']:.3f}, {null_rolling['high']:.3f})")

    out_rolling_path = processed_dir / "rolling_hurst.parquet"
    df_rolling.to_parquet(out_rolling_path)
    print(f"  -> Đã lưu Rolling Hurst tại: {out_rolling_path}")

    # Lưu tổng hợp chỉ số Hurst
    summary_df = pd.DataFrame([{
        "symbol": sym,
        "hurst_rs": h_rs_raw,
        "hurst_dfa_return": h_ret_dfa,
        "hurst_dfa_abs_return": h_abs_dfa,
        "dfa_null_low": null_full["low"],
        "dfa_null_high": null_full["high"],
        "rolling_null_low": null_rolling["low"],
        "rolling_null_high": null_rolling["high"],
        "mfdfa_delta_alpha": mf_orig["delta_alpha"],
        "mfdfa_shuffled_delta_alpha": mf_shuf["delta_alpha"],
        "mfdfa_surrogate_delta_alpha": mf_surr["delta_alpha"],
        # Dashboard dựng lại hai đường phổ từ các seed này
        "mfdfa_shuffled_seed": mf_shuf["seed"],
        "mfdfa_surrogate_seed": mf_surr["seed"],
        "mfdfa_n_surrogates": N_SURROGATES
    }])
    summary_path = processed_dir / "fractal_summary.parquet"
    summary_df.to_parquet(summary_path)
    print(f"  -> Đã lưu Báo cáo Fractal Summary tại: {summary_path}")

    print("\n[V] Hoàn thành xuất sắc Pipeline Giai đoạn 3: Hurst & Fractal Analysis!")


if __name__ == "__main__":
    run_stage3_pipeline()
