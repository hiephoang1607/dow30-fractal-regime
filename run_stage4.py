"""
Script chạy toàn bộ Pipeline Giai đoạn 4: Structural Breaks Analysis:
1. Load dữ liệu Daily Clean & Rolling Hurst từ Giai đoạn 1 & 3.
2. Kiểm định Chow Test trên các sự kiện lịch sử đã biết (COVID 02/2020, thị trường giảm 2022, sốc thuế quan 04/2025).
3. Kiểm định Sup-F (Quandt-Andrews) cho điểm gãy chưa biết ngày.
4. Kiểm định CUSUM OLS tính ổn định cấu trúc.
5. Chạy thuật toán PELT trên 3 chuỗi chỉ báo: Lợi suất (r_t), log biên độ ngày, Rolling Hurst.
6. Áp dụng Consensus Engine lọc mốc gãy được ít nhất 2 nguồn đồng thuận.
7. Đánh giá chỉ số ruptures.metrics và lưu file kết quả.
8. Lưu Hình 12 (Sup-F), Hình 13 (CUSUM) và Hình 14 (hai chuỗi đưa vào PELT cùng các mốc sự kiện) vào figures/.
"""
import pandas as pd
import numpy as np

from src.config import SETTINGS, set_seed
from src.io import read_parquet_optimized, get_symbol_daily, default_symbol
from src.provenance import warn_if_mock
from src.figures import plot_break_series, plot_cusum, plot_sup_f, save_figure
from src.breaks import (
    CUSUM_CRITICAL_5PCT,
    chow_test,
    chow_test_volatility,
    quandt_andrews_sup_f,
    cusum_ols_breaks,
    cusum_path,
    detect_pelt_breaks,
    consensus_breaks,
    evaluate_break_metrics_from_dates
)


# Mốc tham khảo
KNOWN_EVENTS = {
    "COVID_Feb2020": "2020-02-24",         # phiên giảm mạnh đầu tiên của đợt COVID
    "Bear_Market_Jan2022": "2022-01-05",   # ngay sau đỉnh đóng cửa đầu năm 2022
    "Global_Unwind_Aug2024": "2024-08-05",
    "Tariff_Shock_Apr2025": "2025-04-03"   # phiên đầu tiên sau công bố thuế quan 02/04/2025
}
EVENT_NAMES = {   # tên ngắn ghi trên hình
    "COVID_Feb2020": "COVID", "Bear_Market_Jan2022": "Bear 2022",
    "Global_Unwind_Aug2024": "Unwind 8/2024", "Tariff_Shock_Apr2025": "Thuế quan 4/2025"
}


def run_stage4_pipeline():
    set_seed(SETTINGS.SEED)
    print("Bắt đầu Pipeline Giai đoạn 4: Structural Breaks Analysis")

    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    warn_if_mock(processed_dir)
    daily_clean_path = processed_dir / "daily_clean.parquet"
    rolling_hurst_path = processed_dir / "rolling_hurst.parquet"

    if not daily_clean_path.exists():
        print("[Lỗi] Thiếu file daily_clean.parquet. Chạy run_stage1.py trước!")
        return

    # 1. LOAD DỮ LIỆU 
    print("\n[1/6] Load dữ liệu Daily Clean & Rolling Hurst")
    df_daily = read_parquet_optimized(daily_clean_path)
    sym = default_symbol(df_daily)
    sub_df = get_symbol_daily(df_daily, sym)

    # Chuỗi 1: Lợi suất ngày r_t
    ret_series = sub_df["close"].pct_change().dropna()

    # Chuỗi 2: log biên độ ngày ln(ln(H/L)), đo biến động của từng phiên.
    # Không dùng rolling volatility: các cửa sổ chồng nhau tạo ra điểm gãy giả.
    log_range = np.log(sub_df["high"] / sub_df["low"])
    vol_series = np.log(log_range[log_range > 0])

    # Chuỗi 3: Rolling Hurst, lấy mỗi 20 phiên để giảm chồng lấn 
    if rolling_hurst_path.exists():
        hurst_series = read_parquet_optimized(rolling_hurst_path)["hurst"].dropna().iloc[::20]
    else:
        print("[Cảnh báo] Không có rolling_hurst.parquet: bỏ qua PELT trên Hurst.")
        hurst_series = pd.Series(dtype=float)

    # 2. CHOW TEST TRÊN CÁC MỐC LỊCH SỬ ĐÃ BIẾT
    print("\n[2/6] Chow Test trên các sự kiện lịch sử đã biết")
    min_date = ret_series.index.min()
    max_date = ret_series.index.max()
    test_rows = []
    true_dates = []  # chỉ các sự kiện nằm trong khung dữ liệu

    for event_name, event_date_str in KNOWN_EVENTS.items():
        dt = pd.to_datetime(event_date_str)
        
        if dt < min_date or dt > max_date:
            print(f"  * [Bỏ qua] {event_name} ({event_date_str}): Nằm ngoài khung dữ liệu [{min_date.strftime('%Y-%m-%d')} - {max_date.strftime('%Y-%m-%d')}]")
            continue
        true_dates.append(dt)

        # Hai thước đo biến động: bình phương lợi suất và log biên độ ngày (ít bị vài phiên cực đoan chi phối)
        results = {
            "Bình phương lợi suất": chow_test_volatility(ret_series, int(ret_series.index.searchsorted(dt))),
            "Log biên độ ngày": chow_test(vol_series, int(vol_series.index.searchsorted(dt)), hac=True)
        }
        for measure, res in results.items():
            print(f"  * {event_name} | {measure}: Wald = {res['f_stat']:.3f}, p = {res['p_value']:.4f} -> Is Break: {res['is_break']}")
            test_rows.append({"test": "Chow (HAC)", "target": f"{event_name} ({event_date_str})", "series": measure,
                              "stat": res["f_stat"], "p_value": res["p_value"], "is_break": res["is_break"]})

    # 3. QUANDT-ANDREWS SUP-F TEST
    print("\n[3/6] Quandt-Andrews Sup-F Test (Điểm gãy chưa biết ngày)")
    sup_f_res = quandt_andrews_sup_f(ret_series, trimming=0.15)
    print(f"  -> Sup-F Stat: {sup_f_res['sup_f']:.4f} tại ngày: {sup_f_res['best_date']} (p-val bootstrap = {sup_f_res['p_value']:.4f})")
    test_rows.append({"test": "Sup-F (wild bootstrap)", "target": "Ngày chưa biết", "series": "Trung bình lợi suất",
                      "stat": sup_f_res["sup_f"], "p_value": sup_f_res["p_value"], "is_break": sup_f_res["p_value"] < 0.05})

    # 4. CUSUM OLS TEST
    print("\n[4/6] BÁO CÁO CUSUM OLS")
    print("  Mục tiêu: kiểm tra độ ổn định của biến động, đã hiệu chỉnh tự tương quan (HAC).")
    for measure, res in {
        "Bình phương lợi suất": cusum_ols_breaks(ret_series, test_volatility=True),
        "Log biên độ ngày": cusum_ols_breaks(vol_series, test_volatility=False)
    }.items():
        conclusion = "có dấu hiệu mất ổn định" if res["is_break"] else "chưa đủ bằng chứng mất ổn định"
        print(f"  * {measure}: CUSUM = {res['stat']:.4f}, p = {res['p_value']:.4f} -> {conclusion}")
        test_rows.append({"test": "CUSUM (HAC)", "target": "Toàn chuỗi", "series": measure,
                          "stat": res["stat"], "p_value": res["p_value"], "is_break": res["is_break"]})
    pd.DataFrame(test_rows).to_parquet(processed_dir / "structural_break_tests.parquet")

    # 5. THUẬT TOÁN PELT TRÊN 3 CHUỖI CHỈ BÁO
    print("\n[5/6] Chạy PELT Algorithm (Ruptures) trên 3 chuỗi chỉ báo...")
    # Hệ số penalty chọn sao cho trên GARCH mô phỏng không có điểm gãy, tỷ lệ báo giả không quá 5%:
    # 2 cho biến động (có hiệu chỉnh tự tương quan), 4 cho lợi suất. Không chọn theo kết quả trên dữ liệu thật.
    # Lợi suất dùng l2 (đổi trung bình) thay vì rbf, vì rbf chủ yếu bắt đổi biến động, tức trùng nguồn thứ hai.
    detected_dict = {
        "pelt_returns": detect_pelt_breaks(
            ret_series, model="l2", min_size=20, pen_multiplier=4.0)["dates"],
        "pelt_volatility": detect_pelt_breaks(
            vol_series, model="l2", min_size=20, pen_multiplier=2.0, autocorr_adjust=True)["dates"],
        "pelt_hurst": detect_pelt_breaks(
            hurst_series, model="l2", min_size=5, pen_multiplier=2.0, autocorr_adjust=True)["dates"],
        "sup_f": [sup_f_res["best_date"]] if sup_f_res["p_value"] < 0.05 else []
    }

    for key, dates in detected_dict.items():
        print(f"  * {key}: Tìm thấy {len(dates)} điểm gãy {[f'{d:%Y-%m-%d}' for d in dates]}")

    # 6. CONSENSUS FILTER (ÍT NHẤT 2 NGUỒN)
    print("\n[6/6] Lọc điểm gãy có ít nhất 2 nguồn đồng thuận (Consensus Engine)")
    consensus_list = consensus_breaks(detected_dict, margin_days=20, min_votes=2)

    if not consensus_list:
        print("Không có điểm gãy nào đạt đồng thuận.")

    print(f"  => Danh sách điểm gãy ĐỒNG THUẬN ({len(consensus_list)} điểm):")
    for c_date in consensus_list:
        print(f"  [Thoát] {c_date.strftime('%Y-%m-%d')}")

    metrics = evaluate_break_metrics_from_dates(
        full_index=ret_series.index,
        true_dates=true_dates,
        pred_dates=consensus_list,
        margin=20
    )
    
    print(f"\n  -> Ruptures Metrics Evaluation (consensus):")
    print(f"     Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | F1-Score: {metrics['f1_score']:.4f} | Ground Truth Points : {metrics.get('num_true', 0)} | Predicted Points : {metrics.get('num_pred', 0)}")

    print("\n  -> Metrics theo từng nguồn phát hiện:")
    for source_name, source_dates in detected_dict.items():
        source_metrics = evaluate_break_metrics_from_dates(
            full_index=ret_series.index,
            true_dates=true_dates,
            pred_dates=source_dates,
            margin=20
        )
        print(
            f"     {source_name}: Precision: {source_metrics['precision']:.4f} | "
            f"Recall: {source_metrics['recall']:.4f} | "
            f"F1-Score: {source_metrics['f1_score']:.4f} | "
            f"Ground Truth Points: {source_metrics.get('num_true', 0)} | "
            f"Predicted Points: {source_metrics.get('num_pred', 0)}"
        )

    # Lưu kết quả ra file
    rows = [(d, "consensus", True) for d in consensus_list]
    rows += [(d, name, False) for name, dates in detected_dict.items() for d in dates]
    breaks_df = pd.DataFrame(rows, columns=["break_date", "source", "is_consensus_break"])
    breaks_df["break_date"] = pd.to_datetime(breaks_df["break_date"]).astype("datetime64[ns]")
    breaks_df["is_consensus_break"] = breaks_df["is_consensus_break"].astype(bool)
    breaks_df.insert(1, "symbol", sym)
    out_path = processed_dir / "structural_breaks.parquet"
    breaks_df.to_parquet(out_path)
    print(f"\n  -> Đã lưu danh sách Structural Breaks tại: {out_path}")

    if "f_sequence" in sup_f_res:
        save_figure("Hinh_12_kiem_dinh_SupF", plot_sup_f, sup_f_res)
    save_figure("Hinh_13_kiem_dinh_CUSUM", plot_cusum, {
        measure: (cusum_path(series, squared), cusum_path(series, squared, hac=False))
        for measure, series, squared in (("Bình phương lợi suất", ret_series, True), ("Log biên độ ngày", vol_series, False))
    }, CUSUM_CRITICAL_5PCT)
    save_figure("Hinh_14_loi_suat_bien_do_va_su_kien", plot_break_series,
                returns=ret_series, log_range=vol_series, return_breaks=detected_dict["pelt_returns"],
                events={EVENT_NAMES[key]: date for key, date in KNOWN_EVENTS.items()})

    print("\n[V] Hoàn thành xuất sắc Pipeline Giai đoạn 4: Structural Breaks Analysis!")


if __name__ == "__main__":
    run_stage4_pipeline()
