"""
Script chạy toàn bộ Pipeline Giai đoạn 6: Regime Detection & Hold-out 2025 Protocol:
1. Load dữ liệu Daily Clean, Volatility Estimators (YZ), và Rolling Hurst.
2. Chuẩn bị đặc trưng: r_t, vol_YZ, H và các đặc trưng xu hướng (MA200, độ dốc, momentum).
3. Tạo Ex-post Teacher Labels bằng thuật toán Lunde-Timmermann (+/-20%).
4. Chia dữ liệu: Train <= 2024, Hold-out Test = 2025.
5. Huấn luyện Causal Filtered Gaussian HMM trên Train <= 2024.
6. Chạy duy nhất 1 lần trên Hold-out 2025 bằng Filtered Probability (không nhìn trước).
7. So sánh hiệu năng HMM vs MA200 Baseline vs Persistence vs Majority Class.
8. Đánh giá cuốn chiếu (walk-forward) trên từng năm trước 2025, báo cáo riêng với hold-out.
   Cấu hình HMM được chọn trên các năm này, rồi mới chạy một lần trên 2025.
9. Thống kê đặc tính Return/Vol theo Regime và xuất file data/processed/regime_predictions.parquet.
10. Lưu Hình 2 (giá và nhãn tham chiếu), Hình 18 (so cấu hình HMM), Hình 19 (ma trận nhầm lẫn)
    và Hình 20 (accuracy từng năm) vào figures/.

Sau phần chính là hai đánh giá bổ sung, chỉ ghi vào long_history/ và label_sensitivity/, không đổi kết quả ở trên:
- Lịch sử dài: chấm lại cấu hình đã chốt trên DJI, Nasdaq và S&P 500 qua nhiều giai đoạn Bear.
- Độ nhạy: gán lại nhãn tham chiếu với 39 bộ ngưỡng rồi chấm lại các dự đoán đó.

    python run_stage6.py                  # phần chính, rồi hai đánh giá bổ sung từ dự đoán đã lưu
    python run_stage6.py --figures-only   # chỉ vẽ lại Hình 2, 18, 19, 20 từ kết quả đã lưu (vài giây)
    python run_stage6.py --long-only      # chỉ hai đánh giá bổ sung (khoảng 2 phút)
    python run_stage6.py --train-long     # huấn luyện lại trên lịch sử dài (thêm khoảng 40 phút)
    python run_stage6.py --refresh-long   # tải lại giá lịch sử dài rồi huấn luyện lại
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import numpy as np
from joblib import Parallel, delayed

from src.config import SETTINGS, set_seed
from src.io import read_parquet_optimized, get_symbol_daily, default_symbol
from src.figures import (
    plot_accuracy_by_year, plot_config_comparison, plot_confusion_matrices, plot_price_regimes, save_figure
)
from src.label_sensitivity import BASE, label_grid, low_vol_rule, plot_sensitivity, score_labels
from src.long_history import (
    FIXED_CONFIG, INDICES, LAST_TEST_YEAR, MIN_TRAIN, SELECTION_START_YEAR,
    build_features, combine_seeds, episode_table, plot_regime_timeline, score_table
)
from src.provenance import warn_if_mock
from src.regimes import (
    lunde_timmermann_labels,
    majority_label,
    RuleBasedMA200Baseline,
    evaluate_regime_predictions,
    compute_regime_stats,
    monthly_rule_regimes,
    HMM_CONFIGS,
    HMM_SEEDS,
    PROB_COLUMNS,
    summarize_fit_info,
    seed_filtered_probabilities,
    select_hmm_config,
    trend_features,
    walk_forward_predictions
)

MIN_TRAIN_SESSIONS = 250
MIN_TEST_SESSIONS = 40
MIN_REGIME_DAYS = 60      # ít hơn thì lợi suất quy năm không có ý nghĩa
WALK_FORWARD_LAST_YEAR = 2024   # không đụng tới hold-out 2025
WALK_FORWARD_MIN_TRAIN = 500
FEATURES = sorted({f for features in HMM_CONFIGS.values() for f in features})


def summarize_walk_forward(wf: pd.DataFrame) -> pd.DataFrame:
    """Bảng đánh giá gộp mọi năm và theo từng năm, cho HMM và hai baseline."""
    models = {
        "Filtered_HMM_3State": "pred_hmm_filtered",
        "Baseline_MA200_Slope": "pred_ma200",
        "Baseline_Majority_Class": "pred_majority"
    }
    groups = [("Tất cả", wf)] + [(str(year), g) for year, g in wf.groupby("test_year")]
    rows = []
    for period, group in groups:
        for name, col in models.items():
            rep = evaluate_regime_predictions(group["teacher_label"], group[col], name)
            rows.append({
                "Period": period, "Model": name, "Sessions": rep["count"],
                "Accuracy": rep["accuracy"],
                "Acc CI Low": rep["accuracy_ci_95"][0], "Acc CI High": rep["accuracy_ci_95"][1],
                "Bal Accuracy": rep["balanced_accuracy"], "Macro F1": rep["macro_f1"],
                **{f"True {label}": int((group["teacher_label"] == code).sum())
                   for code, label in enumerate(["Bear", "Sideways", "Bull"])}
            })
    return pd.DataFrame(rows)


def print_fit_stability(info: dict) -> None:
    """In một dòng tổng kết độ ổn định EM"""
    print(f"  -> Độ ổn định EM: {info['Unstable Fits']}/{info['Fits']} lần huấn luyện có log-likelihood giảm ở vòng cuối; "
          f"{info['Unstable Selected']}/{info['Models']} mô hình được giữ lại thuộc nhóm này "
          f"(giảm nhiều nhất {info['Max Selected Drop']:.4f}); "
          f"{info['Max Iter Selected']}/{info['Models']} mô hình được giữ lại dừng vì hết số vòng lặp.")


def save_main_figures() -> None:
    """Hình 2, 18, 19 và 20, vẽ từ các file mà phần chính đã lưu, không huấn luyện lại."""
    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    daily_clean_path = processed_dir / "daily_clean.parquet"
    if not daily_clean_path.exists():
        print("[Lỗi] Thiếu file daily_clean.parquet. Chạy run_stage1.py trước!")
        return
    df_daily = read_parquet_optimized(daily_clean_path)
    sym = default_symbol(df_daily)
    close = get_symbol_daily(df_daily, sym)["close"]
    save_figure("Hinh_02_gia_DJI_va_regime_tham_chieu", plot_price_regimes,
                close, lunde_timmermann_labels(close, trend_threshold=0.20), sym)

    paths = [processed_dir / f"{name}.parquet"
             for name in ("regime_model_selection", "regime_walkforward_predictions", "regime_walkforward")]
    if not all(path.exists() for path in paths):
        print("  [BỎ QUA] Hình 18, 19, 20: chưa có kết quả walk-forward. Chạy `python run_stage6.py`.")
        return
    selection, wf, wf_summary = (pd.read_parquet(path) for path in paths)
    period = f"{wf['test_year'].min()}–{wf['test_year'].max()}"
    save_figure("Hinh_18_so_sanh_7_cau_hinh_HMM", plot_config_comparison, selection, period, len(HMM_SEEDS))
    save_figure("Hinh_19_ma_tran_nham_lan", plot_confusion_matrices, wf)
    save_figure("Hinh_20_accuracy_walk_forward_theo_nam", plot_accuracy_by_year, wf_summary)


def run_stage6_pipeline():
    set_seed(SETTINGS.SEED)
    print("Bắt đầu Pipeline Giai đoạn 6: Regime Detection & Hold-out 2025 Protocol")

    processed_dir = SETTINGS.PROCESSED_DATA_DIR
    warn_if_mock(processed_dir)
    daily_clean_path = processed_dir / "daily_clean.parquet"
    vol_path = processed_dir / "volatility_estimates.parquet"
    hurst_path = processed_dir / "rolling_hurst.parquet"

    if not daily_clean_path.exists():
        print("[Lỗi] Thiếu file daily_clean.parquet. Chạy run_stage1.py trước!")
        return

    # 1. LOAD DỮ LIỆU & CHUẨN BỊ FEATURES
    print("\n[1/6] Load dữ liệu và chuẩn bị Đặc trưng (return, vol_YZ, Hurst, xu hướng)")
    df_daily = read_parquet_optimized(daily_clean_path)
    sym = default_symbol(df_daily)
    sub = get_symbol_daily(df_daily, sym)
    sub["return"] = sub["close"].pct_change()

    # Feature 2: Volatility YZ 
    if vol_path.exists():
        sub["volatility"] = read_parquet_optimized(vol_path)["vol_yang_zhang_20"].reindex(sub.index)
    else:
        print("  [Cảnh báo] Không có volatility_estimates.parquet: dùng rolling std 20 phiên.")
        sub["volatility"] = sub["return"].rolling(20).std() * np.sqrt(SETTINGS.TRADING_DAYS)

    # Feature 3: Rolling Hurst. ffill chỉ dùng giá trị đã biết tại thời điểm t.
    if hurst_path.exists():
        hurst = read_parquet_optimized(hurst_path)["hurst"]
        sub["hurst"] = hurst.reindex(sub.index.union(hurst.index)).ffill().reindex(sub.index)
    else:
        print("  [Lỗi] Thiếu rolling_hurst.parquet. Chạy run_stage3.py trước!")
        return

    # 2. GÁN NHÃN TEACHER VÀ BASELINE TRÊN CHUỖI GIÁ ĐẦY ĐỦ 
    # Phải làm trước khi bỏ các phiên thiếu feature, nếu không chuỗi giá bị thủng.
    print("\n[2/6] Tạo Ex-post Teacher Labels (Lunde-Timmermann +/-20%, Sideways: 60 phiên trong biên độ 5%)")
    sub["teacher_label"] = lunde_timmermann_labels(sub["close"], trend_threshold=0.20)
    sub["pred_ma200"] = RuleBasedMA200Baseline(window=200, slope_window=10).predict(sub["close"])
    # Persistence dùng nhãn teacher của hôm qua. Nhãn này nhìn tương lai, nên đây là mốc so sánh
    # chứ không phải mô hình chạy được trong thực tế.
    sub["pred_persistence"] = sub["teacher_label"].shift(1)
    full_close = sub["close"].copy()
    sub = sub.join(trend_features(full_close))
    sub = sub.dropna(subset=FEATURES + ["pred_persistence"])
    sub["pred_persistence"] = sub["pred_persistence"].astype(int)

    # 3. CHIA TRAIN VÀ HOLD-OUT 
    print("\n[3/6] Phân chia dữ liệu Train và Hold-out Test")
    is_2025 = sub.index.year == 2025
    if is_2025.any():
        train_mask, test_mask = sub.index.year <= 2024, is_2025
        holdout_name = "năm 2025"
    else:
        split_idx = int(len(sub) * 0.8)
        train_mask = np.arange(len(sub)) < split_idx
        test_mask = ~train_mask
        holdout_name = "20% cuối chuỗi"
        print("  [Cảnh báo] Dữ liệu không có năm 2025: hold-out là 20% cuối chuỗi, không phải hold-out 2025.")

    n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
    print(f"  -> Train: {n_train} phiên | Hold-out ({holdout_name}): {n_test} phiên")
    if n_train < MIN_TRAIN_SESSIONS or n_test < MIN_TEST_SESSIONS:
        print(
            f"[Lỗi] Cần ít nhất {MIN_TRAIN_SESSIONS} phiên train và {MIN_TEST_SESSIONS} phiên hold-out. "
            "Nạp thêm nhiều năm dữ liệu daily rồi chạy lại từ giai đoạn 1."
        )
        return

    # 4. CHỌN CẤU HÌNH TRÊN CÁC NĂM TRƯỚC HOLD-OUT, RỒI HUẤN LUYỆN TRÊN TRAIN 
    walk_forward_path = processed_dir / "regime_walkforward.parquet"
    walk_forward_pred_path = processed_dir / "regime_walkforward_predictions.parquet"
    selection_path = processed_dir / "regime_model_selection.parquet"
    walk_forward_path.unlink(missing_ok=True)
    walk_forward_pred_path.unlink(missing_ok=True)
    selection_path.unlink(missing_ok=True)

    print(f"\n[4/6] So {len(HMM_CONFIGS)} cấu hình HMM bằng walk-forward tới {WALK_FORWARD_LAST_YEAR} "
          f"(tiêu chí: balanced accuracy trung bình qua {len(HMM_SEEDS)} seed)")
    best_config, selection, wf = select_hmm_config(
        sub, full_close, WALK_FORWARD_LAST_YEAR,
        min_train_sessions=WALK_FORWARD_MIN_TRAIN
    )
    if selection.empty:
        print(f"  [Cảnh báo] Không đủ dữ liệu trước hold-out để chọn cấu hình: dùng cấu hình '{best_config}'.")
    else:
        selection.to_parquet(selection_path)
        stability_cols = ["Models", "Fits", "Unstable Fits", "Unstable Selected", "Max Selected Drop", "Max Iter Selected"]
        print(selection.drop(columns=stability_cols).round(4).to_string(index=False))
        totals = selection[stability_cols].sum().to_dict()
        totals.update({k: int(v) for k, v in totals.items()})
        totals["Max Selected Drop"] = selection["Max Selected Drop"].max()
        print_fit_stability(totals)
    print(f"  -> Cấu hình dùng cho hold-out: {best_config} {HMM_CONFIGS[best_config]}")

    def filtered_probabilities(features: list) -> tuple:
        """Fit trên train; lọc nhân quả liên tục từ train sang hold-out. Trả về xác suất từng seed, độ ổn định EM."""
        return seed_filtered_probabilities(sub.loc[train_mask, features].to_numpy(), sub[features].to_numpy())

    # 5. DỰ ĐOÁN VÀ ĐÁNH GIÁ TRÊN HOLD-OUT
    print(f"\n[5/6] Đánh giá trên Hold-out ({holdout_name})...")
    # Dự đoán cuối lấy trung bình xác suất của mọi seed, không chọn seed nào theo kết quả hold-out
    best_probs, best_info = filtered_probabilities(HMM_CONFIGS[best_config])
    orig_probs, orig_info = filtered_probabilities(HMM_CONFIGS["goc"])
    seed_probs = {"Filtered_HMM_3State": best_probs, "HMM_Original_Features": orig_probs}
    print_fit_stability(summarize_fit_info(pd.concat([best_info, orig_info])))
    probs_hmm = seed_probs["Filtered_HMM_3State"].mean(axis=0)
    sub["pred_hmm_filtered"] = probs_hmm.argmax(axis=1)
    sub[PROB_COLUMNS] = probs_hmm
    sub["pred_hmm_original"] = seed_probs["HMM_Original_Features"].mean(axis=0).argmax(axis=1)
    sub["pred_majority"] = majority_label(full_close, sub.index[train_mask])

    test_sub = sub.loc[test_mask].copy()
    y_test_teacher = test_sub["teacher_label"]

    single_class = y_test_teacher.nunique() == 1

    # Độ chính xác hold-out của từng seed khởi tạo, để thấy kết quả phụ thuộc khởi tạo đến đâu
    seed_scores = {
        name: [float((p.argmax(axis=1)[test_mask] == y_test_teacher).mean()) for p in probs]
        for name, probs in seed_probs.items()
    }

    # Báo cáo đánh giá các mô hình
    rep_hmm = evaluate_regime_predictions(y_test_teacher, test_sub["pred_hmm_filtered"], "Filtered_HMM_3State")
    rep_orig = evaluate_regime_predictions(y_test_teacher, test_sub["pred_hmm_original"], "HMM_Original_Features")
    rep_ma = evaluate_regime_predictions(y_test_teacher, test_sub["pred_ma200"], "Baseline_MA200_Slope")
    rep_pers = evaluate_regime_predictions(y_test_teacher, test_sub["pred_persistence"], "Baseline_Persistence_ExPost")
    rep_maj = evaluate_regime_predictions(y_test_teacher, test_sub["pred_majority"], "Baseline_Majority_Class")

    print("\n BÁO CÁO HỆ THỐNG PHÂN LOẠI REGIME HOLD-OUT TEST")
    results_summary = pd.DataFrame([{
        "Model": rep["model"],
        "Accuracy": rep["accuracy"],
        "Acc CI Low": rep["accuracy_ci_95"][0],
        "Acc CI High": rep["accuracy_ci_95"][1],
        "Acc Seed Min": min(seed_scores.get(rep["model"], [np.nan])),
        "Acc Seed Max": max(seed_scores.get(rep["model"], [np.nan])),
        "Bal Accuracy": rep["balanced_accuracy"],
        "Macro F1": rep["macro_f1"],
        "Latency (Days)": rep["detection_latency_days"],
        "False Switches": rep["false_switch_count"]
    } for rep in [rep_hmm, rep_orig, rep_ma, rep_pers, rep_maj]])
    results_summary["Hold-out"] = holdout_name
    results_summary["Sessions"] = n_test
    results_summary["Single Class"] = single_class
    print(results_summary.round(4).to_string(index=False))
    print("\n  -> Phân bố nhãn teacher trên hold-out (0 Bear, 1 Sideways, 2 Bull):",
          y_test_teacher.value_counts().sort_index().to_dict())
    if single_class:
        print("  [Cảnh báo] Hold-out chỉ có MỘT lớp nhãn teacher: Accuracy ở đây chỉ là tỷ lệ phiên dự đoán đúng lớp đó,\n"
              "            Majority/Persistence đạt 100% một cách hiển nhiên và Latency không tính được.\n"
              "            Hãy dùng bảng walk-forward bên dưới làm kết quả chính.")
    print("  -> Confusion matrix của HMM (hàng: teacher, cột: dự đoán):")
    print(rep_hmm["confusion_matrix"])

    # 5b. ĐÁNH GIÁ CUỐN CHIẾU TRÊN CÁC NĂM TRƯỚC HOLD-OUT 
    if wf.empty:
        print("\n  [Cảnh báo] Không đủ dữ liệu trước 2025 để đánh giá cuốn chiếu.")
    else:
        wf_summary = summarize_walk_forward(wf)
        wf_summary.to_parquet(walk_forward_path)
        wf.to_parquet(walk_forward_pred_path)
        print(f"\n ĐÁNH GIÁ CUỐN CHIẾU {wf['test_year'].min()}-{wf['test_year'].max()} "
              "(mỗi năm chỉ học từ các năm trước)")
        print(wf_summary.round(4).to_string(index=False))
        print("  -> Confusion matrix của HMM, gộp mọi năm (hàng: teacher, cột: dự đoán):")
        print(evaluate_regime_predictions(wf["teacher_label"], wf["pred_hmm_filtered"])["confusion_matrix"])

    # 6. THỐNG KÊ RETURN/VOL THEO REGIME & LƯU FILE 
    print("\n[6/6] Thống kê đặc tính Lợi suất & Biến động theo Trạng thái HMM...")
    # Lợi suất ngày t được gán cho regime biết ở cuối ngày t-1; nếu dùng regime cùng ngày thì
    # chính lợi suất đó đã góp phần quyết định regime.
    test_sub["regime_prev_day"] = sub["pred_hmm_filtered"].shift(1).loc[test_sub.index].astype(int)
    regime_stats_df = compute_regime_stats(
        test_sub,
        return_col="return",
        vol_col="volatility",
        regime_col="regime_prev_day"
    )
    regime_stats_df["too_few_days"] = regime_stats_df["days_count"] < MIN_REGIME_DAYS
    print("\n  -> Bảng Thống kê Đặc tính Lợi suất & Volatility theo Regime (Hold-out):")
    print(regime_stats_df.to_string(index=False))

    # Lưu kết quả
    out_pred_path = processed_dir / "regime_predictions.parquet"
    out_sum_path = processed_dir / "regime_summary.parquet"

    test_sub.to_parquet(out_pred_path)
    regime_stats_df.to_parquet(out_sum_path)
    results_summary.to_parquet(processed_dir / "regime_evaluation.parquet")

    # Heatmap mã x tháng, theo quy tắc MA200 (áp dụng như nhau cho mọi mã)
    heatmap_df = pd.DataFrame({
        symbol: monthly_rule_regimes(get_symbol_daily(df_daily, symbol)["close"])
        for symbol in sorted(df_daily["symbol"].astype(str).unique())
    }).T
    heatmap_df = heatmap_df.reindex(columns=sorted(heatmap_df.columns))
    heatmap_df.to_parquet(processed_dir / "regime_heatmap.parquet")

    print(f"\n  -> Đã lưu Regime Predictions tại: {out_pred_path}")
    print(f"  -> Đã lưu Regime Summary tại: {out_sum_path}")
    save_main_figures()

    print("\n KẾT LUẬN PROTOCOL ĐỊNH LƯỢNG:")
    print("  1. Độ chính xác được báo cáo kèm khoảng tin cậy Block-Bootstrap 95% CI.")
    print("  2. Filtered HMM chỉ dùng dữ liệu tới thời điểm t; nhãn teacher là ex-post, chỉ để đánh giá.")
    if rep_hmm["accuracy"] <= max(rep_ma["accuracy"], rep_maj["accuracy"]):
        print("  3. HMM CHƯA vượt baseline MA200 / majority-class trên hold-out này.")
    if single_class:
        print("  4. Hold-out chỉ có một lớp nhãn, KHÔNG đủ để kết luận về khả năng phân loại regime.")

    print("\n[V] Hoàn thành xuất sắc Pipeline Giai đoạn 6: Regime Analysis!")


# Phần 2: LỊCH SỬ DÀI (NHIỀU GIAI ĐOẠN BEAR)

# Tên lần chạy -> (chỉ số, biến động, ngày bắt đầu, các cấu hình)
RUNS = {
    "DJI": ("DJI", "yang_zhang", None, list(HMM_CONFIGS)),
    "DJI_tu_2015": ("DJI", "yang_zhang", "2015-01-01", [FIXED_CONFIG]),   # phải khớp kết quả giai đoạn 6
    "DJI_c2c": ("DJI", "c2c", None, [FIXED_CONFIG]),
    "IXIC": ("IXIC", "yang_zhang", None, [FIXED_CONFIG]),
    "GSPC_c2c": ("GSPC", "c2c", None, [FIXED_CONFIG]),
}
TIMELINE_FIGURES = {"DJI": "Hinh_22_trang_thai_DJI_lich_su_dai", "IXIC": "Trang_thai_Nasdaq_lich_su_dai",
                    "GSPC_c2c": "Trang_thai_SP500_lich_su_dai"}


def long_history_dir() -> Path:
    return SETTINGS.PROCESSED_DATA_DIR / "long_history"


def prediction_path(run: str, config: str) -> Path:
    return long_history_dir() / f"du_doan_{run}_{config.replace('+', '_')}.parquet"


def has_long_history() -> bool:
    """Đã có đủ dự đoán và giá của phần lịch sử dài hay chưa."""
    files = [prediction_path(run, c) for run, (*_, configs) in RUNS.items() for c in configs]
    files += [long_history_dir() / "diem_tung_seed.parquet"]
    files += [SETTINGS.RAW_DATA_DIR / "long_history" / f"{name}_daily.parquet" for name in INDICES]
    return all(path.exists() for path in files)


def load_index(name: str, refresh: bool = False) -> pd.DataFrame:
    """Giá ngày của một chỉ số, tới hết 2024 là phần được chấm điểm."""
    path = SETTINGS.RAW_DATA_DIR / "long_history" / f"{name}_daily.parquet"
    if refresh or not path.exists():
        import yfinance as yf
        ticker, start = INDICES[name]
        df = yf.download(ticker, start=start, auto_adjust=False, progress=False, multi_level_index=False)
        if df.empty:
            raise RuntimeError(f"Yahoo không trả về dữ liệu cho {ticker}")
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.rename_axis("date").to_parquet(path)
    return pd.read_parquet(path)


def train_long_history(refresh: bool = False) -> None:
    """Walk-forward cho mọi lần chạy trong RUNS (4 nhân), chỉ ghi vào long_history/."""
    out_dir = long_history_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    daily = {name: load_index(name, refresh) for name in INDICES}
    data = {}
    for run, (name, vol, start, configs) in RUNS.items():
        part = daily[name] if start is None else daily[name].loc[start:]
        data[run] = (build_features(part, vol, with_hurst=len(configs) > 1 or start is not None), part["close"])
        print(f"{run}: {len(data[run][0]):,} phiên có đủ đặc trưng, từ {data[run][0].index[0].date()}")

    jobs = [(run, config, seed) for run, (*_, configs) in RUNS.items() for config in configs for seed in HMM_SEEDS]
    results = Parallel(n_jobs=-1, verbose=1)(
        delayed(walk_forward_predictions)(*data[run], HMM_CONFIGS[config], LAST_TEST_YEAR, MIN_TRAIN, seed)
        for run, config, seed in jobs
    )
    preds, seed_rows = {}, []
    for (run, config, seed), wf in zip(jobs, results):
        preds.setdefault((run, config), []).append(wf)
        first = int(wf["test_year"].min())
        periods = {"Mọi năm": (first, LAST_TEST_YEAR), "Trước 2018": (first, SELECTION_START_YEAR - 1),
                   "2018-2024": (SELECTION_START_YEAR, LAST_TEST_YEAR)}
        for period, (a, b) in periods.items():
            part = wf[wf["test_year"].between(a, b)]
            if len(part):
                rep = evaluate_regime_predictions(part["teacher_label"], part["pred_hmm_filtered"])
                seed_rows.append({"Lần chạy": run, "Cấu hình": config, "Giai đoạn": period, "Seed": seed,
                                  "Balanced accuracy": rep["balanced_accuracy"], "Accuracy": rep["accuracy"]})
    seeds = pd.DataFrame(seed_rows)
    seeds.to_parquet(out_dir / "diem_tung_seed.parquet")

    for (run, config), runs in preds.items():
        combine_seeds(runs).to_parquet(prediction_path(run, config))
    print(f"\nXong phần dự đoán sau {(time.time() - t0) / 60:.1f} phút.")


def report_long_history() -> None:
    """Lập bảng điểm, bảng từng giai đoạn Bear và hình từ các dự đoán đã lưu."""
    out_dir = long_history_dir()
    seeds = pd.read_parquet(out_dir / "diem_tung_seed.parquet")
    scores, episodes = [], []
    for run, config in [(run, c) for run, (*_, configs) in RUNS.items() for c in configs]:
        wf = pd.read_parquet(prediction_path(run, config))
        close = load_index(RUNS[run][0])["close"]
        first = int(wf["test_year"].min())
        table = score_table(wf, {f"{first}-2024": (first, 2024), f"{first}-2017": (first, 2017), "2018-2024": (2018, 2024)})
        table.insert(0, "Cấu hình", config)
        table.insert(0, "Lần chạy", run)
        scores.append(table)
        if config == FIXED_CONFIG:
            ep = episode_table(wf, close)
            ep.insert(0, "Lần chạy", run)
            episodes.append(ep)
            if run in TIMELINE_FIGURES:
                title = f"{RUNS[run][0]}: nhãn tham chiếu và dự đoán walk-forward {first}-{LAST_TEST_YEAR}"
                save_figure(TIMELINE_FIGURES[run], plot_regime_timeline, wf, close, title)
    scores = pd.concat(scores, ignore_index=True)
    episodes = pd.concat(episodes, ignore_index=True)
    scores.to_parquet(out_dir / "bang_diem.parquet")
    episodes.to_parquet(out_dir / "tung_giai_doan_bear.parquet")

    pd.set_option("display.width", 250, "display.max_columns", 40)
    fixed = scores[scores["Cấu hình"] == FIXED_CONFIG]
    print("\n== Cấu hình cố định", FIXED_CONFIG)
    print(fixed.drop(columns="Cấu hình").round(3).to_string(index=False))
    print("\n== Từng giai đoạn Bear")
    print(episodes.to_string(index=False, float_format="%.2f"))
    print("\n== Bảy cấu hình trên DJI (balanced accuracy trung bình qua seed)")
    print(seeds[seeds["Lần chạy"] == "DJI"].groupby(["Giai đoạn", "Cấu hình"])["Balanced accuracy"]
          .agg(["mean", "min", "max"]).round(3).to_string())
    print(f"\nKết quả ở {out_dir}")


# Phần 3: ĐỘ NHẠY VỚI NGƯỠNG NHÃN

# Mẫu -> (lần chạy dài, chỉ số, năm cuối được chấm)
SAMPLES = {
    "DJI 1995-2017": ("DJI", "DJI", 2017), "DJI 1995-2024": ("DJI", "DJI", 2024),
    "S&P 500 1954-2024": ("GSPC_c2c", "GSPC", 2024), "Nasdaq 1975-2024": ("IXIC", "IXIC", 2024),
}


def load_label_sample(name: str) -> tuple:
    """Giá đóng cửa và dự đoán đã lưu của HMM, MA200, MA200 + biến động."""
    run, index, last = SAMPLES[name]
    wf = pd.read_parquet(prediction_path(run, FIXED_CONFIG))
    close = load_index(index)["close"]
    preds = pd.DataFrame({"hmm": wf["pred_hmm_filtered"], "ma200": wf["pred_ma200"]})
    preds["ma200_vol"] = low_vol_rule(close, preds["ma200"])
    return close, preds[wf["test_year"] <= last]


def run_label_sensitivity() -> None:
    """Gán lại nhãn với 39 bộ ngưỡng rồi chấm lại các dự đoán của phần 2."""
    out_dir = SETTINGS.PROCESSED_DATA_DIR / "label_sensitivity"
    data = {name: load_label_sample(name) for name in SAMPLES}
    jobs = [(name, params) for name in SAMPLES for params in label_grid()]
    rows = Parallel(n_jobs=-1)(delayed(score_labels)(*data[name], params) for name, params in jobs)
    table = pd.DataFrame(rows)
    table.insert(0, "sample", [name for name, _ in jobs])
    table["base"] = [params == BASE for _, params in jobs]
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "do_nhay_nguong_nhan.parquet")
    save_figure("Hinh_23_do_nhay_nguong_nhan", plot_sensitivity, table)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    for title, part in (("có quy tắc Sideways", table[table["range"] > 0]), ("không có Sideways", table[table["range"] == 0])):
        print(f"\n== {title}")
        for col in ("diff BA", "diff BA Bear", "diff BA vs vol"):
            g = part.groupby("sample", sort=False)
            print(col, "\n", pd.DataFrame({
                "số bộ": g.size(), "thấp nhất": g[col].min(), "trung vị": g[col].median(), "cao nhất": g[col].max(),
                "HMM hơn rõ": (part[f"{col} low"] > 0).groupby(part["sample"], sort=False).sum(),
                "HMM kém rõ": (part[f"{col} high"] < 0).groupby(part["sample"], sort=False).sum()}).round(3).to_string())
    print(f"\nKết quả ở {out_dir}")


def run_extra_evaluations(train: bool = False, refresh: bool = False) -> None:
    """Phần 2 và 3. Mặc định dùng lại các dự đoán đã lưu; train=True mới huấn luyện lại."""
    print("\n Đánh giá bổ sung: lịch sử dài và độ nhạy với ngưỡng nhãn...")
    if train or refresh:
        set_seed(SETTINGS.SEED)
        train_long_history(refresh)
    elif not has_long_history():
        print("  [BỎ QUA] Chưa có dự đoán trên lịch sử dài. Chạy `python run_stage6.py --train-long`.")
        return
    report_long_history()
    run_label_sensitivity()
    print("\n[V] Hoàn thành phần đánh giá bổ sung của Giai đoạn 6!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Giai đoạn 6: nhận diện regime")
    parser.add_argument("--train-long", action="store_true", help="huấn luyện lại HMM trên lịch sử dài")
    parser.add_argument("--refresh-long", action="store_true", help="tải lại giá lịch sử dài từ Yahoo rồi huấn luyện lại")
    parser.add_argument("--long-only", action="store_true", help="bỏ qua phần chính, chỉ chạy phần đánh giá bổ sung")
    parser.add_argument("--figures-only", action="store_true", help="chỉ vẽ lại Hình 2, 18, 19, 20 từ kết quả đã lưu")
    args = parser.parse_args()
    if args.figures_only:
        if args.train_long or args.refresh_long or args.long_only:
            parser.error("--figures-only không dùng chung với tùy chọn khác")
        save_main_figures()
    else:
        if not args.long_only:
            run_stage6_pipeline()
        run_extra_evaluations(train=args.train_long, refresh=args.refresh_long)
