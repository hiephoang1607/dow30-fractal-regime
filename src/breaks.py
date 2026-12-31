"""
Module phát hiện và kiểm định điểm gãy cấu trúc (Structural Breaks):
- Chow Test (Điểm gãy đã biết ngày)
- Quandt-Andrews Sup-F Test (Điểm gãy chưa biết ngày)
- CUSUM Test (Kiểm định sai số tích lũy OLS)
- PELT Algorithm (Ruptures offline change-point detection)
- Consensus Filter (Đồng thuận 2/3 phương pháp/chuỗi)
- Break Metrics Evaluation (Precision, Recall, Hausdorff distance)
"""
from typing import Dict, List, Union
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import ruptures as rpt
import ruptures.metrics


# 0. PHƯƠNG SAI DÀI HẠN (HAC)

def long_run_variance(residuals: np.ndarray, lags: int) -> float:
    """Phương sai dài hạn Newey-West (trọng số Bartlett), tính cả tự tương quan của chuỗi."""
    e = np.asarray(residuals, dtype=float)
    n = len(e)
    total = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        total += 2.0 * (1.0 - k / (lags + 1.0)) * (e[k:] @ e[:-k]) / n
    return float(max(total, 1e-300))


def _hac_lags(n: int, max_lags: int = 120, divisor: int = 25) -> int:
    """
    Biến động đi theo cụm rất dai, nên cần độ trễ dài. Trên GARCH mô phỏng KHÔNG có điểm gãy (3.010 phiên),
    120 độ trễ cho tỷ lệ báo giả khoảng 3-6% với CUSUM và 8-14% với Chow (mức danh nghĩa 5%);
    nếu bỏ qua tự tương quan thì tỷ lệ này là khoảng 89% và 50%.
    """
    return max(1, min(max_lags, n // divisor))


# 1. CHOW TEST & QUANDT-ANDREWS SUP-F TEST

def chow_test(series: pd.Series, break_idx: Union[int, slice], hac: bool = False) -> dict:
    """
    Thực hiện kiểm định Chow Test tại vị trí break_idx đã biết.
    H0: Không có điểm gãy cấu trúc (Tham số mô hình không đổi trước và sau break_idx).
    hac=True dùng thống kê Wald với phương sai dài hạn, bắt buộc cho chuỗi tự tương quan như biến động.
    """
    y = series.dropna().values
    n = len(y)

    # Đảm bảo break_idx luôn là kiểu số nguyên (int)
    if isinstance(break_idx, slice):
        break_idx = int(break_idx.start)
    elif isinstance(break_idx, (np.ndarray, list)):
        break_idx = int(break_idx[0])
    else:
        break_idx = int(break_idx)

    # Xác định break_date an toàn
    break_date = series.index[break_idx] if isinstance(series.index, pd.DatetimeIndex) and 0 <= break_idx < n else break_idx

    # Kiểm tra điều kiện mẫu đủ lớn
    if break_idx <= 4 or break_idx >= n - 4:
        return {
            "f_stat": 0.0,
            "p_value": 1.0,
            "is_break": False,
            "break_index": break_idx,
            "break_date": break_date
        }

    x = np.ones((n, 1))

    # 1. Mô hình gộp full sample
    res_full = sm.OLS(y, x).fit()
    rss_full = res_full.ssr

    # 2. Mẫu phụ 1 (trước break)
    res_1 = sm.OLS(y[:break_idx], x[:break_idx]).fit()
    rss_1 = res_1.ssr

    # 3. Mẫu phụ 2 (sau break)
    res_2 = sm.OLS(y[break_idx:], x[break_idx:]).fit()
    rss_2 = res_2.ssr

    k = x.shape[1]  # Số tham số (1)
    df1 = k
    df2 = n - 2 * k

    if df2 <= 0 or (rss_1 + rss_2) <= 1e-12:
        return {
            "f_stat": 0.0,
            "p_value": 1.0,
            "is_break": False,
            "break_index": break_idx,
            "break_date": break_date
        }

    f_stat = ((rss_full - (rss_1 + rss_2)) / df1) / ((rss_1 + rss_2) / df2)
    p_val = 1.0 - stats.f.cdf(f_stat, df1, df2)

    if hac:
        resid = np.r_[y[:break_idx] - y[:break_idx].mean(), y[break_idx:] - y[break_idx:].mean()]
        variance = long_run_variance(resid, _hac_lags(n)) * (1.0 / break_idx + 1.0 / (n - break_idx))
        f_stat = (y[:break_idx].mean() - y[break_idx:].mean()) ** 2 / variance
        p_val = stats.chi2.sf(f_stat, 1)

    return {
        "f_stat": float(f_stat),
        "p_value": float(p_val),
        "is_break": bool(p_val < 0.05),
        "break_index": break_idx,
        "break_date": break_date
    }

def chow_test_volatility(series: pd.Series, break_idx: Union[int, slice]) -> dict:
    """
    Thực hiện Chow Test trên chuỗi bình phương phần dư/bình phương lợi nhuận 
    để kiểm định sự thay đổi cấu trúc của Phương sai (Volatility).
    """
    s_clean = series.dropna()
    # Loại bỏ trung bình mẫu để lấy phần dư biến động
    demeaned = s_clean - s_clean.mean()
    sq_returns = demeaned ** 2  # Đại diện cho Var(t)
    
    # Chạy Chow Test trên chuỗi bình phương
    return chow_test(sq_returns, break_idx, hac=True)


def _mean_shift_f_sequence(y: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """F-stat của Chow test (thay đổi trung bình) tại mọi vị trí. y có dạng (n,) hoặc (B, n)."""
    y = np.atleast_2d(y)
    n = y.shape[1]
    y = y - y.mean(axis=1, keepdims=True)
    left_sum = np.cumsum(y, axis=1)[:, indices - 1]
    rss_full = np.sum(y ** 2, axis=1, keepdims=True)
    explained = left_sum ** 2 * (1.0 / indices + 1.0 / (n - indices))
    return explained / (np.maximum(rss_full - explained, 1e-300) / (n - 2))


def quandt_andrews_sup_f(
    series: pd.Series,
    trimming: float = 0.15,
    n_boot: int = 499,
    seed: int = 42
) -> dict:
    """
    Kiểm định Quandt-Andrews Sup-F Test cho điểm gãy chưa biết ngày:
    Quét qua các điểm từ trimming % đến (1 - trimming) % để tìm F-stat lớn nhất.

    Giá trị lớn nhất của nhiều F-stat không theo phân phối F thường, nên p-value được tính
    bằng wild bootstrap dưới H0 (giữ nguyên biến động thay đổi theo thời gian của chuỗi).
    """
    s_clean = series.dropna()
    n = len(s_clean)
    start_idx = max(int(n * trimming), 5)
    end_idx = min(int(n * (1.0 - trimming)), n - 4)

    if start_idx >= end_idx:
        return {"sup_f": 0.0, "p_value": 1.0, "best_index": -1, "best_date": None}

    y = s_clean.to_numpy(dtype=float)
    indices = np.arange(start_idx, end_idx)
    f_sequence = _mean_shift_f_sequence(y, indices)[0]
    pos = int(np.argmax(f_sequence))
    max_f = float(f_sequence[pos])
    best_idx = int(indices[pos])

    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_boot, n))
    boot_max = _mean_shift_f_sequence((y - y.mean()) * signs, indices).max(axis=1)
    p_value = (1 + int(np.sum(boot_max >= max_f))) / (n_boot + 1)

    has_dates = isinstance(s_clean.index, pd.DatetimeIndex)
    return {
        "sup_f": max_f,
        "p_value": float(p_value),
        "best_index": best_idx,
        "best_date": s_clean.index[best_idx] if has_dates else best_idx,
        "f_sequence": pd.Series(f_sequence, index=s_clean.index[indices] if has_dates else indices)
    }


# 2. CUSUM OLS TEST

CUSUM_CRITICAL_5PCT = float(stats.kstwobign.isf(0.05))  # khoảng 1,358


def cusum_path(series: pd.Series, test_volatility: bool = True, hac: bool = True) -> pd.Series:
    """
    Đường CUSUM của phần dư OLS, đã chuẩn hóa để so trực tiếp với CUSUM_CRITICAL_5PCT.
    Hồi quy chỉ có hằng số: nếu thêm xu hướng thời gian, xu hướng sẽ hấp thụ luôn điểm gãy.
    hac=False bỏ qua tự tương quan (CUSUM thường), chỉ để so sánh trên Hình 13.
    """
    s_clean = series.dropna()
    if test_volatility:
        y = (s_clean - s_clean.mean()).values ** 2
    else:
        y = s_clean.values

    resid = y - y.mean()
    # Chuẩn hóa bằng phương sai dài hạn: CUSUM thường coi chuỗi là độc lập và báo gãy giả với biến động.
    lags = _hac_lags(len(y)) if hac else 0
    scale = np.sqrt(len(y) * long_run_variance(resid, lags))
    return pd.Series(np.cumsum(resid) / scale, index=s_clean.index)


def cusum_ols_breaks(series: pd.Series, test_volatility: bool = True) -> dict:
    """Kiểm định CUSUM dựa trên phần dư OLS để phát hiện sự mất ổn định cấu trúc (xem cusum_path)."""
    if series.count() < 20:
        return {"stat": 0.0, "p_value": 1.0, "is_break": False}

    stat = cusum_path(series, test_volatility).abs().max()
    p_val = stats.kstwobign.sf(stat)  # sup của cầu Brown

    return {
        "stat": float(stat),
        "p_value": float(p_val),
        "is_break": bool(p_val < 0.05)
    }


# 3. PELT ALGORITHM (RUPTURES LIBRARY)

def detect_pelt_breaks(
    series: pd.Series,
    model: str = "rbf",
    min_size: int = 20,
    pen_multiplier: float = 2.0,
    autocorr_adjust: bool = False
) -> dict:
    """
    Phát hiện điểm gãy offline bằng PELT với mô hình Kernel RBF hoặc L2 linh hoạt.
    Penalty = pen_multiplier * ln(n) trên chuỗi đã chuẩn hóa; với model="l2", hệ số 2 là mức BIC.
    autocorr_adjust=True nhân penalty với tỷ số phương sai dài hạn / phương sai, vì chuỗi tự tương quan
    mạnh tạo ra nhiều điểm gãy giả. Chỉ dùng tự tương quan bậc 1 là không đủ với biến động.
    """
    s_clean = series.dropna()
    vals = s_clean.values
    n = len(vals)

    if n < 2 * min_size:
        return {"bkps": [], "dates": [], "penalty_used": 0.0}

    std_val = np.std(vals)
    vals_norm = (vals - np.mean(vals)) / (std_val if std_val > 1e-8 else 1.0)

    if model == "l2":
        # Kernel tuyến tính tương đương l2, xét MỌI vị trí (rpt.Pelt mặc định chỉ xét mỗi 5 phiên) và nhanh hơn
        algo = rpt.KernelCPD(kernel="linear", min_size=min_size).fit(vals_norm.reshape(-1, 1))
    else:
        algo = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(vals_norm)

    pen = pen_multiplier * np.log(n)
    if autocorr_adjust:
        pen *= max(1.0, long_run_variance(vals_norm, _hac_lags(n, max_lags=60, divisor=10)))
    bkps = algo.predict(pen=pen)
    bkps = [b for b in bkps if b < n]

    dates = [s_clean.index[b] if isinstance(s_clean.index, pd.DatetimeIndex) else b for b in bkps]

    return {
        "bkps": bkps,
        "dates": dates,
        "penalty_used": float(pen)
    }


# 4. CONSENSUS FILTER (ĐỒNG THUẬN 2/3 PHƯƠNG PHÁP/CHUỖI)

def consensus_breaks(
    detected_dates_dict: Dict[str, List[pd.Timestamp]],
    margin_days: int = 10,
    min_votes: int = 2
) -> List[pd.Timestamp]:
    """
    Lọc điểm gãy cấu trúc đạt đồng thuận từ min_votes nguồn chỉ báo/phương pháp khác nhau.
    """
    tagged_dates = []
    for source_name, d_list in detected_dates_dict.items():
        for dt in d_list:
            tagged_dates.append((dt, source_name))

    if not tagged_dates:
        return []

    # Sắp xếp theo thứ tự thời gian
    tagged_dates.sort(key=lambda x: x[0])
    clusters = []

    for dt, src in tagged_dates:
        if not clusters:
            clusters.append([(dt, src)])
        else:
            last_cluster = clusters[-1]
            med_dt = last_cluster[len(last_cluster) // 2][0]
            if abs((dt - med_dt).days) <= margin_days:
                last_cluster.append((dt, src))
            else:
                clusters.append([(dt, src)])

    consensus = []
    for cluster in clusters:
        # Lấy tập hợp các nguồn DUY NHẤT trong cụm
        unique_sources = set(src for _, src in cluster)
        if len(unique_sources) >= min_votes:
            cluster_dates = sorted([dt for dt, _ in cluster])
            median_dt = cluster_dates[len(cluster_dates) // 2]
            consensus.append(median_dt)

    return consensus


# 5. BREAK METRICS EVALUATION (RUPTURES METRICS)

def _get_closest_index(full_index: pd.DatetimeIndex, dt: pd.Timestamp) -> int:
    """Tìm vị trí integer index gần nhất cho Timestamp."""
    if dt in full_index:
        loc = full_index.get_loc(dt)
        if isinstance(loc, slice):
            return int(loc.start)
        elif isinstance(loc, np.ndarray):
            return int(np.where(loc)[0][0])
        elif isinstance(loc, (int, np.integer)):
            return int(loc)
    return int(np.argmin(np.abs(full_index - dt)))

def evaluate_break_metrics(
    true_bkps: List[int],
    pred_bkps: List[int],
    margin: int = 30
) -> dict:
    """
    Đánh giá độ chính xác của các điểm gãy phát hiện được so với ground-truth
    sử dụng ruptures.metrics (Precision, Recall, F1-Score, Hausdorff distance).
    """
    n = max(true_bkps + pred_bkps) if (true_bkps + pred_bkps) else 0

    # Lấy các điểm gãy thực sự (loại bỏ N ở cuối)
    clean_true = [b for b in true_bkps if b < n]
    clean_pred = [b for b in pred_bkps if b < n]

    if not clean_true or not clean_pred:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "hausdorff_distance": np.nan,
            "num_true": len(clean_true),
            "num_pred": len(clean_pred)
        }

    # 1. Tính Precision & Recall
    p, r, f1 = 0.0, 0.0, 0.0
    try:
        p, r = rpt.metrics.precision_recall(true_bkps, pred_bkps, margin=margin)
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
    except Exception as e:
        print(f"[Cảnh báo] Lỗi tính Precision/Recall: {e}")

    # 2. Tính Hausdorff distance
    h_dist = np.nan
    try:
        h_dist = float(rpt.metrics.hausdorff(true_bkps, pred_bkps))
    except Exception:
        pass

    return {
        "precision": float(p),
        "recall": float(r),
        "f1_score": float(f1),
        "hausdorff_distance": h_dist,
        "num_true": len(clean_true),
        "num_pred": len(clean_pred)
    }

def evaluate_break_metrics_from_dates(
    full_index: pd.DatetimeIndex,
    true_dates: List[pd.Timestamp],
    pred_dates: List[pd.Timestamp],
    margin: int = 20
) -> dict:
    """
    Chuyển đổi Timestamp sang Integer Index chuẩn xác trước khi tính Ruptures Metrics.
    """
    n = len(full_index)
    if n == 0 or not true_dates or not pred_dates:
        return {
            "precision": 0.0, 
            "recall": 0.0, 
            "f1_score": 0.0, 
            "hausdorff_distance": np.nan,
            "num_true": len(true_dates),
            "num_pred": len(pred_dates)
        }

    # Bỏ timezone để so sánh ngày chính xác
    full_index_clean = full_index.tz_localize(None) if full_index.tz is not None else full_index

    clean_true = [d.tz_localize(None) if hasattr(d, "tz") and d.tz is not None else d for d in true_dates]
    clean_pred = [d.tz_localize(None) if hasattr(d, "tz") and d.tz is not None else d for d in pred_dates]

    # Map Timestamp sang integer index bằng hàm vị trí gần nhất an toàn
    true_bkps = [_get_closest_index(full_index_clean, d) for d in clean_true]
    pred_bkps = [_get_closest_index(full_index_clean, d) for d in clean_pred]

    # Ruptures quy ước danh sách điểm gãy kết thúc bằng tổng số phần tử N
    true_bkps = sorted(list(set(true_bkps + [n])))
    pred_bkps = sorted(list(set(pred_bkps + [n])))

    return evaluate_break_metrics(true_bkps, pred_bkps, margin=margin)
