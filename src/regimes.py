"""
Module Phân loại Trạng thái Thị trường (Regime Detection) & Evaluation Protocol:
- Ex-post Teacher Labeling (Lunde-Timmermann algorithm +/- 20%)
- Causal Filtered-Probability Gaussian HMM (HMMlearn)
- Label Sorting (Bear = 0 < Sideways = 1 < Bull = 2)
- Rule-based MA200 + Slope Baseline
- Hold-out Evaluation with Block-Bootstrap 95% CI
- Latency & False Switch Metrics
- Regime Statistics (Return, Volatility)
"""
import logging
from contextlib import contextmanager
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from joblib import Parallel, delayed

from src.config import SETTINGS
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from hmmlearn.hmm import GaussianHMM

# 1. EX-POST TEACHER LABELING (LUNDE-TIMMERMANN ALGORITHM)

def lunde_timmermann_labels(
    prices: pd.Series,
    trend_threshold: float = 0.20,
    sideways_window: int = 60,
    sideways_range: float = 0.05
) -> pd.Series:
    """
    Gán nhãn ex-post tham chiếu (Bull / Bear / Sideways).
    Nhãn này được phép nhìn tương lai và đóng vai trò 'Giáo viên' để đánh giá model.
    0: Bear     - từ sau đỉnh tới đáy, giá giảm ít nhất trend_threshold
    1: Sideways - (a) trước xu hướng đầu tiên, hoặc (b) nằm trong một đoạn sideways_window
                  phiên liên tiếp có (cao nhất / thấp nhất - 1) < sideways_range
    2: Bull     - từ sau đáy tới đỉnh, giá tăng ít nhất trend_threshold
    """
    vals = prices.to_numpy(dtype=float)
    n = len(vals)
    labels = np.ones(n, dtype=int)

    if n < 10:
        return pd.Series(labels, index=prices.index, name="teacher_label")

    # Bước 1: chia pha Bull/Bear theo đỉnh và đáy (Lunde-Timmermann)
    state = 1  # 0: Bear, 1: chưa có xu hướng, 2: Bull
    peak_idx = trough_idx = 0

    for i in range(1, n):
        p = vals[i]
        if p > vals[peak_idx]:
            peak_idx = i
        if p < vals[trough_idx]:
            trough_idx = i

        if state != 2 and p / vals[trough_idx] - 1.0 >= trend_threshold:
            state = 2
            labels[trough_idx + 1:i] = 2
            peak_idx = i
        elif state != 0 and 1.0 - p / vals[peak_idx] >= trend_threshold:
            state = 0
            labels[peak_idx + 1:i] = 0
            trough_idx = i
        labels[i] = state

    # Bước 2: các đoạn đi ngang đủ dài và đủ hẹp là Sideways
    if n >= sideways_window:
        s = pd.Series(vals)
        width = s.rolling(sideways_window).max() / s.rolling(sideways_window).min() - 1.0
        for end in np.flatnonzero((width < sideways_range).to_numpy()):
            labels[end - sideways_window + 1:end + 1] = 1

    return pd.Series(labels, index=prices.index, name="teacher_label")


def majority_label(prices: pd.Series, train_index: pd.DatetimeIndex) -> int:
    """
    Nhãn teacher phổ biến nhất trên các phiên train, cho baseline majority-class.
    Nhãn được gán lại chỉ trên giá tới hết train: nhãn của chuỗi đầy đủ ở cuối train đã nhìn vào tương lai.
    """
    past_labels = lunde_timmermann_labels(prices[prices.index <= train_index[-1]])
    return int(past_labels.reindex(train_index).mode()[0])


# 2. GAUSSIAN HMM CAUSAL FILTERED DETECTOR

# Các cột ghi lại độ ổn định của EM: số lần fit, số lần log-likelihood giảm ở vòng cuối, và với nghiệm
# được giữ lại: mức giảm (0 nếu ổn định) và có dừng vì hết số vòng lặp hay không.
FIT_INFO_COLUMNS = ["fits", "unstable_fits", "selected_drop", "selected_max_iter"]


@contextmanager
def _hide_em_decrease_warning():
    """Ẩn riêng thông điệp "Model is not converging" của hmmlearn, vì fit_info_ đã ghi lại các lần này."""
    def keep(record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("Model is not converging")

    logger = logging.getLogger("hmmlearn.base")
    logger.addFilter(keep)
    try:
        yield
    finally:
        logger.removeFilter(keep)


def _em_drop(model: GaussianHMM) -> float:
    """Mức giảm log-likelihood ở vòng EM cuối; 0 nếu không giảm (cùng ngưỡng sai số với hmmlearn)."""
    history = model.monitor_.history
    drop = history[-2] - history[-1] if len(history) >= 2 else 0.0
    return float(drop) if drop > np.finfo(float).eps ** 0.5 else 0.0


class GaussianHMMRegimeDetector:
    """
    Bộ phân loại Gaussian HMM 3 trạng thái chỉ sử dụng Filtered Probability
    P(S_t | X_{1:t}) để đảm bảo tính nhân quả, KHÔNG dùng Smoothed Probability.
    Feature được chuẩn hóa theo mean/std của tập train; EM chạy từ n_init điểm khởi tạo
    (EM dễ kẹt ở nghiệm địa phương nên cần nhiều điểm) và giữ nghiệm có likelihood trên train cao nhất.
    """

    def __init__(self, n_components: int = 3, random_state: int = 42, n_init: int = 20):
        self.n_components = n_components
        self.random_state = random_state
        self.n_init = n_init
        self.model = None
        self.mean_ = None
        self.scale_ = None
        self.fit_info_ = None  # Độ ổn định của EM, xem FIT_INFO_COLUMNS
        self.state_order_ = None  # Mapping tráo đổi nhãn theo Mean Return

    def _transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit(self, X: np.ndarray, return_col_idx: int = 0):
        """Fit HMM và sắp xếp lại nhãn theo Mean Return (0: Bear, 1: Sideways, 2: Bull)."""
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        Z = self._transform(X)

        best_score = -np.inf
        unstable_fits = 0
        for i in range(self.n_init):
            candidate = GaussianHMM(
                n_components=self.n_components,
                covariance_type="full",
                n_iter=200,
                random_state=self.random_state + i
            )
            with _hide_em_decrease_warning():
                candidate.fit(Z)
            unstable_fits += _em_drop(candidate) > 0
            score = candidate.score(Z)
            if self.model is None or score > best_score:
                self.model, best_score = candidate, score

        self.fit_info_ = {
            "fits": self.n_init,
            "unstable_fits": int(unstable_fits),
            "selected_drop": _em_drop(self.model),
            "selected_max_iter": self.model.monitor_.iter >= self.model.n_iter
        }

        # Tính mean return của từng state để sắp xếp
        means = self.model.means_[:, return_col_idx]
        self.state_order_ = np.argsort(means)  # Tăng dần: 0: Bear, 1: Sideways, 2: Bull
        return self

    def _compute_filtered_probs(self, X: np.ndarray) -> np.ndarray:
        """
        Thuật toán Forward Pass nhân quả tính toán Filtered Probabilities P(S_t | X_{1:t}).
        """
        X = self._transform(X)
        T = len(X)
        N = self.n_components

        # Emission log-likelihoods
        log_frame = self.model._compute_log_likelihood(X)

        log_startprob = np.log(self.model.startprob_ + 1e-12)

        filtered_probs = np.zeros((T, N))

        # t = 0
        log_alpha_t = log_startprob + log_frame[0]
        max_log = np.max(log_alpha_t)
        alpha_t = np.exp(log_alpha_t - max_log)
        filtered_probs[0] = alpha_t / np.sum(alpha_t)

        # t = 1 ... T-1
        for t in range(1, T):
            prev_prob = filtered_probs[t - 1]
            trans_prob = prev_prob @ self.model.transmat_
            prob_t = trans_prob * np.exp(log_frame[t] - np.max(log_frame[t]))

            sum_p = np.sum(prob_t)
            if sum_p > 0:
                filtered_probs[t] = prob_t / sum_p
            else:
                filtered_probs[t] = np.ones(N) / N

        # Remap theo state_order_ chuẩn (Bear < Sideways < Bull)
        filtered_probs_ordered = filtered_probs[:, self.state_order_]
        return filtered_probs_ordered

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Trả về xác suất Filtered Probabilities [P(Bear), P(Sideways), P(Bull)]."""
        return self._compute_filtered_probs(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Trả về nhãn Argmax của Filtered Probabilities."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


# 3. RULE-BASED MA200 BASELINE

class RuleBasedMA200Baseline:
    """
    Mô hình Baseline quy tắc dựa trên MA200 và độ dốc Slope:
    - Giá > MA200 & Slope > 0 -> Bull (2)
    - Giá < MA200 & Slope < 0 -> Bear (0)
    - Khác -> Sideways (1)
    """

    def __init__(self, window: int = 200, slope_window: int = 10):
        self.window = window
        self.slope_window = slope_window

    def predict(self, prices: pd.Series) -> pd.Series:
        ma = prices.rolling(self.window).mean()
        slope = ma.diff(self.slope_window)

        preds = pd.Series(1, index=prices.index)  # Mặc định Sideways

        bull_mask = (prices > ma) & (slope > 0)
        bear_mask = (prices < ma) & (slope < 0)

        preds[bull_mask] = 2
        preds[bear_mask] = 0

        return preds


# 4. EVALUATION PROTOCOL & BLOCK-BOOTSTRAP CI

def compute_detection_latency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Tính độ trễ trung bình (Detection Latency in days) sau mỗi đợt đổi nhãn ex-post.
    Trả về NaN nếu giai đoạn đánh giá không có lần đổi nhãn nào.
    """
    n = len(y_true)
    transitions = np.where(y_true[1:] != y_true[:-1])[0] + 1

    if len(transitions) == 0:
        return float("nan")

    lags = []
    for tr in transitions:
        target_state = y_true[tr]
        # Tìm ngày đầu tiên y_pred bắt kịp target_state trong vòng 30 phiên
        found = False
        for lag in range(30):
            if tr + lag < n and y_pred[tr + lag] == target_state:
                lags.append(lag)
                found = True
                break
        if not found:
            lags.append(30)

    return float(np.mean(lags))


def compute_false_switch_count(y_pred: np.ndarray, min_duration: int = 3) -> int:
    """Đếm số lần bật nhãn giả nhiễu (tồn tại ngắn hơn min_duration phiên)."""
    n = len(y_pred)
    if n < 2:
        return 0

    false_switches = 0
    current_state = y_pred[0]
    duration = 1

    for i in range(1, n):
        if y_pred[i] == current_state:
            duration += 1
        else:
            if duration < min_duration:
                false_switches += 1
            current_state = y_pred[i]
            duration = 1

    return false_switches


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    block_size: int = 20,
    n_boot: int = 200,
    metric_fn=accuracy_score
) -> Tuple[float, float]:
    """
    Tính khoảng tin cậy 95% CI bằng circular moving block bootstrap cho dữ liệu chuỗi thời gian.
    Trả về (NaN, NaN) khi mẫu ngắn hơn 2 block, vì lúc đó không ước lượng được CI.
    """
    n = len(y_true)
    if n < 2 * block_size:
        return float("nan"), float("nan")

    rng = np.random.default_rng(42)
    num_blocks = int(np.ceil(n / block_size))
    offsets = np.arange(block_size)
    boot_scores = []

    for _ in range(n_boot):
        starts = rng.integers(0, n, size=num_blocks)
        sample_idx = ((starts[:, None] + offsets) % n).ravel()[:n]
        boot_scores.append(metric_fn(y_true[sample_idx], y_pred[sample_idx]))

    ci_lower, ci_upper = np.percentile(boot_scores, [2.5, 97.5])
    return float(ci_lower), float(ci_upper)


def evaluate_regime_predictions(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str = "HMM_Filtered"
) -> dict:
    """
    Báo cáo đánh giá hiệu năng phân loại Regime theo đúng Protocol:
    Accuracy, Balanced Accuracy, Macro F1, Latency, False Switches, 95% CI.
    """
    clean_df = pd.DataFrame({"true": y_true, "pred": y_pred}).dropna()
    yt = clean_df["true"].values.astype(int)
    yp = clean_df["pred"].values.astype(int)

    acc = accuracy_score(yt, yp)
    bal_acc = _balanced_accuracy(yt, yp)
    macro_f1 = f1_score(yt, yp, average="macro")
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])

    acc_ci_l, acc_ci_u = block_bootstrap_ci(yt, yp, metric_fn=accuracy_score)
    f1_ci_l, f1_ci_u = block_bootstrap_ci(yt, yp, metric_fn=lambda t, p: f1_score(t, p, average="macro"))

    latency = compute_detection_latency(yt, yp)
    false_switches = compute_false_switch_count(yp)

    return {
        "model": model_name,
        "count": len(yt),
        "accuracy": float(acc),
        "accuracy_ci_95": (acc_ci_l, acc_ci_u),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "f1_ci_95": (f1_ci_l, f1_ci_u),
        "detection_latency_days": latency,
        "false_switch_count": false_switches,
        "confusion_matrix": cm
    }


# 4a. ĐẶC TRƯNG XU HƯỚNG VÀ CÁC CẤU HÌNH HMM

def trend_features(prices: pd.Series) -> pd.DataFrame:
    """
    Đặc trưng xu hướng nhân quả (chỉ dùng giá tới ngày t):
    - dist_ma200: ln(giá / MA200)
    - slope_ma200: thay đổi 20 phiên của ln(MA200)
    - momentum_60: lợi suất log 60 phiên
    """
    log_price = np.log(prices.astype(float))
    log_ma = np.log(prices.astype(float).rolling(200).mean())
    return pd.DataFrame({
        "dist_ma200": log_price - log_ma,
        "slope_ma200": log_ma.diff(20),
        "momentum_60": log_price.diff(60)
    })


# Danh sách chốt trước khi xem kết quả. Phần tử đầu của mỗi danh sách là đặc trưng dùng để
# xếp thứ tự trạng thái Bear < Sideways < Bull (theo trung bình của trạng thái trên train).
HMM_CONFIGS = {
    "goc": ["return", "volatility", "hurst"],
    "goc+ma200": ["return", "volatility", "hurst", "dist_ma200"],
    "goc+ma200_xep_theo_xu_huong": ["dist_ma200", "return", "volatility", "hurst"],
    "ma200+vol": ["dist_ma200", "volatility"],
    "ma200+doc": ["dist_ma200", "slope_ma200"],
    "ma200+doc+vol": ["dist_ma200", "slope_ma200", "volatility"],
    "ma200+momentum+vol": ["dist_ma200", "momentum_60", "volatility"],
}


# Mỗi seed dùng n_init điểm khởi tạo liên tiếp, nên các seed cách xa nhau để không trùng điểm.
HMM_SEEDS = (42, 1042, 2042, 3042, 4042)


PROB_COLUMNS = ["prob_bear", "prob_sideways", "prob_bull"]


def seed_filtered_probabilities(
    train: np.ndarray, full: np.ndarray, seeds: Tuple[int, ...] = HMM_SEEDS
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Fit một HMM trên train cho mỗi seed rồi lọc nhân quả trên full. Trả về xác suất có shape
    (seed, phiên, 3) và bảng độ ổn định EM (mỗi dòng một seed). Trung bình xác suất theo trục 0 là
    xác suất gộp, không phụ thuộc vào may rủi của một seed.
    """
    def run(seed: int) -> Tuple[np.ndarray, dict]:
        detector = GaussianHMMRegimeDetector(n_components=3, random_state=seed)
        return detector.fit(train, return_col_idx=0).predict_proba(full), detector.fit_info_

    probs, infos = zip(*Parallel(n_jobs=-1)(delayed(run)(seed) for seed in seeds))
    return np.stack(probs), pd.DataFrame(infos, columns=FIT_INFO_COLUMNS)


def summarize_fit_info(info: pd.DataFrame) -> dict:
    """Gộp bảng FIT_INFO_COLUMNS (mỗi dòng là một mô hình được giữ lại) thành các con số tổng kết."""
    return {
        "Models": len(info),
        "Fits": int(info["fits"].sum()),
        "Unstable Fits": int(info["unstable_fits"].sum()),
        "Unstable Selected": int((info["selected_drop"] > 0).sum()),
        "Max Selected Drop": float(info["selected_drop"].max()),
        "Max Iter Selected": int(info["selected_max_iter"].sum())
    }


def _balanced_accuracy(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([(pred[true == k] == k).mean() for k in np.unique(true)]))


def balanced_accuracy_diff_ci(
    true: np.ndarray, preds: List[np.ndarray], baseline: np.ndarray,
    block_size: int = 60, n_boot: int = 1000
) -> Tuple[float, float]:
    """
    CI 95% của (balanced accuracy trung bình qua các seed) - (balanced accuracy của baseline),
    bằng circular block bootstrap ghép cặp trên cùng các phiên.
    """
    n, rng = len(true), np.random.default_rng(42)
    offsets = np.arange(block_size)
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=int(np.ceil(n / block_size)))
        idx = ((starts[:, None] + offsets) % n).ravel()[:n]
        score = np.mean([_balanced_accuracy(true[idx], p[idx]) for p in preds])
        diffs.append(score - _balanced_accuracy(true[idx], baseline[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def select_hmm_config(
    df: pd.DataFrame,
    prices: pd.Series,
    last_test_year: int,
    min_train_sessions: int = 500,
    seeds: Tuple[int, ...] = HMM_SEEDS
) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
    """
    So các cấu hình trong HMM_CONFIGS bằng walk-forward tới last_test_year và chọn cấu hình có
    balanced accuracy gộp, lấy trung bình qua các seed, cao nhất. Mỗi seed khởi tạo EM khác nhau, nên
    khoảng Min-Max cho biết điểm phụ thuộc may rủi của khởi tạo đến đâu.
    Trả về (tên, bảng so sánh, dự đoán walk-forward của cấu hình đó theo xác suất trung bình các seed).
    Điểm của cấu hình thắng bị lạc quan, vì nó được chọn trên chính các năm này.
    """
    jobs = [(name, seed) for name in HMM_CONFIGS for seed in seeds]
    results = Parallel(n_jobs=-1)(
        delayed(walk_forward_predictions)(
            df, prices, HMM_CONFIGS[name], last_test_year, min_train_sessions, seed
        ) for name, seed in jobs
    )
    by_config = {name: [wf for (n, _), wf in zip(jobs, results) if n == name] for name in HMM_CONFIGS}
    if results[0].empty:
        return "goc", pd.DataFrame(), results[0]

    rows = []
    for name, runs in by_config.items():
        true = runs[0]["teacher_label"].to_numpy()
        preds = [wf["pred_hmm_filtered"].to_numpy() for wf in runs]
        ma200 = runs[0]["pred_ma200"].to_numpy()
        scores = [_balanced_accuracy(true, p) for p in preds]
        low, high = balanced_accuracy_diff_ci(true, preds, ma200)
        rows.append({
            "Config": name, "Features": ", ".join(HMM_CONFIGS[name]),
            "Bal Accuracy": float(np.mean(scores)), "Seed Min": min(scores), "Seed Max": max(scores),
            "Accuracy": float(np.mean([(p == true).mean() for p in preds])),
            "Diff vs MA200": float(np.mean(scores)) - _balanced_accuracy(true, ma200),
            "Diff CI Low": low, "Diff CI High": high,
            **summarize_fit_info(pd.concat([wf.drop_duplicates("test_year")[FIT_INFO_COLUMNS] for wf in runs]))
        })
    table = pd.DataFrame(rows).sort_values("Bal Accuracy", ascending=False, ignore_index=True)
    best = table.loc[0, "Config"]
    table["Selected"] = table["Config"] == best
    ensemble = by_config[best][0].drop(columns=FIT_INFO_COLUMNS)
    ensemble[PROB_COLUMNS] = np.mean([wf[PROB_COLUMNS].to_numpy() for wf in by_config[best]], axis=0)
    ensemble["pred_hmm_filtered"] = ensemble[PROB_COLUMNS].to_numpy().argmax(axis=1)
    return best, table, ensemble


# 4b. ĐÁNH GIÁ CUỐN CHIẾU (WALK-FORWARD)

def walk_forward_predictions(
    df: pd.DataFrame,
    prices: pd.Series,
    features: List[str],
    last_test_year: int,
    min_train_sessions: int = 500,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Với mỗi năm Y tới last_test_year: fit HMM trên mọi phiên trước năm Y, rồi dự đoán năm Y.
    features[0] là đặc trưng dùng để xếp thứ tự trạng thái.
    df cần các cột features, teacher_label và pred_ma200; prices là chuỗi giá đầy đủ.
    Nhãn phổ biến nhất được tính từ nhãn gán trên giá tới hết train, để không nhìn vào năm Y.
    """
    frames = []
    for year in range(df.index.year.min(), last_test_year + 1):
        train = df[df.index.year < year]
        test = df[df.index.year == year]
        if len(train) < min_train_sessions or test.empty:
            continue

        detector = GaussianHMMRegimeDetector(n_components=3, random_state=random_state)
        detector.fit(train[features].to_numpy(), return_col_idx=0)
        history = pd.concat([train, test])[features].to_numpy()
        probs = detector.predict_proba(history)[len(train):]

        frames.append(pd.DataFrame({
            "test_year": year,
            "teacher_label": test["teacher_label"],
            "pred_hmm_filtered": probs.argmax(axis=1),
            **dict(zip(PROB_COLUMNS, probs.T)),
            "pred_ma200": test["pred_ma200"],
            "pred_majority": majority_label(prices, train.index),
            **detector.fit_info_
        }, index=test.index))
    return pd.concat(frames) if frames else pd.DataFrame()


# 5. REGIME RETURN & VOLATILITY STATS

def compute_regime_stats(
    df: pd.DataFrame,
    return_col: str = "return",
    vol_col: str = "volatility",
    regime_col: str = "regime"
) -> pd.DataFrame:
    """
    Thống kê đặc tính Lợi suất và Biến động theo từng Trạng thái (Regime).
    """
    stats_list = []
    regime_names = {0: "Bear", 1: "Sideways", 2: "Bull"}

    for r_val, name in regime_names.items():
        sub = df[df[regime_col] == r_val]
        if sub.empty:
            continue

        rets = sub[return_col].dropna()
        vols = sub[vol_col].dropna() if vol_col in sub.columns else pd.Series([])

        ann_ret = np.mean(rets) * SETTINGS.TRADING_DAYS
        ann_vol = np.std(rets, ddof=1) * np.sqrt(SETTINGS.TRADING_DAYS)
        skew_v = stats.skew(rets) if len(rets) > 3 else 0.0

        stats_list.append({
            "regime_code": r_val,
            "regime_name": name,
            "days_count": len(rets),
            "percentage_of_time": len(rets) / len(df) * 100.0,
            "annualized_return": ann_ret,
            "annualized_volatility": ann_vol,
            "skewness": skew_v,
            "mean_estimator_vol": vols.mean() if not vols.empty else np.nan
        })

    return pd.DataFrame(stats_list)


# 6. REGIME HEATMAP (MÃ x THÁNG)

def monthly_rule_regimes(close: pd.Series, baseline: Optional[RuleBasedMA200Baseline] = None) -> pd.Series:
    """
    Regime phổ biến nhất mỗi tháng theo quy tắc MA200 + Slope (index "YYYY-MM").
    Các phiên chưa đủ dữ liệu để tính MA và slope bị bỏ, không tính là Sideways.
    """
    baseline = baseline or RuleBasedMA200Baseline()
    regimes = baseline.predict(close).iloc[baseline.window + baseline.slope_window - 1:]
    if regimes.empty:
        return pd.Series(dtype=int)
    return regimes.groupby(regimes.index.strftime("%Y-%m")).agg(lambda x: int(x.mode().iloc[0]))
