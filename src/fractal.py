"""
Module tính toán Hurst Exponent và Fractal Analysis:
- R/S Analysis (Anis-Lloyd correction + Bootstrap CI)
- Detrended Fluctuation Analysis (DFA-1, DFA-2)
- Multifractal DFA (MFDFA: h(q), tau(q), f(alpha), delta_alpha)
- Surrogate Generators (Shuffle & Fourier Phase Randomization)
- Synthetic Data Generators (fGn Davies-Harte/Spectral & Binomial Cascade)
- Rolling Hurst Computation
"""
from functools import lru_cache
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import stats

# 1. GENERATOR DỮ LIỆU TỔNG HỢP (SYNTHETIC VALIDATION)

def generate_fgn(n_samples: int = 2000, H: float = 0.5, seed: Optional[int] = 42) -> np.ndarray:
    """
    Sinh chuỗi fractional Gaussian noise (fGn) với Hurst exponent H cho trước
    bằng phương pháp Davies-Harte (nhúng vòng, đúng chính xác về autocovariance).
    """
    if not 0.0 < H < 1.0:
        raise ValueError("H phải nằm trong khoảng (0, 1).")
    rng = np.random.default_rng(seed)
    n = n_samples

    k = np.arange(n + 1, dtype=float)
    gamma = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    # Hàng đầu của ma trận circulant kích thước 2n
    eigenvalues = np.fft.fft(np.r_[gamma, gamma[-2:0:-1]]).real
    eigenvalues = np.maximum(eigenvalues, 0.0)

    m = len(eigenvalues)
    noise = rng.normal(size=m) + 1j * rng.normal(size=m)
    signal = np.fft.fft(np.sqrt(eigenvalues / m) * noise).real[:n]
    return (signal - np.mean(signal)) / np.std(signal)


def generate_binomial_cascade(n_levels: int = 12, p: float = 0.6) -> np.ndarray:
    """
    Sinh chuỗi Multifractal Binomial Cascade có phổ $h(q)$ đã biết lý thuyết.
    """
    series = np.array([1.0])
    for _ in range(n_levels):
        left = series * p
        right = series * (1.0 - p)
        series = np.column_stack((left, right)).flatten()
    return series


def binomial_cascade_hq(q: np.ndarray, p: float = 0.6) -> np.ndarray:
    """h(q) lý thuyết của binomial cascade: (1 - log2(p^q + (1-p)^q)) / q."""
    q = np.asarray(q, dtype=float)
    return (1.0 - np.log2(p ** q + (1.0 - p) ** q)) / q


# 2. SURROGATE GENERATORS (BÓC TÁCH NGUỒN ĐA FRACTAL)

def shuffle_series(series: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """
    Xáo trộn ngẫu nhiên (Shuffle): Triệt tiêu tương quan thời gian,
    giữ nguyên phân phối xác suất (đuôi dày).
    """
    if seed is not None:
        np.random.seed(seed)
    shuffled = series.copy()
    np.random.shuffle(shuffled)
    return shuffled


def phase_randomized_surrogate(series: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """
    Tạo Surrogate ngẫu nhiên hóa Pha (Fourier Phase Randomization):
    Giữ nguyên Phổ công suất & Tự tương quan tuyến tính (ACF),
    triệt tiêu tính phi tuyến và đuôi dày phi chuẩn.
    """
    if seed is not None:
        np.random.seed(seed)

    n = len(series)
    fft_vals = np.fft.rfft(series)
    amplitude = np.abs(fft_vals)

    # Randomize phases
    phases = np.random.uniform(0, 2 * np.pi, len(fft_vals))
    phases[0] = 0.0  # Giữ nguyên DC
    if n % 2 == 0:
        phases[-1] = 0.0

    surrogate_fft = amplitude * np.exp(1j * phases)
    surrogate = np.fft.irfft(surrogate_fft, n=n)
    return surrogate


# 3. RESCALED RANGE ANALYSIS (R/S) VỚI HIỆU CHỈNH ANIS-LLOYD

def anis_lloyd_expected_rs(n: int) -> float:
    """
    Tính giá trị kỳ vọng E[R/S(n)] lý thuyết theo công thức Anis-Lloyd (1976)
    để loại bỏ bias ở mẫu nhỏ.
    """
    if n < 3:
        return 1.0

    i_arr = np.arange(1, n)
    sum_val = np.sum(np.sqrt((n - i_arr) / i_arr))

    if n <= 340:
        from scipy.special import gamma
        coeff = gamma((n - 1) / 2.0) / (np.sqrt(np.pi) * gamma(n / 2.0))
        return coeff * sum_val
    else:
        # Xấp xấp Stirling cho n lớn
        coeff = 1.0 / np.sqrt(0.5 * np.pi * n)
        return coeff * sum_val


def rs_hurst(
    series: np.ndarray,
    scale_min: int = 10,
    scale_max: Optional[int] = None,
    num_scales: int = 20,
    anis_lloyd_correct: bool = True,
    bootstrap_ci: bool = False,
    n_boot: int = 100,
    boot_seed: Optional[int] = 42
) -> Tuple[float, Dict]:
    """
    Tính Hurst Exponent bằng phương pháp R/S Analysis.
    Trả về Hurst exponent và dictionary chi tiết (scales, RS_values, CI).

    CI dùng bootstrap tham số: sinh fGn có cùng độ dài và H ước lượng, rồi đo sai số của
    chính ước lượng R/S. Xáo trộn từng quan sát sẽ phá tương quan và luôn kéo CI về 0.5.
    """
    x = np.asarray(series, dtype=float)
    N = len(x)
    if scale_max is None:
        scale_max = N // 4

    scales = np.unique(np.logspace(np.log10(scale_min), np.log10(scale_max), num_scales).astype(int))
    rs_list = []
    used_scales = []

    for n in scales:
        num_blocks = N // n
        if num_blocks < 1:
            continue

        rs_blocks = []
        for b in range(num_blocks):
            block = x[b * n : (b + 1) * n]
            mean_b = np.mean(block)
            y = np.cumsum(block - mean_b)
            r = np.max(y) - np.min(y)
            s = np.std(block, ddof=1)
            if s > 1e-12:
                rs_blocks.append(r / s)

        if len(rs_blocks) > 0:
            avg_rs = np.mean(rs_blocks)
            if anis_lloyd_correct:
                e_rs = anis_lloyd_expected_rs(n)
                # Anis-Lloyd correction
                avg_rs = avg_rs - e_rs + np.sqrt(0.5 * np.pi * n)

            rs_list.append(max(avg_rs, 1e-8))
            used_scales.append(n)

    scales = np.array(used_scales)
    log_scales = np.log(scales)
    log_rs = np.log(rs_list)

    # Hồi quy log-log
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_scales, log_rs)
    hurst = slope

    ci_lower, ci_upper = np.nan, np.nan
    if bootstrap_ci and N > 50:
        h_sim = float(np.clip(hurst, 0.02, 0.98))
        seeds = np.random.default_rng(boot_seed).integers(0, 2**32 - 1, size=n_boot)
        errors = [
            rs_hurst(generate_fgn(N, h_sim, seed=int(sd)), scale_min, scale_max,
                     num_scales, anis_lloyd_correct, False)[0] - h_sim
            for sd in seeds
        ]
        err_low, err_high = np.percentile(errors, [2.5, 97.5])
        ci_lower, ci_upper = hurst - err_high, hurst - err_low

    details = {
        "scales": scales,
        "rs_values": np.array(rs_list),
        "r2": r_value ** 2,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper
    }
    return hurst, details


# 4. DETRENDED FLUCTUATION ANALYSIS (DFA)

@lru_cache(maxsize=512)
def _poly_basis(n: int, order: int) -> np.ndarray:
    """Cơ sở trực chuẩn của đa thức bậc `order` trên n điểm."""
    t = np.linspace(-1.0, 1.0, n)
    q, _ = np.linalg.qr(np.vander(t, order + 1))
    return q


def _segment_variances(profile: np.ndarray, n: int, order: int) -> np.ndarray:
    """Phương sai sau khử xu hướng của 2*m đoạn độ dài n (quét xuôi và quét ngược)."""
    N = len(profile)
    m = N // n
    segments = np.vstack([
        profile[: m * n].reshape(m, n),
        profile[N - m * n:].reshape(m, n)
    ])
    basis = _poly_basis(n, order)
    # Trừ trung bình từng đoạn trước để giữ độ chính xác số học
    segments = segments - segments.mean(axis=1, keepdims=True)
    residuals = segments - (segments @ basis) @ basis.T
    return np.mean(residuals ** 2, axis=1)


def dfa_hurst(
    series: np.ndarray,
    scale_min: int = 10,
    scale_max: Optional[int] = None,
    num_scales: int = 20,
    order: int = 1
) -> Tuple[float, Dict]:
    """
    Tính Hurst Exponent bằng phương pháp DFA (Detrended Fluctuation Analysis).
    order=1 (DFA-1: tuyến tính), order=2 (DFA-2: bậc 2).
    """
    x = np.asarray(series, dtype=float)
    N = len(x)
    if scale_max is None:
        scale_max = N // 4

    # Profile Y(k) = cumsum(x - mean)
    y = np.cumsum(x - np.mean(x))

    scales = np.unique(np.logspace(np.log10(scale_min), np.log10(scale_max), num_scales).astype(int))
    fluctuations = []

    for n in scales:
        m = N // n
        if m < 1:
            continue

        # Tiến và Lùi (2 * m segments)
        f2_segments = _segment_variances(y, int(n), order)

        f_n = np.sqrt(np.mean(f2_segments))
        fluctuations.append(f_n)

    scales = scales[: len(fluctuations)]
    log_scales = np.log(scales)
    log_f = np.log(fluctuations)

    slope, intercept, r_value, p_value, std_err = stats.linregress(log_scales, log_f)
    hurst = slope

    details = {
        "scales": scales,
        "fluctuations": np.array(fluctuations),
        "r2": r_value ** 2
    }
    return hurst, details


def hurst_null_band(
    series: np.ndarray, window: Optional[int] = None, n_sim: int = 300, seed: int = 42
) -> Dict[str, float]:
    """
    Vùng 95% của Hurst DFA-1 khi không có trí nhớ: đảo dấu ngẫu nhiên từng lợi suất, nên giữ nguyên
    độ lớn và cụm biến động nhưng phá tự tương quan. Ước lượng nằm trong vùng này chưa khác 0.5.
    window: mô phỏng cho rolling Hurst, mỗi lần lấy một đoạn `window` phiên bất kỳ của chuỗi.
    """
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_sim):
        if window is None:
            sims.append(dfa_hurst(x * rng.choice([-1.0, 1.0], len(x)))[0])
        else:
            start = int(rng.integers(0, len(x) - window + 1))
            part = x[start:start + window] * rng.choice([-1.0, 1.0], window)
            sims.append(dfa_hurst(part, scale_min=8, scale_max=window // 4)[0])
    low, high = np.percentile(sims, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


# 5. MULTIFRACTAL DFA (MFDFA)

def mfdfa(
    series: np.ndarray,
    q_list: Optional[np.ndarray] = None,
    scale_min: int = 10,
    scale_max: Optional[int] = None,
    num_scales: int = 20,
    order: int = 1
) -> Dict:
    """
    Tính Phổ Đa Fractal MFDFA:
    - h(q): Generalized Hurst Exponents
    - tau(q): Mass Exponents
    - alpha: Singularity Exponents
    - f(alpha): Multifractal Spectrum
    - delta_alpha: Độ rộng phổ đa fractal (Delta Alpha = alpha_max - alpha_min)
    """
    x = np.asarray(series, dtype=float)
    N = len(x)
    if scale_max is None:
        scale_max = N // 4

    if q_list is None:
        q_list = np.linspace(-5, 5, 101)

    y = np.cumsum(x - np.mean(x))
    scales = np.unique(np.logspace(np.log10(scale_min), np.log10(scale_max), num_scales).astype(int))

    fq_matrix = np.zeros((len(q_list), len(scales)))

    for j, n in enumerate(scales):
        m = N // n
        if m < 1:
            continue

        f2_arr = np.maximum(_segment_variances(y, int(n), order), 1e-12)

        for i, q in enumerate(q_list):
            if abs(q) < 1e-6:
                # Limit q -> 0
                fq_matrix[i, j] = np.exp(0.5 * np.mean(np.log(f2_arr)))
            else:
                fq_matrix[i, j] = (np.mean(f2_arr ** (q / 2.0))) ** (1.0 / q)

    # Tính h(q) bằng slope log(F_q(n)) vs log(n)
    h_q = []
    log_scales = np.log(scales)
    for i in range(len(q_list)):
        log_fq = np.log(fq_matrix[i, :])
        slope, _, _, _, _ = stats.linregress(log_scales, log_fq)
        h_q.append(slope)

    h_q = np.array(h_q)

    # tau(q) = q * h(q) - 1
    tau_q = q_list * h_q - 1.0

    # alpha = d(tau)/dq
    alpha = np.gradient(tau_q, q_list)

    # f(alpha) = q * alpha - tau(q)
    f_alpha = q_list * alpha - tau_q

    delta_alpha = np.max(alpha) - np.min(alpha)
    delta_h = np.max(h_q) - np.min(h_q)

    return {
        "q": q_list,
        "h_q": h_q,
        "tau_q": tau_q,
        "alpha": alpha,
        "f_alpha": f_alpha,
        "delta_alpha": delta_alpha,
        "delta_h": delta_h,
        "scales": scales,
        "fq_matrix": fq_matrix
    }


# 6. ROLLING HURST COMPUTATION

def compute_rolling_hurst(
    series: pd.Series,
    window: int = 250,
    step: int = 10,
    method: str = "dfa"
) -> pd.DataFrame:
    """
    Tính Rolling Hurst Exponent với cửa sổ trượt (window) và bước nhảy (step).
    """
    vals = series.values
    n = len(vals)

    timestamps = []
    hurst_vals = []

    for i in range(window, n + 1, step):
        sub_s = vals[i - window : i]
        ts = series.index[i - 1] if isinstance(series.index, pd.DatetimeIndex) else i

        if method == "dfa":
            h, _ = dfa_hurst(sub_s, scale_min=8, scale_max=window // 4)
        else:
            h, _ = rs_hurst(sub_s, scale_min=8, scale_max=window // 4)

        timestamps.append(ts)
        hurst_vals.append(h)

    res = pd.DataFrame({"hurst": hurst_vals}, index=timestamps)
    return res
