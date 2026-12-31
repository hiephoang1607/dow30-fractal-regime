"""
Ghi lại nguồn gốc dữ liệu trong data/processed, để không nhầm dữ liệu giả lập với dữ liệu thật.
"""
import json
from datetime import datetime
from pathlib import Path

SOURCE_FILE = "data_source.json"

# Kết quả tính ra từ dữ liệu clean: phải tính lại mỗi khi dữ liệu clean thay đổi.
DERIVED_FILES = [
    "intraday_volume_quality.parquet",
    "structural_break_tests.parquet",
    "volume_bars.parquet",
    "dollar_bars.parquet",
    "bars_kurtosis.parquet",
    "rolling_hurst.parquet",
    "fractal_summary.parquet",
    "structural_breaks.parquet",
    "volatility_estimates.parquet",
    "volatility_benchmark.parquet",
    "regime_predictions.parquet",
    "regime_summary.parquet",
    "regime_evaluation.parquet",
    "regime_walkforward.parquet",
    "regime_walkforward_predictions.parquet",
    "regime_model_selection.parquet",
    "regime_heatmap.parquet",
]


def write_data_source(processed_dir: Path, is_mock: bool, **details) -> None:
    info = {
        "is_mock": is_mock,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **details
    }
    (processed_dir / SOURCE_FILE).write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read_data_source(processed_dir: Path) -> dict | None:
    path = processed_dir / SOURCE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def warn_if_mock(processed_dir: Path) -> None:
    info = read_data_source(processed_dir)
    if info is None:
        print("  [CẢNH BÁO] Không rõ nguồn gốc dữ liệu. Hãy chạy lại run_stage1.py.")
    elif info["is_mock"]:
        print("  [CẢNH BÁO] Đang dùng dữ liệu giả lập. Không dùng kết quả để kết luận về Dow Jones 30.")


def clear_derived_files(processed_dir: Path) -> None:
    """Xóa kết quả của các giai đoạn sau, vì chúng thuộc về dữ liệu clean cũ."""
    for name in DERIVED_FILES:
        (processed_dir / name).unlink(missing_ok=True)
