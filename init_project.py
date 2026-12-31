# init_project.py / main.py
from pathlib import Path

# Đường dẫn thư mục đích
TARGET_DIR = Path(__file__).resolve().parent

# Danh sách các thư mục cần tạo
DIRS = [
    "data/raw",
    "data/interim",
    "data/processed",
    "src",
    "app",
    "tests",
]

# Nội dung chi tiết từng file
FILES = {}

FILES["pyproject.toml"] = """[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "dow30-fractal"
version = "0.1.0"
description = "Dow Jones 30 EDA, Fractal Analysis, Structural Breaks & Regime Detection"
authors = [{name = "Quant Research"}]
requires-python = ">=3.10,<3.14"
dependencies = [
    "numpy>=1.24.0,<3.0.0",
    "pandas>=2.0.0,<4.0.0",
    "pyarrow>=14.0.0,<25.0.0",
    "yfinance>=1.4.0,<2.0.0",
    "scipy>=1.10.0",
    "statsmodels>=0.15.0",
    "scikit-learn>=1.3.0",
    "ruptures>=1.1.8",
    "hmmlearn>=0.3.0",
    "streamlit>=1.50.0",
    "plotly>=5.17.0",
    "matplotlib>=3.7.0",
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0"
]

[tool.setuptools]
packages = ["src"]

[tool.pytest.ini_options]
minversion = "7.0"
addopts = "-ra -q --durations=5"
testpaths = ["tests"]
pythonpath = ["."]
"""

FILES[".gitignore"] = """# Data files
data/raw/*
data/interim/*
data/processed/*
!data/raw/.gitkeep
!data/interim/.gitkeep
!data/processed/.gitkeep

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.venv/
ENV/

# Jupyter
.ipynb_checkpoints/

# IDE
.vscode/
.idea/

# Testing & Coverage
.pytest_cache/
.coverage
htmlcov/
"""

FILES["src/__init__.py"] = '''"""Dow Jones 30 Fractal & Structural Break Analysis Package."""
from src.config import SETTINGS, set_seed

__version__ = "0.1.0"
__all__ = ["SETTINGS", "set_seed"]
'''

FILES["src/config.py"] = '''"""Cấu hình toàn cục cho dự án Dow Jones 30 Fractal."""'''

FILES["src/io.py"] = '''"""Module đọc/ghi dữ liệu hiệu năng cao với PyArrow."""'''

FILES["src/corp_actions.py"] = '''"""Module xử lý sự kiện doanh nghiệp (cổ tức, chia tách)."""'''

FILES["src/bars.py"] = '''"""Module dựng Time bars, Volume bars, và Dollar bars từ Tick data."""'''

FILES["src/volatility.py"] = '''"""Module tính toán các chỉ số biến động (Close-to-Close, Parkinson, Yang-Zhang)."""'''

FILES["src/fractal.py"] = '''"""Module tính toán Hurst Exponent (R/S, DFA, MFDFA)."""'''

FILES["src/breaks.py"] = '''"""Module kiểm định điểm gãy cấu trúc (Chow Test, CUSUM, PELT)."""'''

FILES["src/regimes.py"] = '''"""Module phân loại trạng thái thị trường (Regime Detection - HMM, GMM)."""'''

FILES["app/streamlit_app.py"] = '''"""Streamlit Mini-Dashboard cho Dow Jones 30 Fractal Analysis."""'''

FILES["tests/conftest.py"] = '''"""Pytest Fixtures & Setup."""'''

FILES["tests/test_setup.py"] = '''"""Bài kiểm thử tự động xác minh cấu hình Giai đoạn 0."""'''

def create_project():
    """Tạo toàn bộ thư mục và file khởi tạo tại TARGET_DIR."""
    print(f" Bắt đầu khởi tạo dự án Dow Jones 30 Fractal Analysis tại: {TARGET_DIR}")
    
    # 1. Tạo thư mục đích nếu chưa tồn tại
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Tạo các thư mục con
    for d in DIRS:
        p = TARGET_DIR / d
        p.mkdir(parents=True, exist_ok=True)
        # Tạo .gitkeep cho các thư mục data
        if "data" in d:
            (p / ".gitkeep").touch()
        print(f"  [+] Thư mục đã tạo: {p}")

    # 3. Tạo các file cấu hình và code mẫu
    for filepath, content in FILES.items():
        p = TARGET_DIR / filepath
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            print(f"  [=] Giữ nguyên file đã có: {p}")
            continue
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  [+] File đã tạo: {p}")

    print(f"\nHoàn thành Giai đoạn 0: Setup thành công tại {TARGET_DIR}!")

# if __name__ == "__main__":
#     create_project()
