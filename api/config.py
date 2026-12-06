"""Paths and settings. Everything is resolved relative to this file, never to the working directory."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file (if present) without overriding real environment variables."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv(PROJECT_ROOT / ".env")

# Folder holding rossm_train_df.csv / rossm_test_df.csv (see scripts/prepare_data.py)
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
# Folder where trained models are stored (one sub-folder per model name)
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models")).expanduser().resolve()

TRAIN_FILE = "rossm_train_df.csv"
TEST_FILE = "rossm_test_df.csv"

# The 2015 file is split by date: validation before this date, test from this date on (as in nb09)
VALIDATION_END = "2015-04-01"

SEED = 42
MAX_BATCH_ROWS = 20_000
MAX_FORECAST_DAYS = 400

# Train in a child process so the API keeps answering /health during (CPU-heavy) training. Set to 0 to disable.
TRAIN_IN_SUBPROCESS = os.getenv("TRAIN_IN_SUBPROCESS", "1") not in ("0", "false", "False")
