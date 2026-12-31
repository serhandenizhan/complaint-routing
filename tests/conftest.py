"""data/ and models/ are not in the repository. Tests that need them are skipped in a fresh clone."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (ROOT / "data/processed/train.csv").exists(), reason="data/ is missing")
needs_models = pytest.mark.skipif(not (ROOT / "models/berturk").exists(), reason="models/ is missing")
