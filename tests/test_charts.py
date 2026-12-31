import sys
from pathlib import Path

import pandas as pd
import pytest

from conftest import needs_data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from charts import MIN_DISTRICT_TOTAL, district_shares


def test_shares_add_up_and_small_districts_are_left_out():
    summary = pd.DataFrame({"district": ["Büyük", "Büyük", "Küçük"],
                            "department": ["Zabıta", "Fen İşleri", "Zabıta"],
                            "count": [MIN_DISTRICT_TOTAL, MIN_DISTRICT_TOTAL, 1]})
    shares = district_shares(summary)
    assert shares["district"].unique().tolist() == ["Büyük"]
    assert shares["share"].sum() == pytest.approx(1)


@needs_data
def test_dashboard_file_contains_only_counts():
    # Panele metin ya da kişisel bilgi sızmamalı
    assert pd.read_csv(ROOT / "data/summary.csv").columns.tolist() == ["district", "department", "count"]
