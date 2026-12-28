import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess import clean_text


@pytest.mark.parametrize("district", ["Mamak", "Kadıköy", "Çankaya"])
def test_every_district_becomes_the_same_token(district):
    # Model ilçeyi göremezse ilçeye göre karar da veremez
    assert clean_text(f"{district} Belediyesi yolda çukur var") == "yeradı belediyesi yolda çukur var"


@pytest.mark.parametrize("ankara, istanbul", [("ASKİ", "İSKİ"), ("EGO", "İETT")])
def test_city_agencies_share_one_token(ankara, istanbul):
    assert clean_text(f"{ankara} gelmedi") == clean_text(f"{istanbul} gelmedi")
