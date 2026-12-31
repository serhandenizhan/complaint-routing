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


@pytest.mark.parametrize("text, cleaned", [
    ("Mamaktaki park", "yeradı park"),
    ("Gölbaşındaki yol", "yeradı yol"),
    ("kadikoyde yol bozuk", "yeradı yol bozuk"),
    ("Kartal'da çöp var", "yeradı çöp var"),
    ("Ankara Kazan yolu", "yeradı yeradı yolu"),
])
def test_place_names_are_hidden(text, cleaned):
    assert clean_text(text) == cleaned


@pytest.mark.parametrize("text", ["kazan dairesinden duman çıkıyor", "demir çubuk var", "kartal kondu",
                                  "para kazandım", "yollar sisli"])
def test_everyday_words_stay(text):
    assert clean_text(text) == text


def test_only_the_neighborhood_name_is_hidden():
    assert clean_text("Yolda çukur var Çiçek Mahallesi") == "yolda çukur var yeradı mahallesi"
