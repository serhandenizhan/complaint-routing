import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from label_rules import label
from split_data import mask_personal_info


@pytest.mark.parametrize("text, expected", [
    ("Sokağımızda çöp konteyneri yok, çöpler yerde", "T"),
    ("Asfalt çöktü, yolda büyük çukur var", "F"),
    ("Sokak köpekleri saldırıyor", "V"),
    ("Emlak vergisi ödeme sayfası çalışmıyor", "M"),
    ("Mahallede su kesintisi var, sular kesildi", "B"),
])
def test_clear_complaints_get_the_right_department(text, expected):
    assert label(text) == expected


def test_unclear_complaint_gets_no_label():
    # Kanıt yoksa tahmin yapma, insana bırak
    assert label("Belediyeden hiç memnun değilim") is None


@pytest.mark.parametrize("district", ["Mamak", "Kadıköy", ""])
def test_district_name_does_not_change_the_department(district):
    assert label(f"{district} sokağımızda asfalt çukur dolu") == "F"


def test_personal_info_is_masked():
    masked = mask_personal_info("Tel 0532 123 45 67, a@b.com, 06 ABC 123")
    assert masked == "Tel [TELEFON], [EPOSTA], [PLAKA]"
