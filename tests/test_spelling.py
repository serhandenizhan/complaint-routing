import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from conftest import needs_models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ensemble import BERTURK_PATH
from spelling import SpellingFixer

pytestmark = needs_models   # Bu dosyadaki bütün testler

# Küçük bir sözlük yeter: her kelime şikayetlerde sık geçmiş gibi
WORDS = "çöpler alınmıyor asfalt çökmüş trafik ışıkları olmuş korkuyoruz bilet kursu"


@pytest.fixture
def spelling():
    return SpellingFixer([WORDS] * 10, AutoTokenizer.from_pretrained(BERTURK_PATH))


@pytest.mark.parametrize("written, expected", [
    ("copler alinmiyor", "çöpler alınmıyor"),      # Türkçe harf eksik
    ("copler alinmio", "çöpler alınmıyor"),        # Konuşma dili
    ("asvalt cokmus", "asfalt çökmüş"),            # Tek harf hatası
    ("TRAFIK ISIKLARI", "trafik ışıkları"),        # Büyük harf, İ ve Ş yok
])
def test_careless_writing_is_repaired(spelling, written, expected):
    assert spelling.fix(written) == expected


@pytest.mark.parametrize("text", ["köpek ölmüş", "öğrenci bursu"])
def test_careful_writing_is_not_changed(spelling, text):
    assert spelling.fix(text) == text


def test_unknown_words_stay_as_they_are(spelling):
    assert spelling.fix("asdf qwer") == "asdf qwer"


def test_valid_word_is_not_replaced_by_a_similar_one(spelling):
    # "kursu" daha sık geçse bile "bursu" geçerli bir kelime
    assert spelling.fix("ogrenci bursu").endswith("bursu")
