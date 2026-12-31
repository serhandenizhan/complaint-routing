import sys
from pathlib import Path

import pytest

from conftest import needs_models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from departments import HUMAN_REVIEW
from ensemble import EnsembleModel
from router import CONFIDENCE_THRESHOLD, Router

pytestmark = needs_models   # Bu dosyadaki bütün testler


@pytest.fixture(scope="module")
def router():
    return Router.load()


@pytest.mark.parametrize("district", ["Mamak'ta", "Kadıköy'de", ""])
def test_same_complaint_gets_the_same_answer_in_every_district(router, district):
    result = router.route(f"{district} sokağımızda büyük bir çukur var, asfalt bozuk")
    assert result.department == "Fen İşleri"


def test_low_confidence_goes_to_a_person(router):
    result = router.route("asdf qwer zxcv")
    assert result.confidence < CONFIDENCE_THRESHOLD
    assert result.department == HUMAN_REVIEW


def test_greeting_without_a_complaint_goes_to_a_person(router):
    # Burada model kararsız değil: metnin hiçbir birime ait olmadığından emin
    assert router.route("Merhaba, iyi günler dilerim").department == HUMAN_REVIEW


@pytest.mark.parametrize("text, department", [
    ("Su yok", "Büyükşehir'e aktar"),
    ("Garajımın önüne araba park etmişler", "Zabıta"),
    ("Parktaki salıncak kırık", "Park ve Bahçeler"),
])
def test_short_everyday_sentences(router, text, department):
    assert router.route(text).department == department


def test_model_order_mismatch_is_rejected(router):
    class OtherModel:
        classes_ = ["Zabıta"]

    with pytest.raises(ValueError):
        EnsembleModel(router.model.tfidf, OtherModel())


@pytest.mark.parametrize("text, department", [
    ("copler alinmio", "Temizlik İşleri"),
    ("trafik isiklari calismiyor", "Büyükşehir'e aktar"),
    ("Başkanla görüşmek istiyorum", HUMAN_REVIEW),
])
def test_weak_spots_found_in_live_trials(router, text, department):
    assert router.route(text).department == department


@pytest.mark.parametrize("text, department", [
    ("Elektrikler gitti", HUMAN_REVIEW),           # Elektrik belediyenin işi değil
    ("Sular gitti", "Büyükşehir'e aktar"),
    ("Kafe masaları kaldırımı kapatmış", "Zabıta"),
    ("Kaldırım taşları kırılmış", "Fen İşleri"),
])
def test_similar_words_different_departments(router, text, department):
    assert router.route(text).department == department


@pytest.mark.parametrize("text, pair", [
    ("Sivrisinek ilaçlaması yapılmadı", "sivrisinek + ilaçlaması"),
    ("yüzme kursu var mı", "yüzme + kursu"),
])
def test_words_that_matter_only_together_are_shown_as_a_pair(router, text, pair):
    assert router.route(text).key_words[0] == pair


def test_one_strong_word_is_not_paired_with_a_neighbor(router):
    assert not any("+" in word for word in router.route("park pislik içinde şişe dolu").key_words)
