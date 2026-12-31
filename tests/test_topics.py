import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from departments import HUMAN_REVIEW
from router import Router
from topics import find_departments, split_message


@pytest.fixture(scope="module")
def router():
    return Router.load()


@needs_models
def test_two_problems_go_to_a_person_with_both_departments(router):
    result = router.route("Çöpler alınmıyor, ayrıca sokak lambası da yanmıyor")
    assert result.department == HUMAN_REVIEW
    assert set(result.topics) == {"Temizlik İşleri", "Fen İşleri"}


@needs_models
@pytest.mark.parametrize("text, department", [
    ("Çöpler toplanmıyor, ayrıca konteyner de kırık", "Temizlik İşleri"),
    ("Köpekler hem çocukları kovalıyor hem de gece havlıyor", "Veteriner İşleri"),
])
def test_two_complaints_for_one_department_are_routed(router, text, department):
    result = router.route(text)
    assert result.department == department
    assert result.topics == []


def test_long_story_is_not_split_at_every_sentence():
    assert len(split_message("Yol bozuk. " + "Araba çukura girdi. " * 12)) == 1


def test_without_a_connector_the_second_sentence_needs_stronger_evidence():
    class FixedRouter:
        classes = ["Temizlik İşleri", "Veteriner İşleri"]
        clean = staticmethod(lambda text: text)

        class model:
            @staticmethod
            def predict_proba(pieces):
                return np.array([[0.99, 0.01], [0.30, 0.70]])

    assert find_departments("Çöpler alınmadı. Kediler geldi.", FixedRouter, 0.60) == ["Temizlik İşleri"]
    assert len(find_departments("Çöpler alınmadı, bir de kediler geldi.", FixedRouter, 0.60)) == 2
