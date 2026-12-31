import sys
from pathlib import Path

import pandas as pd
import pytest

from conftest import needs_models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from departments import HUMAN_REVIEW
from incidents import IncidentDetector
from mock_stream import TOPICS
from router import Router
from storage import ComplaintStore

pytestmark = needs_models   # Bu dosyadaki bütün testler

NOW = pd.Timestamp("2027-01-02 12:00")


@pytest.fixture(scope="module")
def detector():
    return IncidentDetector(Router.load())


def make_complaints(reporters, neighborhoods=("Moda",) * 6, hours_ago=1, texts=TOPICS["su_kesintisi"]):
    return pd.DataFrame({
        "created_at": NOW - pd.Timedelta(hours=hours_ago), "district": "Kadıköy",
        "neighborhood": neighborhoods, "reporter": reporters, "text": texts})


def test_six_neighbours_with_the_same_problem_make_one_incident(detector):
    incidents = detector.find(make_complaints(list("abcdef")), NOW)
    assert len(incidents) == 1
    assert incidents[0].reporters >= 5
    assert incidents[0].department == "Büyükşehir'e aktar"


def test_one_person_writing_six_times_is_not_an_incident(detector):
    assert detector.find(make_complaints(["a"] * 6), NOW) == []


def test_different_neighbourhoods_are_not_merged(detector):
    places = ["Moda", "Moda", "Moda", "Bostancı", "Bostancı", "Bostancı"]
    assert detector.find(make_complaints(list("abcdef"), places), NOW) == []


def test_old_complaints_do_not_count(detector):
    assert detector.find(make_complaints(list("abcdef"), hours_ago=30), NOW) == []


def test_store_keeps_odd_text_safely(tmp_path):
    store = ComplaintStore(tmp_path / "test.db")
    text = "su'yum yok'); DROP TABLE complaints; --"
    store.add(created_at=NOW, district="Kadıköy", neighborhood="Moda", reporter="a",
              text=text, department="Zabıta", confidence=0.9)
    assert store.all()["text"].tolist() == [text]


def test_a_problem_outside_the_municipality_is_not_given_to_a_department(detector):
    texts = ["Elektrikler kesildi", "Sabahtan beri elektrik yok", "Elektrik kesintisi ne zaman bitecek",
             "Evde elektrik yok", "Yine elektrikler gitti", "Mahallede elektrik kesik"]
    incidents = detector.find(make_complaints(list("abcdef"), texts=texts), NOW)
    assert [incident.department for incident in incidents] == [HUMAN_REVIEW]
