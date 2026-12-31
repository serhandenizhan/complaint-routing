import sys
from pathlib import Path

import pandas as pd

from conftest import needs_data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_datasets import short_title
from departments import HUMAN_REVIEW
from evaluate import count_decisions, load_sets
from tune_tfidf import split_by_complaint


@needs_data
def test_no_complaint_is_in_both_sets():
    train, test = load_sets()
    assert set(train["id"].dropna()).isdisjoint(test["id"])
    assert set(train["clean"]).isdisjoint(test["clean"])


@needs_data
def test_mock_rows_exist_only_in_training():
    # Mock kayıtların id'si yok, testteki her kaydın ise gerçek bir id'si olmalı
    train, test = load_sets()
    assert train.loc[train["source"].str.startswith("mock"), "id"].isna().all()
    assert test["id"].notna().all()


@needs_data
def test_demo_sentences_are_not_in_training():
    train, _ = load_sets()
    demo = pd.read_csv(ROOT / "mock/demo_sentences.csv")
    assert set(demo["text"].str.lower()).isdisjoint(train["text"].str.lower())


def test_short_title_drops_the_municipality_name():
    assert short_title("Mamak Belediyesi Sokakta Büyük Çukur Var") == "Sokakta Büyük Çukur Var"


def test_a_complaint_and_its_title_are_never_on_both_sides():
    train = pd.DataFrame({"id": list(range(10)) * 2 + [None] * 2, "label": ["Zabıta", "Fen İşleri"] * 11,
                          "source": ["rule"] * 10 + ["title"] * 10 + ["mock_base"] * 2})
    for lesson, exam in split_by_complaint(train, count=5):
        assert set(train["source"].iloc[exam]) == {"rule"}
        assert set(train["id"].iloc[lesson].dropna()).isdisjoint(train["id"].iloc[exam])


def test_decisions_are_counted_by_outcome():
    labels = ["Zabıta", "Zabıta", "Zabıta", HUMAN_REVIEW]
    decisions = ["Zabıta", "Fen İşleri", HUMAN_REVIEW, "Zabıta"]
    assert count_decisions(labels, decisions) == {"correct": 1, "wrong": 1, "person": 1, "unclear_routed": 1}
