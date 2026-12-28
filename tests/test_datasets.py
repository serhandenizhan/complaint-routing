import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_datasets import short_title
from evaluate import load_sets


def test_no_complaint_is_in_both_sets():
    train, test = load_sets()
    assert set(train["id"].dropna()).isdisjoint(test["id"])
    assert set(train["clean"]).isdisjoint(test["clean"])


def test_mock_rows_exist_only_in_training():
    # Mock kayıtların id'si yok, testteki her kaydın ise gerçek bir id'si olmalı
    train, test = load_sets()
    assert train.loc[train["source"].str.startswith("mock"), "id"].isna().all()
    assert test["id"].notna().all()


def test_demo_sentences_are_not_in_training():
    train, _ = load_sets()
    demo = pd.read_csv(ROOT / "mock/demo_sentences.csv")
    assert set(demo["text"].str.lower()).isdisjoint(train["text"].str.lower())


def test_short_title_drops_the_municipality_name():
    assert short_title("Mamak Belediyesi Sokakta Büyük Çukur Var") == "Sokakta Büyük Çukur Var"
