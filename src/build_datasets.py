"""Build train.csv and test.csv from the texts, the label files and the mock sentences.

The label files hold only ids and labels. The complaint texts stay in data/.
"""
import re

import pandas as pd

from departments import HUMAN_REVIEW
from evaluate import ROOT

PROCESSED = ROOT / "data/processed"
MUNICIPALITY = re.compile(r"^(?:Ankara )?\S+ Beled\w*(?:['’]\w+)? ?")
TITLE_WORDS = 9


def short_title(text: str) -> str:
    """Return the first words of a complaint, without the municipality name."""
    return " ".join(MUNICIPALITY.sub("", " ".join(text.split())).split()[:TITLE_WORDS])


def real_rows() -> pd.DataFrame:
    pool = pd.read_csv(PROCESSED / "train_labeled.csv").set_index("id")
    models = pd.read_csv(ROOT / "labels/model_labels.csv").set_index("id")

    # Kuralların emin olmadığı kayıtları Claude ve Gemini okudu; uyuşmadıkları dışarıda kalır.
    # Belediyeye ait olmayan ya da belirsiz kayıtları yalnızca Claude okudu (gemini boş).
    agreed = models[(models["claude"] == models["gemini"]) | models["gemini"].isna()]
    pool["label"] = pool["rule_label"].fillna(agreed["claude"])
    pool["source"] = pool["rule_label"].notna().map({True: "rule", False: "model"})

    # Kuralların yanlış etiketlediği kayıtlar: yeni etiket boşsa kayıt eğitimden çıkar
    corrections = pd.read_csv(ROOT / "labels/corrections.csv").set_index("id")["label"]
    pool.loc[corrections.index, "label"] = corrections
    return pool.dropna(subset=["label"]).reset_index()[["id", "text", "label", "source"]]


def build_train() -> pd.DataFrame:
    real = real_rows()
    # Setin şikayetleri uzun. Başlıkları ayrı satır yaparak modele kısa metin de öğretiyoruz.
    titles = real.assign(text=real["text"].map(short_title), source="title")
    mock = pd.read_csv(ROOT / "mock/training_sentences.csv")
    mock["source"] = "mock_" + mock["group"]
    train = pd.concat([real, titles, mock[["text", "label", "source"]]], ignore_index=True)
    return train.astype({"id": "Int64"})


def build_test() -> pd.DataFrame:
    texts = pd.read_csv(PROCESSED / "test_candidates.csv")[["id", "text"]]
    return pd.read_csv(ROOT / "labels/test_labels.csv").merge(texts, on="id", validate="one_to_one")


def main() -> None:
    train, test = build_train(), build_test()
    train.to_csv(PROCESSED / "train.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)
    print(train.groupby(["label", "source"]).size().unstack(fill_value=0).to_string())
    print(f"train={len(train)} test={len(test)} unclear_in_test={(test['label'] == HUMAN_REVIEW).sum()}")


if __name__ == "__main__":
    main()
