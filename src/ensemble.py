"""The routing model: the average of TF-IDF and BERTurk probabilities."""
import joblib
import numpy as np

from berturk import BerturkModel
from evaluate import ROOT

TFIDF_PATH = ROOT / "models/tfidf.joblib"
BERTURK_PATH = ROOT / "models/berturk"
SPELLING_PATH = ROOT / "models/spelling.joblib"


class EnsembleModel:
    def __init__(self, tfidf, berturk):
        # Ortalama almak için iki modelin birim sırası aynı olmalı
        if list(tfidf.classes_) != list(berturk.classes_):
            raise ValueError("The two models use different classes. Train both on the same data.")
        self.tfidf, self.berturk = tfidf, berturk
        self.classes_ = tfidf.classes_

    @classmethod
    def load(cls) -> "EnsembleModel":
        for path in (TFIDF_PATH, BERTURK_PATH, SPELLING_PATH):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. See 'Usage' in README.md.")
        return cls(joblib.load(TFIDF_PATH), BerturkModel.load(BERTURK_PATH))

    def predict_proba(self, texts) -> np.ndarray:
        # Biri kelimelere, diğeri anlama bakar. İkisi anlaşamazsa güven kendiliğinden düşer.
        return (self.tfidf.predict_proba(texts) + self.berturk.predict_proba(texts)) / 2
