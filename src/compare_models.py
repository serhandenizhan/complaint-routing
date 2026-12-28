"""Choose the model with cross-validation on the training data. The test set is not used."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from evaluate import load_sets, score_departments, score_routing
from train_berturk import train_berturk
from train_tfidf import build_model

FOLDS = 3
THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main() -> None:
    train, _ = load_sets()
    full = train[train["source"].isin(["rule", "model"])].reset_index(drop=True)
    labels, tfidf, berturk = [], [], []
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=0)
    for _, held_out in folds.split(full, full["label"]):
        exam = full.iloc[held_out]
        # Sınavdaki şikayetin başlığı da eğitimden çıkmalı, yoksa model cevabı görmüş olur
        lesson = train[~train["id"].isin(exam["id"])]
        classic = build_model().fit(lesson["clean"], lesson["label"])
        neural = train_berturk(lesson["clean"], lesson["label"])
        labels.append(exam["label"].to_numpy())
        tfidf.append(classic.predict_proba(exam["clean"]))
        berturk.append(neural.predict_proba(exam["clean"]))

    labels, tfidf, berturk = np.concatenate(labels), np.vstack(tfidf), np.vstack(berturk)
    for name, probabilities in {"TF-IDF": tfidf, "BERTurk": berturk,
                                "Average": (tfidf + berturk) / 2}.items():
        print(name, score_departments(labels, probabilities, classic.classes_))
        for threshold in THRESHOLDS:
            print("  ", threshold, score_routing(labels, probabilities, classic.classes_, threshold))


if __name__ == "__main__":
    main()
