"""Final exam: score the trained models on the test set and on the short demo sentences.

Run it only after every decision is final. No setting may be changed because of its output.
"""
import pandas as pd
from sklearn.metrics import f1_score

from departments import DEPARTMENTS, HUMAN_REVIEW
from ensemble import EnsembleModel
from evaluate import ROOT, department_guess, load_sets, score_departments, score_routing
from preprocess import clean_text
from router import CONFIDENCE_THRESHOLD


def main() -> None:
    _, test = load_sets()
    ensemble = EnsembleModel.load()
    models = {"TF-IDF": ensemble.tfidf, "BERTurk": ensemble.berturk, "Average": ensemble}
    names, by_department = list(DEPARTMENTS.values()), {}
    for name, model in models.items():
        probabilities = model.predict_proba(test["clean"])
        print(name, score_departments(test["label"], probabilities, model.classes_),
              score_routing(test["label"], probabilities, model.classes_, CONFIDENCE_THRESHOLD))
        known = test["label"] != HUMAN_REVIEW
        guess = department_guess(probabilities, model.classes_)
        by_department[name] = f1_score(test["label"][known], guess[known], labels=names, average=None)
    print(pd.DataFrame(by_department, index=names).round(2).to_string())

    demo = pd.read_csv(ROOT / "mock/demo_sentences.csv")
    for name, group in demo.groupby("set"):
        probabilities = ensemble.predict_proba(group["text"].map(clean_text))
        print(f"demo {name}", score_routing(group["label"], probabilities, ensemble.classes_,
                                            CONFIDENCE_THRESHOLD))


if __name__ == "__main__":
    main()
