"""Final exam: score the trained models on the test set and on the short demo sentences.

Run it only after every decision is final. No setting may be changed because of its output.
"""
import pandas as pd
from sklearn.metrics import f1_score

from departments import DEPARTMENTS, HUMAN_REVIEW
from evaluate import ROOT, count_decisions, department_guess, load_sets, score_departments, score_routing
from label_rules import label
from router import CONFIDENCE_THRESHOLD, Router


def main() -> None:
    _, test = load_sets()
    router = Router.load()
    ensemble = router.model
    cleaned = test["text"].map(router.clean)
    # Uygulamanın gerçek kararı: eşik ve iki sorun kontrolü birlikte
    rules = [DEPARTMENTS.get(label(text), HUMAN_REVIEW) for text in test["text"]]
    decisions = [router.route(text, explain=False).department for text in test["text"]]
    print("keyword rules", count_decisions(test["label"], rules))
    print("application", count_decisions(test["label"], decisions))

    models = {"TF-IDF": ensemble.tfidf, "BERTurk": ensemble.berturk, "Average": ensemble}
    names, by_department = list(DEPARTMENTS.values()), {}
    for name, model in models.items():
        probabilities = model.predict_proba(cleaned)
        print(name, score_departments(test["label"], probabilities, model.classes_),
              score_routing(test["label"], probabilities, model.classes_, CONFIDENCE_THRESHOLD))
        known = test["label"] != HUMAN_REVIEW
        guess = department_guess(probabilities, model.classes_)
        by_department[name] = f1_score(test["label"][known], guess[known], labels=names, average=None)
    print(pd.DataFrame(by_department, index=names).round(2).to_string())

    checked = test["label_source"].str.startswith("human")
    print("checked by a person", score_departments(test["label"][checked],
                                                   ensemble.predict_proba(cleaned[checked]), ensemble.classes_))

    demo = pd.read_csv(ROOT / "mock/demo_sentences.csv")
    for name, group in demo.groupby("set"):
        probabilities = ensemble.predict_proba(group["text"].map(router.clean))
        print(f"demo {name}", score_routing(group["label"], probabilities, ensemble.classes_,
                                            CONFIDENCE_THRESHOLD))


if __name__ == "__main__":
    main()
