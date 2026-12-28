"""Try a few TF-IDF settings with cross-validation on the training set only."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from evaluate import load_sets
from train_tfidf import build_model

GRID = {
    # Küçük alpha: eğitime daha sıkı uyar. Büyük alpha: daha temkinli davranır.
    "logisticregression__alpha": [0.01, 0.1, 1.0],
    "featureunion__tfidfvectorizer-1__ngram_range": [(1, 1), (1, 2)],
}


def main() -> None:
    train, _ = load_sets()   # Test setine burada bilerek dokunmuyoruz
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(build_model(), GRID, scoring="f1_macro", cv=folds, n_jobs=4)
    search.fit(train["clean"], train["label"])
    for params, mean, std in zip(search.cv_results_["params"],
                                 search.cv_results_["mean_test_score"],
                                 search.cv_results_["std_test_score"]):
        print(f"{mean:.3f} +/- {std:.3f}  {params}")


if __name__ == "__main__":
    main()
