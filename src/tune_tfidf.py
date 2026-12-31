"""Try a few TF-IDF settings with cross-validation on the training set only."""
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from evaluate import load_sets
from train_tfidf import build_model

GRID = {
    # Küçük alpha: eğitime daha sıkı uyar. Büyük alpha: daha temkinli davranır.
    "logisticregression__alpha": [0.01, 0.1, 1.0],
    "featureunion__tfidfvectorizer-1__ngram_range": [(1, 1), (1, 2)],
}


def split_by_complaint(train, count: int = 5):
    """Yield row numbers to learn from and to be examined on. Only full real complaints are in the exam."""
    full = np.flatnonzero(train["source"].isin(["rule", "model"]))
    folds = StratifiedKFold(n_splits=count, shuffle=True, random_state=42)
    for _, held_out in folds.split(full, train["label"].iloc[full]):
        exam = full[held_out]
        # Sınavdaki şikayetin başlığı da eğitimden çıkmalı, yoksa model cevabı görmüş olur
        yield np.flatnonzero(~train["id"].isin(train["id"].iloc[exam])), exam


def main() -> None:
    train, _ = load_sets()   # Test setine burada bilerek dokunmuyoruz
    search = GridSearchCV(build_model(), GRID, scoring="f1_macro", cv=list(split_by_complaint(train)), n_jobs=4)
    search.fit(train["clean"], train["label"])
    for params, mean, std in zip(search.cv_results_["params"],
                                 search.cv_results_["mean_test_score"],
                                 search.cv_results_["std_test_score"]):
        print(f"{mean:.3f} +/- {std:.3f}  {params}")


if __name__ == "__main__":
    main()
