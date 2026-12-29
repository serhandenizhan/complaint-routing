"""Train the TF-IDF half of the routing model and collect the known spellings."""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoTokenizer

from berturk import BASE_MODEL
from ensemble import SPELLING_PATH, TFIDF_PATH
from evaluate import load_sets
from spelling import SpellingFixer


def build_model():
    features = make_union(
        # Kelime ve ikili kelimeler: "su", "su kesintisi"
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        # Harf parçaları: Türkçe ekleri ve yazım hatalarını yakalar
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
    )
    # balanced: az örnekli birimler köpek şikayetlerinin altında ezilmesin
    return make_pipeline(features, LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000))


def main() -> None:
    train, _ = load_sets()
    TFIDF_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(build_model().fit(train["clean"], train["label"]), TFIDF_PATH)
    joblib.dump(SpellingFixer(train["text"], AutoTokenizer.from_pretrained(BASE_MODEL)), SPELLING_PATH)
    print(f"saved {TFIDF_PATH} and {SPELLING_PATH}")


if __name__ == "__main__":
    main()
