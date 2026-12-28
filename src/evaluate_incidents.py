"""Choose the similarity threshold on some topics and check it on unseen ones."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from departments import HUMAN_REVIEW
from evaluate import ROOT
from incidents import MIN_REPORTERS, IncidentDetector
from mock_stream import CALIBRATION, CHECK, TOPICS
from router import Router

THRESHOLDS = [0.32, 0.34, 0.36, 0.38, 0.40, 0.42]
ROUNDS = 8
MAX_FALSE_ALARM = 0.05   # Kabul ettiğimiz en yüksek yanlış alarm oranı


def background(rng, real: pd.DataFrame, topics: list[str]) -> list[str]:
    """Unrelated complaints: at most two per mock topic and one real one per department."""
    mock = [t for name in topics for t in rng.choice(TOPICS[name], 2, replace=False)]
    seed = int(rng.integers(1_000_000))
    return mock + real.groupby("label")["text"].sample(1, random_state=seed).sample(
        4, random_state=seed).tolist()


def evaluate(detector: IncidentDetector, real: pd.DataFrame, topics: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    with_incident, without_incident = [], []
    for topic in topics:
        others = [t for t in topics if t != topic]
        for _ in range(ROUNDS):
            noise = background(rng, real, list(rng.choice(others, 3, replace=False)))
            with_incident.append(1 - detector.similarity(TOPICS[topic] + noise))
            without_incident.append(1 - detector.similarity(noise))

    rows = []
    for threshold in THRESHOLDS:
        def sizes(distance):
            return AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average",
                distance_threshold=1 - threshold).fit_predict(np.clip(distance, 0, None))
        found, strangers = 0, 0
        for distance in with_incident:
            groups = sizes(distance)
            main_group = np.bincount(groups[:6]).argmax()   # İlk 6 metin gerçek olay
            if (groups[:6] == main_group).sum() >= MIN_REPORTERS:
                found += 1
                strangers += (groups[6:] == main_group).sum()
        alarms = sum(np.bincount(sizes(d)).max() >= MIN_REPORTERS for d in without_incident)
        rows.append({"threshold": threshold, "found": found / len(with_incident),
                     "unrelated_per_incident": strangers / max(found, 1),
                     "false_alarm": alarms / len(without_incident)})
    return pd.DataFrame(rows).round(2)


def main() -> None:
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    real = train[train["source"].isin(["rule", "model"]) & (train["label"] != HUMAN_REVIEW)].copy()
    # Gerçek metinler uzun; vatandaşın formda yazacağı uzunluğa yaklaştır
    real["text"] = real["text"].str.split().str[2:32].str.join(" ")
    detector = IncidentDetector(Router.load())
    calibration = evaluate(detector, real, CALIBRATION)
    print("calibration", calibration.to_string(index=False), sep="\n")
    # Kural baştan belli: yanlış alarm sınırını aşmayanlar içinde en çok olayı bulan
    allowed = calibration[calibration["false_alarm"] <= MAX_FALSE_ALARM]
    chosen = allowed.sort_values(["found", "threshold"], ascending=[False, True]).iloc[0]
    print(f"chosen threshold: {chosen['threshold']}")
    check = evaluate(detector, real, CHECK)
    print("check", check[check["threshold"] == chosen["threshold"]].to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
