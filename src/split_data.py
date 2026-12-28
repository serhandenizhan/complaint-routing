"""Clean the raw complaints and split them into a test set and a training pool."""
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# Her orijinal etiketten teste kaç kayıt alınacağı (toplam 300).
# Karışık etiketlerden daha çok alıyoruz ki az görülen birimler de teste girsin.
TEST_QUOTA = {
    "Belediye Hizmetleri": 110, "Altyapı ve İmar": 60, "Çevre ve Temizlik": 35,
    "Ulaşım ve Trafik": 35, "Sokak Hayvanları Tehditi": 30, "Sosyal Yardımlar": 12,
    "ASKİ": 8, "Sağlık ve Hijyen": 5, "Planlama ve Kentsel Gelişim": 3, "Diğer": 2,
}

# İmar ve Mali Hizmetler rastgele seçimde çok az çıktı (6 ve 12 kayıt).
# Bu yüzden 15 gerçek kaydı elle seçip teste ekledik.
EXTRA_TEST_IDS = [203, 513, 790, 848, 1084, 1580, 2176, 2501, 2658,
                  248, 579, 1119, 2376, 2799, 2978]

# Açık kalan kişisel bilgileri maskeleyen desenler
PII_PATTERNS = {
    r"\S+@\S+\.\w+": "[EPOSTA]",
    r"\b0?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}\b": "[TELEFON]",
    r"\b[1-9]\d{10}\b": "[KIMLIK_NO]",
    r"\b\d{2} ?[A-Z]{1,3} ?\d{2,4}\b": "[PLAKA]",
}


def mask_personal_info(text: str) -> str:
    for pattern, token in PII_PATTERNS.items():
        text = re.sub(pattern, token, text)
    return text


def normalize(text: str) -> str:
    # Birebir tekrarları yakalamak için noktalama ve harf farkını yok say
    return re.sub(r"\W+", " ", text.lower()).strip()


def main() -> None:
    df = pd.read_csv(ROOT / "data/raw/sikayetler_raw.csv").rename(
        columns={"i": "id", "label": "source_label"})
    df["source_label"] = df["source_label"].replace({"ASKI": "ASKİ"})
    df = df[~df["text"].map(normalize).duplicated()].copy()
    df["text"] = df["text"].map(mask_personal_info)

    test = pd.concat([
        group.sample(min(TEST_QUOTA[label], len(group)), random_state=SEED)
        for label, group in df.groupby("source_label")
    ]).sample(frac=1, random_state=SEED)
    extra = df.set_index("id", drop=False).loc[EXTRA_TEST_IDS]
    test = pd.concat([test, extra], ignore_index=True)
    pool = df[~df["id"].isin(test["id"])]

    # Teste çok benzeyen kayıtları eğitimden çıkar, yoksa model cevabı görmüş olur
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    pool_vectors = vectorizer.fit_transform(pool["text"])
    similarity = pool_vectors @ vectorizer.transform(test["text"]).T
    too_close = similarity.max(axis=1).toarray().ravel() > 0.7
    pool = pool[~too_close]

    out = ROOT / "data/processed"
    test.to_csv(out / "test_candidates.csv", index=False)
    pool.to_csv(out / "train_pool.csv", index=False)
    print(f"test={len(test)} pool={len(pool)} removed_near_duplicates={too_close.sum()}")


if __name__ == "__main__":
    main()
