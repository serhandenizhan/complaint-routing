"""Label the training pool with transparent keyword rules (weak supervision)."""
import re
from pathlib import Path

import pandas as pd

from departments import DEPARTMENTS

ROOT = Path(__file__).resolve().parents[1]
TITLE_LENGTH = 110   # Setin ilk cümlesi başlıktır, konu çoğunlukla burada geçer
TITLE_WEIGHT = 3     # Başlıktaki ipucu, gövdedekinden üç kat değerli
MIN_SCORE = 3        # Bunun altında kanıt zayıf, etiket verme
MIN_MARGIN = 2       # İlk iki birim birbirine yakınsa etiket verme

RULES = {
    "T": [r"çöp", r"konteyner|konteynır", r"moloz", r"süpür", r"sokak\w* temiz|temizlik işleri|temizliğ", r"atık yağ|geri dönüşüm|sıfır atık", r"pislik|çevre kirliliği"],
    "F": [r"asfalt", r"kaldırım", r"çukur|göçük|çökme|çökük", r"bozuk yol|yol\w* bozuk|yol yapım|yol çalışma|yolumuz", r"sokak lamba|aydınlatma|sokak ışık", r"kar küreme|tuzlama|buzlan", r"rögar|mazgal|su birikinti", r"çamur|stabilize", r"kasis|tümsek", r"fen işleri"],
    "P": [r"park bahçe|park ve bahçe", r"oyun park|çocuk park|oyun grub", r"ağa[cç]\w*", r"yeşil alan|çim\b|çimler", r"park(ı|ın|ımız|ının|taki|ındaki|lar|ları|ların|ta)\b", r"spor alet|salıncak|kaydırak|bank\b|çardak", r"basketbol saha|futbol saha|halı saha|voleybol"],
    "V": [r"köpek|köpeğ", r"kedi\b|kediy|kedin", r"barına[kğ]", r"veteriner", r"kısırlaştır", r"ilaçlama|ilaçlan", r"sinek|sineğ|haşere|böce[kğ]", r"sokak hayvan"],
    "Z": [r"zabıta", r"gürültü|yüksek ses|son ses|müzik", r"seyyar|çığırtkan|hoparlör|megafon|hurdacı", r"işgal", r"pazarcı|pazar yeri|pazarın", r"inşaat\w* (çalışma saat|gürültü)|gece\w* inşaat", r"park eden|araç park|araba park|yanlış park", r"davulcu", r"market|esnaf|fahiş fiyat", r"düğün salon\w* ses"],
    "I": [r"\bimar", r"kentsel dönüşüm", r"kaçak yapı|kaçak kat|kaçak inşaat|izinsiz inşaat|izinsiz tadilat|ruhsatsız", r"\bruhsat|iskan", r"riskli yapı|riskli bina|çürük bina|metruk", r"\btapu", r"\bparsel"],
    "K": [r"havuz", r"kreş|anaokul|oyun evi|bakımevi", r"kütüphane", r"kurs", r"nikah|düğün saray|nişan", r"spor salon|spor merkez|spor tesis|spor kompleks|fitness", r"yaşam merkez|kültür merkez|lokal|sosyal tesis|kıraathane|kafe\b|cafe|restora|garson", r"yardım (baş|almı|yap|dest|kart)|sosyal yardım|yardımı|erzak|gıda yardım|kömür", r"kaplıca|hamam\b|müze", r"halk kart|üyeli[kğ]"],
    "M": [r"emlak vergi|çevre temizlik vergi", r"vergi", r"tahakkuk|tahsilat|vezne", r"online ödeme|ödeme (yap|sayfa|hata|zorluğ)", r"harç|harcı\b", r"beyanname", r"gecikme faiz|\bborç|\bborc"],
    "B": [r"otobüs", r"dolmuş|minibüs", r"\bego\b|\başti\b|metro\b|metrosu", r"şoför|şöför", r"su kesinti|sular\w* kes|su yok|suyumuz|su akmı|susuz", r"\baski\b|kanalizasyon|lağım", r"su basın|basıncı|kireç|içme su|çeşme\w* su", r"mezarlı[kğ]", r"su fatura|su sayac|abone"],
}
COMPILED = {code: [re.compile(p) for p in patterns] for code, patterns in RULES.items()}


def turkish_lower(text: str) -> str:
    # Python "I" harfini "i" yapar, Türkçede ise "ı" olmalı
    return text.replace("İ", "i").replace("I", "ı").lower()


def score_departments(text: str) -> dict[str, int]:
    text = turkish_lower(text)
    title = text[:TITLE_LENGTH]
    scores = {}
    for code, patterns in COMPILED.items():
        scores[code] = sum(
            TITLE_WEIGHT if p.search(title) else 1 if p.search(text) else 0
            for p in patterns)
    return scores


def label(text: str) -> str | None:
    """Return a department code, or None when the evidence is weak or mixed."""
    ranked = sorted(score_departments(text).items(), key=lambda kv: -kv[1])
    (best, top), (_, second) = ranked[:2]
    if top < MIN_SCORE or top - second < MIN_MARGIN:
        return None
    return best


def main() -> None:
    path = ROOT / "data/processed/train_pool.csv"
    pool = pd.read_csv(path)
    pool["rule_label"] = pool["text"].map(label).map(DEPARTMENTS)
    pool.to_csv(ROOT / "data/processed/train_labeled.csv", index=False)
    print(pool["rule_label"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
