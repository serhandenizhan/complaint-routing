"""Hide place names and map city-specific agencies to shared tokens."""
import re

from label_rules import turkish_lower

DISTRICTS = [
    # Ankara
    "akyurt", "altındağ", "ayaş", "bala", "beypazarı", "çamlıdere", "çankaya", "çubuk",
    "elmadağ", "etimesgut", "evren", "gölbaşı", "güdül", "haymana", "kahramankazan",
    "kalecik", "kazan", "keçiören", "kızılcahamam", "mamak", "nallıhan", "polatlı",
    "pursaklar", "sincan", "şereflikoçhisar", "yenimahalle",
    # İstanbul (demo burada da çalışsın diye)
    "adalar", "arnavutköy", "ataşehir", "avcılar", "bağcılar", "bahçelievler", "bakırköy",
    "başakşehir", "bayrampaşa", "beşiktaş", "beykoz", "beylikdüzü", "beyoğlu",
    "büyükçekmece", "çatalca", "çekmeköy", "esenler", "esenyurt", "eyüpsultan", "fatih",
    "gaziosmanpaşa", "güngören", "kadıköy", "kağıthane", "kartal", "küçükçekmece",
    "maltepe", "pendik", "sancaktepe", "sarıyer", "silivri", "sultanbeyli", "sultangazi",
    "şile", "şişli", "tuzla", "ümraniye", "üsküdar", "zeytinburnu",
    # Şehirler
    "ankara", "istanbul",
]
# Ek almış hâlleri de yakala: "Mamak'ta", "Mamakta", "Çankaya'nın"
SUFFIX = r"(?:['’]\w+|[dt][ae]n?|[ny]?[ıiuü]n)?"
DISTRICT_PATTERN = re.compile(rf"\b(?:{'|'.join(DISTRICTS)}){SUFFIX}\b")

# "Şehit Osman Avcı Mahallesi" gibi adlarda türü tut, özel adı sil
NEIGHBORHOOD_PATTERN = re.compile(r"\b(?:\w+ ){1,2}(mahallesi|mahallesinde|mah)\b")

AGENCIES = {
    re.compile(rf"\b(?:aski|iski|izsu){SUFFIX}\b"): "suidaresi",
    re.compile(rf"\b(?:ego|iett|eshot){SUFFIX}\b"): "ulaşımidaresi",
}


def clean_text(text: str) -> str:
    text = turkish_lower(text)
    text = NEIGHBORHOOD_PATTERN.sub(r"yeradı \1", text)
    text = DISTRICT_PATTERN.sub("yeradı", text)
    for pattern, token in AGENCIES.items():
        text = pattern.sub(token, text)
    return re.sub(r"\s+", " ", text).strip()
