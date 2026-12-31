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
# Günlük anlamı da olan adlar: "kazan dairesi", "demir çubuk", "kartal kondu"
EVERYDAY_WORDS = {"adalar", "bala", "çubuk", "evren", "fatih", "kartal", "kazan", "tuzla", "şile"}
TO_PLAIN = str.maketrans("çğıöşü", "cgiosu")


def any_of(names) -> str:
    # Türkçe harfsiz yazımı da ekle: "kadikoy". "sisli" ve "sile" başka anlama gelir, onlar hariç
    plain = {name.translate(TO_PLAIN) for name in names} - {"sisli", "sile"}
    return "|".join(sorted(set(names) | plain))


# Ek almış hâlleri de yakala: "Mamak'ta", "Mamakta", "Mamaktaki", "Pendike", "Çankaya'nın"
SUFFIX = r"(?:['’]\w+|(?:[ıiuü]?n)?[dt][ae](?:n|ki\w*)?|[ny]?[ıiuü]n|y?[ae])?"
DISTRICT_PATTERN = re.compile(rf"\b(?:{any_of(set(DISTRICTS) - EVERYDAY_WORDS)}){SUFFIX}\b")
# Günlük anlamı olan ad ancak yanındaki ipucu yer adı olduğunu gösteriyorsa gizlenir
EVERYDAY_PATTERN = re.compile(
    rf"\b(?:{any_of(EVERYDAY_WORDS)})(?:['’]\w+|(?= (?:belediye|ilçe)))"
    rf"|(?<=\byeradı )(?:{any_of(EVERYDAY_WORDS)})\b")

# "Çiçek Mahallesi" içinde türü tut, adı sil. Tek kelime: ikincisi çoğu zaman şikayetin kendisi
NEIGHBORHOOD_PATTERN = re.compile(r"\b\w+ (mahallesi\w*|mah)\b")

AGENCIES = {
    re.compile(rf"\b(?:aski|iski|izsu){SUFFIX}\b"): "suidaresi",
    re.compile(rf"\b(?:ego|iett|eshot){SUFFIX}\b"): "ulaşımidaresi",
}


def clean_text(text: str) -> str:
    text = turkish_lower(text)
    text = NEIGHBORHOOD_PATTERN.sub(r"yeradı \1", text)
    text = DISTRICT_PATTERN.sub("yeradı", text)
    text = EVERYDAY_PATTERN.sub("yeradı", text)
    for pattern, token in AGENCIES.items():
        text = pattern.sub(token, text)
    return re.sub(r"\s+", " ", text).strip()
