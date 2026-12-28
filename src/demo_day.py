"""Fill the database with one invented day in Istanbul for the live demo."""
import pandas as pd

from mock_stream import TOPICS

# (ilçe, mahalle, konu, kaç farklı kişi)
SCENARIO = [
    ("Kadıköy", "Moda", "su_kesintisi", 6),       # Gerçek olay: 6 kişi, aynı sorun
    ("Beşiktaş", "Levent", "köpek", 1),           # Tek kişi 6 kez yazıyor: olay değil
    ("Şişli", "Bomonti", "bar_gürültü", 3),       # 3 kişi: henüz olay değil
]
# Birbiriyle ilgisiz tekil şikayetler
SINGLES = [
    ("Kadıköy", "Moda", "sokak_lambası"), ("Kadıköy", "Fenerbahçe", "su_kesintisi"),
    ("Üsküdar", "Kuzguncuk", "çöp"), ("Üsküdar", "Çengelköy", "çukur"),
    ("Beşiktaş", "Bebek", "çöp"), ("Şişli", "Bomonti", "sinek"),
    ("Kartal", "Yakacık", "çukur"), ("Kartal", "Soğanlık", "sel"),
]


def load_demo_day(store, router, now: pd.Timestamp) -> int:
    rows = []
    for district, neighborhood, topic, people in SCENARIO:
        texts = TOPICS[topic][:max(people, 6 if people == 1 else people)]
        for i, text in enumerate(texts):
            reporter = f"{neighborhood}-{i % people + 1}"
            rows.append((district, neighborhood, reporter, text))
    for i, (district, neighborhood, topic) in enumerate(SINGLES):
        rows.append((district, neighborhood, f"tekil-{i + 1}", TOPICS[topic][0]))

    for i, (district, neighborhood, reporter, text) in enumerate(rows):
        result = router.route(text)
        store.add(created_at=now - pd.Timedelta(minutes=25 * (i + 1)), district=district,
                  neighborhood=neighborhood, reporter=reporter, text=text,
                  department=result.department, confidence=result.confidence)
    return len(rows)
