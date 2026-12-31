"""Group similar complaints from the same place and time into one incident."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

from router import Router

# Cümlelerin anlamını karşılaştırmak için eğitilmiş Türkçe model
MODEL_NAME = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
WINDOW_HOURS = 24          # Bu süreden eski şikayetler yeni olaya katılmaz
MIN_REPORTERS = 5          # Olay demek için gereken farklı kişi sayısı
SIMILARITY_THRESHOLD = 0.36   # evaluate_incidents.py ile seçildi
DEPARTMENT_WEIGHT = 0.15   # Benzerliğin %15'i birim tahmininden, %85'i anlamdan gelir


@dataclass
class Incident:
    district: str
    neighborhood: str
    department: str
    reporters: int
    complaints: pd.DataFrame


class IncidentDetector:
    def __init__(self, router: Router):
        self.router = router
        self.encoder = SentenceTransformer(MODEL_NAME, device="cpu")

    def embed(self, texts: list[str]) -> np.ndarray:
        """Join sentence meaning and department probabilities into one vector per complaint."""
        meaning = self.encoder.encode(texts, normalize_embeddings=True)
        departments = self.router.model.predict_proba([self.router.clean(t) for t in texts])
        departments = departments / np.linalg.norm(departments, axis=1, keepdims=True)
        # Karekök: iki vektör çarpılınca ağırlıklar tam %85 ve %15 olur
        return np.hstack([np.sqrt(1 - DEPARTMENT_WEIGHT) * meaning,
                          np.sqrt(DEPARTMENT_WEIGHT) * departments])

    def similarity(self, texts: list[str]) -> np.ndarray:
        """Return one score per pair: how close are the meanings and the likely departments?"""
        vectors = self.embed(texts)
        return vectors @ vectors.T

    def group(self, texts: list[str]) -> np.ndarray:
        """Give the same number to complaints that describe the same problem."""
        if len(texts) < 2:
            return np.zeros(len(texts), dtype=int)
        distance = np.clip(1 - self.similarity(texts), 0, None)
        # "average": yeni şikayet, grubun tamamına ortalama ne kadar benziyor?
        return AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average",
            distance_threshold=1 - SIMILARITY_THRESHOLD,
        ).fit_predict(distance)

    def find(self, complaints: pd.DataFrame, now: pd.Timestamp) -> list[Incident]:
        """Expects the columns: created_at, district, neighborhood, reporter, text."""
        recent = complaints[complaints["created_at"].between(now - pd.Timedelta(hours=WINDOW_HOURS), now)]
        incidents = []
        for (district, neighborhood), local in recent.groupby(["district", "neighborhood"]):
            if local["reporter"].nunique() < MIN_REPORTERS:
                continue   # Yeterli kişi yoksa metinlere bakmaya gerek yok
            for _, group in local.groupby(self.group(local["text"].tolist())):
                # Aynı kişinin on mesajı bir kişi sayılır
                reporters = group["reporter"].nunique()
                if reporters >= MIN_REPORTERS:
                    incidents.append(Incident(district, neighborhood,
                                              self._department(group["text"]), reporters, group))
        return sorted(incidents, key=lambda i: -i.reporters)

    def _department(self, texts: pd.Series) -> str:
        # Tek tek oylamak yerine olasılıkları ortala, kararsız metinler sonucu az etkiler
        average = self.router.model.predict_proba([self.router.clean(t) for t in texts]).mean(axis=0)
        # "İnsan kontrolü" öndeyse sorun belediyenin değildir (örneğin elektrik kesintisi), birime atanmaz
        return self.router.classes[average.argmax()]
