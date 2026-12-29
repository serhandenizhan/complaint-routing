"""Route one complaint: pick a department, or send it to a person when unsure."""
import re
from dataclasses import dataclass

import joblib

from departments import HUMAN_REVIEW
from ensemble import SPELLING_PATH, EnsembleModel
from preprocess import clean_text
from topics import find_departments

CONFIDENCE_THRESHOLD = 0.60   # Altında kalan şikayete insan bakar
CANDIDATE_WORDS = 12           # Açıklama için iki modelle denenecek en fazla kelime


@dataclass
class RoutingResult:
    department: str                       # Gideceği yer (birim ya da insan kontrolü)
    confidence: float                     # Modelin en güçlü tahminine güveni
    ranking: list[tuple[str, float]]      # En olası üç sonuç
    topics: list[str]                     # Mesajda iki ayrı sorun varsa ilgili birimler
    key_words: list[str]                  # Kararı en çok destekleyen kelimeler


class Router:
    def __init__(self, model, spelling):
        self.model = model
        self.spelling = spelling
        self.classes = list(model.classes_)

    @classmethod
    def load(cls) -> "Router":
        return cls(EnsembleModel.load(), joblib.load(SPELLING_PATH))

    def clean(self, text: str) -> str:
        # Önce yazım düzelir, sonra yer adları gizlenir
        return clean_text(self.spelling.fix(text))

    def route(self, text: str, explain: bool = True) -> RoutingResult:
        cleaned = self.clean(text)
        probabilities = self.model.predict_proba([cleaned])[0]
        order = probabilities.argsort()[::-1]
        best = order[0]
        confidence = float(probabilities[best])
        sure = confidence >= CONFIDENCE_THRESHOLD
        # Belirsiz şikayetler ayrı bir sınıf: model "bu hiçbir birime ait değil" de diyebilir
        topics = find_departments(text, self, CONFIDENCE_THRESHOLD)
        two_problems = len(topics) > 1        # Tek birime gönderilirse öbür sorun kaybolur
        return RoutingResult(
            department=self.classes[best] if sure and not two_problems else HUMAN_REVIEW,
            confidence=confidence,
            ranking=[(self.classes[i], float(probabilities[i])) for i in order[:3]],
            topics=topics if two_problems else [],
            key_words=self._key_words(cleaned, best, confidence) if explain else [],
        )

    def _key_words(self, cleaned: str, best: int, confidence: float, limit: int = 4) -> list[str]:
        """Remove each word in turn; the ones that lower the confidence most matter most."""
        words = [w for w in dict.fromkeys(re.findall(r"\w{2,}", cleaned)) if w != "yeradı"]
        if not words:
            return []
        without = {w: re.sub(rf"\b{re.escape(w)}\b", " ", cleaned) for w in words}
        if len(words) > CANDIDATE_WORDS:
            # Uzun metinde BERTurk'ü her kelime için çalıştırmak saniyeler sürer.
            # Hızlı TF-IDF önce aday kelimeleri seçer, son sözü iki model birlikte söyler.
            fast = self.model.tfidf.predict_proba([without[w] for w in words])[:, best]
            words = [words[i] for i in fast.argsort()[:CANDIDATE_WORDS]]
        drops = confidence - self.model.predict_proba([without[w] for w in words])[:, best]
        ranked = sorted(zip(drops, words), reverse=True)
        return [word for drop, word in ranked[:limit] if drop > 0.01]
