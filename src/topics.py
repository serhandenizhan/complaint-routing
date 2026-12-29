"""Find messages that describe two problems for two different departments."""
import re

from departments import HUMAN_REVIEW

CONNECTORS = re.compile(r"\b(?:ayrıca|ayrica|üstelik|ustelik|bir de|bi de|bide|bu arada|hem de|hem)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"[.!?;\n]+")
SHORT_MESSAGE = 25   # Uzun şikayette her cümle ayrı sorun değildir, olayın hikâyesidir
MIN_WORDS = 2
SENTENCE_THRESHOLD = 0.80   # Bağlaç yoksa ikinci cümle çoğu zaman ilk sorunun sonucudur, daha güçlü kanıt iste


def split_message(text: str) -> list[str]:
    """Split at words such as "ayrıca" and, in short messages, also at the end of sentences."""
    pieces = [text]
    if len(text.split()) <= SHORT_MESSAGE:
        pieces = SENTENCE_END.split(text)
    pieces = [part.strip(" ,.") for piece in pieces for part in CONNECTORS.split(piece)]
    return [part for part in pieces if len(part.split()) >= MIN_WORDS]


def find_departments(text: str, router, threshold: float) -> list[str]:
    """Return the departments that the parts of the message point to with enough confidence."""
    pieces = split_message(text)
    if len(pieces) < 2:
        return []
    if not CONNECTORS.search(text):
        threshold = max(threshold, SENTENCE_THRESHOLD)
    found = []
    for row in router.model.predict_proba([router.clean(piece) for piece in pieces]):
        department = router.classes[row.argmax()]
        if row.max() >= threshold and department != HUMAN_REVIEW and department not in found:
            found.append(department)
    return found
