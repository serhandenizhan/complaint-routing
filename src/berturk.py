"""BERTurk classifier with the same interface as a scikit-learn model."""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = "dbmdz/bert-base-turkish-cased"
MAX_LENGTH = 160   # Daha uzun şikayetlerin yalnızca başı okunur
BATCH_SIZE = 32


class BerturkModel:
    def __init__(self, network, tokenizer):
        self.network = network.eval()
        self.tokenizer = tokenizer
        self.classes_ = np.array([network.config.id2label[i] for i in range(network.config.num_labels)],
                                 dtype=object)

    @classmethod
    def load(cls, folder: Path) -> "BerturkModel":
        # Dosya küçük kalsın diye 16 bit saklanır, hesap 32 bit yapılır
        network = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32)
        return cls(network, AutoTokenizer.from_pretrained(folder))

    def save(self, folder: Path) -> None:
        self.network.half().save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        self.network.float()

    def predict_proba(self, texts) -> np.ndarray:
        texts = list(texts)
        parts = []
        with torch.no_grad():
            for start in range(0, len(texts), BATCH_SIZE):
                batch = self.tokenizer(texts[start:start + BATCH_SIZE], truncation=True,
                                       max_length=MAX_LENGTH, padding=True, return_tensors="pt")
                parts.append(self.network(**batch).logits.softmax(-1))
        return torch.cat(parts).numpy()
