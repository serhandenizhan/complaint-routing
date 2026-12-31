"""Shared data loading and scoring, so every model takes the same exam."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from departments import HUMAN_REVIEW
from preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]


def load_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    train["clean"] = train["text"].map(clean_text)
    test["clean"] = test["text"].map(clean_text)
    return train, test


def department_guess(probabilities: np.ndarray, classes) -> np.ndarray:
    """Return the most likely of the nine departments, ignoring the human review class."""
    classes = np.array(classes, dtype=object)
    columns = np.flatnonzero(classes != HUMAN_REVIEW)
    return classes[columns][probabilities[:, columns].argmax(axis=1)]


def score_departments(labels, probabilities, classes) -> dict:
    """How often is the department right? Complaints without a department are left out."""
    labels = np.array(labels, dtype=object)
    known = labels != HUMAN_REVIEW
    guess = department_guess(probabilities, classes)[known]
    return {"accuracy": round(accuracy_score(labels[known], guess), 3),
            "macro_f1": round(f1_score(labels[known], guess, average="macro"), 3)}


def score_routing(labels, probabilities, classes, threshold: float) -> dict:
    """Decide by the threshold only, to compare models. The application also checks for two problems."""
    labels = np.array(labels, dtype=object)
    prediction = np.array(classes, dtype=object)[probabilities.argmax(axis=1)]
    routed = (probabilities.max(axis=1) >= threshold) & (prediction != HUMAN_REVIEW)
    known = labels != HUMAN_REVIEW
    correct = prediction == labels
    return {"routed": round(float(routed[known].mean()), 3),
            "correct_when_routed": round(float(correct[known & routed].mean()), 3),
            "wrong": int((routed & ~correct).sum()),
            "unclear_stopped": f"{(~routed & ~known).sum()}/{(~known).sum()}"}


def count_decisions(labels, decisions) -> dict:
    """Count the decisions for the complaints that have a department."""
    labels, decisions = np.array(labels, dtype=object), np.array(decisions, dtype=object)
    known = labels != HUMAN_REVIEW
    right, person = decisions == labels, decisions == HUMAN_REVIEW
    return {"correct": int((known & right).sum()), "wrong": int((known & ~right & ~person).sum()),
            "person": int((known & person).sum()), "unclear_routed": int((~known & ~person).sum())}
