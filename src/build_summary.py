"""Count the real complaints by district and department for the dashboard.

Only counts are saved. Complaint texts never reach the dashboard.
"""
import re

import pandas as pd

from evaluate import ROOT
from preprocess import DISTRICTS
from router import Router
from label_rules import turkish_lower

ANKARA = DISTRICTS[:DISTRICTS.index("yenimahalle") + 1]
DISTRICT = re.compile(rf"\b({'|'.join(ANKARA)})")


def find_district(text: str) -> str:
    # Setin metinleri belediye adıyla başladığı için ilk geçen ilçe yeterli
    match = DISTRICT.search(turkish_lower(text))
    if not match:
        return "Bilinmiyor"
    name = "kahramankazan" if match[1] == "kazan" else match[1]
    return name[0].replace("i", "İ").upper() + name[1:]


def main() -> None:
    processed = ROOT / "data/processed"
    complaints = pd.concat([pd.read_csv(processed / "train_pool.csv"),
                            pd.read_csv(processed / "test_candidates.csv")])
    router = Router.load()
    complaints["district"] = complaints["text"].map(find_district)
    complaints["department"] = [router.route(t, explain=False).department for t in complaints["text"]]
    summary = complaints.groupby(["district", "department"]).size().rename("count").reset_index()
    summary.to_csv(ROOT / "data/summary.csv", index=False)
    print(summary.pivot_table(index="district", columns="department", values="count", fill_value=0,
                              aggfunc="sum", margins=True).to_string())


if __name__ == "__main__":
    main()
