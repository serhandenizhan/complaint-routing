# Complaint Routing

A prototype that reads a citizen's complaint in Turkish and routes it to the right municipal department. When it is not sure, it leaves the decision to a person. It also groups similar complaints from the same neighborhood into one incident.

## How it works

1. `src/spelling.py` restores Turkish letters and fixes common typos: "copler alinmio" becomes "çöpler alınmıyor".
2. `src/preprocess.py` hides district and neighborhood names, so the decision does not depend on the place.
3. `src/ensemble.py` averages two models: TF-IDF with logistic regression (words) and a fine-tuned BERTurk (meaning).
4. `src/router.py` picks one of nine departments. The complaint goes to a person if the confidence is below 0.60 or the message is unclear. It also shows the words that affected the decision most.
5. `src/topics.py` finds messages with two problems for different departments. These also go to a person.
6. `src/incidents.py` opens an incident when at least 5 people in one neighborhood report a similar problem within 24 hours. If the group is unclear or outside the municipality's work, the incident is marked for a person.

`app.py` is the Streamlit screen, with tabs for routing, incidents and analysis. Everything runs locally.

## Usage

Requires Python 3.11 or later.

The data and model files are not shared, because the complaints contain personal details and the model files are large. A fresh clone therefore cannot route complaints or show the analysis tab, but the application can be shown in a live demo. With the `data/` and `models/` folders in the project root, it runs like this:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application downloads a sentence model for incident detection when the first complaint is saved. After that it works offline.

Run the tests with `python -m pytest`. Tests that need `data/` or `models/` are skipped in a fresh clone.

## Data

The source is `erenfazlioglu/sikayetler` on Hugging Face: 3,336 complaints about Ankara municipalities. The dataset states no license, so the texts must not be redistributed.

The training set has 6,112 rows: 2,554 real complaints, their titles, and 1,004 synthetic sentences. Labels come from keyword rules and from Claude and Gemini. The test set has 314 other real complaints and no synthetic sentences.

To retrain, run these scripts from `src/` in this order: `split_data.py`, `label_rules.py`, `build_datasets.py`, `train_tfidf.py`, `train_berturk.py`, `build_summary.py`. The place-name rule was improved after training, so retraining gives different weights from the ones used here.

## Results

On the 293 test complaints that have a department:

| | Correct | Wrong department | Left to a person |
|---|---|---|---|
| Keyword rules only | 210 | 9 | 74 |
| This version | 244 | 7 | 42 |

Macro F1 is 0.922. `src/evaluate_test.py` prints these results and the test scores below.

## Limits

- 220 of the 314 test labels were not checked by a person. On the 84 checked complaints with a department, macro F1 is 0.859.
- 7 of the 21 unclear test complaints were still sent to a department.
- Figurative wording can mislead the model: "cadde yüzme havuzu gibi oldu" (the street turned into a swimming pool) goes to the culture department.
- All real complaints are from Ankara.
- Incident detection was measured only on synthetic complaints.
