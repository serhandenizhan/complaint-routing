# Complaint Routing

Prototype that routes citizen complaints to the responsible municipal department.

## Status

The prototype is feature complete: routing, incident detection and an analysis dashboard.

## Data

- Source: `erenfazlioglu/sikayetler` on Hugging Face, 3,336 Turkish complaints about Ankara municipalities. The dataset page states no license and the texts contain personal details, so `data/` must not be redistributed.
- The original labels are not used as targets. They describe topics, not departments, and some identical texts carry different labels.
- `labels/` holds department decisions by row id, without texts. `mock/` holds hand-written sentences.
- `src/build_datasets.py` combines them into `data/processed/train.csv` and `test.csv`.

Training set, 5,419 rows (`source` column):

| Source | Rows | Origin |
|---|---|---|
| `rule` | 1,785 | Real complaints labeled by keyword rules. Labels in `labels/corrections.csv` were fixed or removed after a manual check. |
| `model` | 769 | Real complaints the rules could not label. For departments, Claude and Gemini read them separately and only matching answers were kept. The 240 unclear complaints were labeled by Claude alone. |
| `title` | 2,554 | The first words of the same real complaints, so the model also learns short text. |
| `mock_*` | 311 | Hand-written sentences for rare departments and everyday wording. |

Test set: 314 real complaints, 293 with a department and 21 unclear. `label_source` shows who decided each label: 86 `human`, 7 `human_corrected`, 1 `human_unsure`, 220 `claude` (not reviewed by a person). No test complaint is in the training set, and no mock sentence is in the test set.

### Label agreement

- First round: a person labeled 50 test complaints without seeing the suggestions; 40 matched (Cohen's kappa 0.77).
- Claude and Gemini labeled the same 868 complaints separately: 87.9% agreement, kappa 0.86. Agreement between two models does not prove that a label is correct.
- Second round: a person judged 30 test complaints without seeing the answers. Of the 14 where the models agreed, the person agreed on 11. Three decisions were changed later, after the reasons were discussed; the reported figure is the blind one.

## Model

The router averages the probabilities of two models trained on the same data:

- TF-IDF with logistic regression looks at words and letter groups.
- BERTurk (`dbmdz/bert-base-turkish-cased`), fine-tuned for 3 epochs, looks at the meaning of the sentence.

When they disagree, the average confidence drops. A complaint goes to a person when the confidence is below 0.60 or when the model chooses the tenth class, "İnsan kontrolü" (unclear complaints).

### Model choice

The model and the threshold were chosen with 3-fold cross-validation on the training data, before the test set was opened. Validation labels come mostly from rules and models, so these figures are for comparison only. The 62 `mock_hard` sentences were added after this comparison.

| Model | Validation macro F1 |
|---|---|
| TF-IDF | 0.930 |
| BERTurk | 0.936 |
| Average of both | 0.948 |

### Test results

Same 293 complaints and same labels for every row. The previous version was TF-IDF trained on 1,891 rows with a 0.50 threshold.

| Model | Accuracy | Macro F1 | Routed automatically | Correct when routed |
|---|---|---|---|---|
| Previous version | 0.884 | 0.871 | 74.7% | 95.9% |
| TF-IDF, new data | 0.901 | 0.894 | 77.1% | 96.5% |
| BERTurk, new data | 0.904 | 0.905 | 93.2% | 93.8% |
| Average of both (used) | 0.932 | 0.931 | 84.6% | 97.2% |

The 95% bootstrap interval is 0.897 to 0.958 for the macro F1 and 0.024 to 0.098 for the gain over the previous version. On the earlier test labels the previous version scored 0.860.

| Department | Previous F1 | New F1 |
|---|---|---|
| Temizlik İşleri | 0.89 | 0.93 |
| Fen İşleri | 0.89 | 0.94 |
| Park ve Bahçeler | 0.75 | 0.85 |
| Veteriner İşleri | 0.95 | 0.99 |
| Zabıta | 0.85 | 0.88 |
| İmar ve Şehircilik | 0.77 | 0.97 |
| Kültür ve Sosyal İşler | 0.88 | 0.95 |
| Mali Hizmetler | 0.92 | 0.94 |
| Büyükşehir'e aktar | 0.94 | 0.93 |

Limits:

- On the 84 human-checked complaints with a department, macro F1 rose from 0.810 to 0.858. These include the hardest cases, but the lower score also shows that the overall figure may be optimistic.
- 6 of the 21 unclear test complaints were still sent to a department.
- This test set has been used in two rounds. The second round changed nothing after seeing the results.

### Short sentences

`mock/demo_sentences.csv` has 160 short everyday sentences that are not in the training data. They were written by Claude and are reported separately from the test set. Set A was used while improving the data, set B was opened once at the end. In set B, 60 of 72 complaints were routed, all correctly, 12 went to a person, and 1 of 8 unclear sentences was sent to a department.

## Architecture

`app.py` (screen) -> `src/router.py` (threshold and key words) -> `src/preprocess.py` (hides place names) -> `src/ensemble.py` (average) -> TF-IDF and `src/berturk.py`.

Key words are found by removing each word in turn and measuring the drop in confidence. In long complaints, TF-IDF first picks 12 candidate words to keep the answer fast.

## Incident detection

`src/incidents.py` opens one incident when at least 5 different people in the same neighborhood report the same problem within 24 hours. Every complaint is still routed on its own.

Similarity is 85% sentence meaning (`emrecan/bert-base-turkish-cased-mean-nli-stsb-tr`, Apache-2.0) and 15% department probabilities. Complaints are grouped with average-linkage clustering.

The threshold is the one that finds the most incidents while keeping false alarms at or below 5%. It was chosen on eight mock topics and then checked on six other topics (`src/evaluate_incidents.py`):

| Topics | Incidents found | False alarms |
|---|---|---|
| Used to choose the threshold (8) | 100% | 5% |
| Other topics (6) | 96% | 0% |

The threshold was selected again after the model change and stayed at 0.36. An earlier version chose the threshold on four topics and found 75% on four others; those topics are now part of the selection set.

These figures come from short mock complaints mixed with real ones, because the real dataset has no dates or neighborhoods. They do not measure real-world performance.

## Dashboard

The archive view uses `data/summary.csv`, which holds only counts per district and department. It is produced by `src/build_summary.py` from model predictions, so it includes model errors and many rows the model was trained on.

## Usage

Requires Python 3.11 or later.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first visit to the incidents tab downloads the sentence model. After that the application works offline.

Run the tests with `python -m pytest`.

To rebuild the data and retrain the models:

```
python src/split_data.py
python src/label_rules.py
python src/build_datasets.py
python src/train_tfidf.py
python src/train_berturk.py      # about 20 minutes on a 4-core CPU
python src/evaluate_test.py
python src/build_summary.py
```

`python src/compare_models.py` repeats the cross-validation comparison (about 40 minutes).
