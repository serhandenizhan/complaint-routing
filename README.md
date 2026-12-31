# Complaint Routing

Prototype that routes citizen complaints to the responsible municipal department.

## Status

The prototype is feature complete: routing, incident detection and an analysis dashboard.

## Data

- Source: `erenfazlioglu/sikayetler` on Hugging Face, 3,336 Turkish complaints about Ankara municipalities. The dataset page states no license and the texts contain personal details, so `data/` must not be redistributed.
- The original labels are not used as targets. They describe topics, not departments, and some identical texts carry different labels.
- `labels/` holds department decisions by row id, without texts. `mock/` holds synthetic sentences.
- `src/build_datasets.py` combines them into `data/processed/train.csv` and `test.csv`.

Training set, 6,112 rows (`source` column):

| Source | Rows | Origin |
|---|---|---|
| `rule` | 1,785 | Real complaints labeled by keyword rules. Labels in `labels/corrections.csv` were fixed or removed after a manual check. |
| `model` | 769 | Real complaints the rules could not label. For departments, Claude and Gemini read them separately and only matching answers were kept. The 240 unclear complaints were labeled by Claude alone. |
| `title` | 2,554 | The first words of the same real complaints, so the model also learns short text. |
| `mock_*` | 1,004 | Synthetic sentences for rare departments and everyday wording. See "Synthetic sentences". |

Test set: 314 real complaints, 293 with a department and 21 unclear. `label_source` shows who decided each label: 86 `human`, 7 `human_corrected`, 1 `human_unsure`, 220 `claude` (not reviewed by a person). No test complaint is in the training set, and no mock sentence is in the test set.

### Label agreement

- First round: a person labeled 50 test complaints without seeing the suggestions; 40 matched (Cohen's kappa 0.77).
- Claude and Gemini labeled the same 868 complaints separately: 87.9% agreement, kappa 0.86. Agreement between two models does not prove that a label is correct.
- Second round: a person judged 30 test complaints without seeing the answers. Of the 14 where the models agreed, the person agreed on 11. Three decisions were changed later, after the reasons were discussed; the reported figure is the blind one.

### Synthetic sentences

- 394 rows from the earlier versions, written by Claude.
- `mock_daily`, 336 rows written by Claude for the fourth version. 56 of them are contrast sentences: a word such as "park" or "durak" appears, but the problem belongs to another department.
- `mock_gemini`, 234 rows written by Gemini from the department descriptions only. 6 of the original 240 were left out as near copies or unclear.
- `mock_exam`, 40 rows from the first closed exam, prepared with an AI tool by a friend, with a few sentences written by hand. The exam was used up when its results were read, so no score is reported on it any more.

## Model

The router averages the probabilities of two models trained on the same data:

- TF-IDF with logistic regression looks at words and letter groups.
- BERTurk (`dbmdz/bert-base-turkish-cased`), fine-tuned for 3 epochs, looks at the meaning of the sentence.

When they disagree, the average confidence drops. A complaint goes to a person when the confidence is below 0.60 or when the model chooses the tenth class, "İnsan kontrolü" (unclear complaints).

### Spelling step

`src/spelling.py` runs before the model. It learns how words are written in the training complaints, then restores missing Turkish letters ("copler" becomes "çöpler"). If the text has no Turkish letters at all, it also repairs spoken endings ("alinmio") and single-letter mistakes ("asvalt"). Words that already have Turkish letters are left alone, so "ölmüş" does not turn into "olmuş". Words that the BERTurk tokenizer knows in at most two pieces count as valid, so "bursu" does not turn into "kursu". On held-out titles written without Turkish letters, 0.8% of the correctly spelled words still became a different word.

### Place names

`src/preprocess.py` replaces district and neighborhood names with one token, so the model cannot decide by place. The rules were corrected after the model was frozen:

- Only one word before "mahallesi" is hidden. The earlier rule hid two, and the first was often the complaint itself ("yolda çukur var Çiçek Mahallesi").
- Endings such as "Mamaktaki" and district names without Turkish letters ("kadikoyde") are now hidden.
- District names that are also everyday words (Kazan, Kartal, Çubuk) are hidden only next to a clue: an apostrophe, "belediye", "ilçe" or another place name. "Kartalda" without an apostrophe is therefore not hidden.

The model weights did not change: they were trained on text cleaned with the earlier rule, while the application uses the corrected one. Retraining with the corrected rule was tried on two validation folds and rejected, because wrongly routed complaints on well-written and careless full text rose from 82 to 96, although macro F1 also rose (0.947 to 0.954 and 0.940 to 0.943). Running the training scripts now would therefore give different weights.

| Check | Earlier rule | Corrected rule |
|---|---|---|
| Validation macro F1, full complaint | 0.947 | 0.947 |
| Validation macro F1, careless | 0.940 | 0.941 |
| Validation, wrongly routed in both texts | 82 | 81 |
| 40 new sentences with these gaps: correct | 31 | 39 |
| 293 test complaints: correct / wrong / sent to a person | 243 / 7 / 43 | 244 / 7 / 42 |

The 40 sentences were written by Claude after the rule was fixed, so they are not an independent exam. The test set was opened once, after the decision; its macro F1 stayed at 0.922. Other scores in this file were measured with the earlier rule unless stated.

### Model choice

The model and the threshold were chosen with 3-fold cross-validation on the training data, before the test set was opened. Validation labels come mostly from rules and models, so these figures are for comparison only. Sentences added for later versions are not part of this comparison.

| Model | Validation macro F1 |
|---|---|
| TF-IDF | 0.930 |
| BERTurk | 0.936 |
| Average of both | 0.948 |

### Test results of the second version

Same 293 complaints and same labels for every row. The previous version was TF-IDF trained on 1,891 rows with a 0.50 threshold.

| Model | Accuracy | Macro F1 | Routed automatically | Correct when routed |
|---|---|---|---|---|
| Previous version | 0.884 | 0.871 | 74.7% | 95.9% |
| TF-IDF, new data | 0.901 | 0.894 | 77.1% | 96.5% |
| BERTurk, new data | 0.904 | 0.905 | 93.2% | 93.8% |
| Average of both | 0.932 | 0.931 | 84.6% | 97.2% |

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

### Third version

Live trials of the second version showed weak spots: careless spelling, requests to meet an official, and traffic lights. The third version adds the spelling step and 83 mock sentences (`mock_live`), which also cover power, gas and internet cuts (not municipal) and blocked sidewalks. The averaging and the 0.60 threshold did not change.

Validation on two of the three folds, comparing both versions. "Careless" is an automatic mix of missing Turkish letters, spoken endings and letter mistakes, so it resembles what the spelling step was built for:

| Validation text | Macro F1, second | Macro F1, third | Routed, second | Routed, third |
|---|---|---|---|---|
| Full complaint | 0.942 | 0.933 | 92.1% | 92.7% |
| Full complaint, careless | 0.866 | 0.925 | 75.6% | 92.0% |
| Title only | 0.883 | 0.881 | 86.8% | 87.3% |
| Title only, careless | 0.778 | 0.867 | 69.7% | 85.8% |

Test set, opened after each version was fixed:

| Version | Accuracy | Macro F1 | Routed automatically | Correct when routed | Wrongly routed |
|---|---|---|---|---|---|
| Second | 0.932 | 0.931 | 84.6% | 97.2% | 13 |
| Third | 0.928 | 0.926 | 85.7% | 96.4% | 16 |

The third version is slightly behind on well-written complaints. Its gain is in careless text. No setting was changed after seeing a test result.

### Fourth version (current)

The fourth version adds 610 synthetic sentences and the check for messages with two problems. The spelling step, the averaging and the 0.60 threshold did not change.

Validation on the same two folds, real complaints only:

| Validation text | Macro F1, third | Macro F1, fourth | Routed, third | Routed, fourth |
|---|---|---|---|---|
| Full complaint | 0.933 | 0.947 | 92.7% | 93.1% |
| Full complaint, careless | 0.925 | 0.940 | 92.0% | 92.6% |
| Title only | 0.881 | 0.880 | 87.3% | 88.0% |
| Title only, careless | 0.867 | 0.865 | 85.8% | 86.4% |

Test set, model only (without the two-problem check):

| Version | Accuracy | Macro F1 | Routed automatically | Correct when routed | Wrongly routed |
|---|---|---|---|---|---|
| Third | 0.928 | 0.926 | 85.7% | 96.4% | 16 |
| Fourth | 0.925 | 0.922 | 87.0% | 97.3% | 14 |

The difference in macro F1 is within chance: the 95% bootstrap interval of the change is -0.022 to 0.014. Wrongly routed includes 7 of the 21 unclear complaints in both versions. The test set has now been scored in five rounds, so small differences should not be read as progress.

Contrast check: 24 sentences in which a word points to the wrong department. They were written by Claude together with the training contrast sentences and kept out of training, so this is not an independent exam.

| Version | Correct | Sent to a person | Wrong department |
|---|---|---|---|
| Third | 12 | 6 | 6 |
| Fourth | 17 | 5 | 2 |

Second closed exam: 40 sentences written with ChatGPT, 30 clear and the rest between two departments or with two problems. The answers were scored by a rule fixed in advance.

| Version | Right decision | Sent to a person | Wrong department |
|---|---|---|---|
| Third | 32 | 2 | 6 |
| Fourth, with the first two-problem rule | 33 | 4 | 3 |

The current two-problem rule was changed because of two of these sentences, so no newer score is given on this exam.

Known weak spot: figurative wording. "cadde yüzme havuzu gibi oldu" (the street turned into a swimming pool) goes to Kültür ve Sosyal İşler with 100% confidence.

### Rejected fifth version

61 more synthetic sentences with figurative wording were tried. The acceptance rule was written before training: validation macro F1 may fall by at most 0.005. It fell from 0.947 to 0.941 on full complaints and from 0.940 to 0.929 on careless ones, so the fourth version was kept. Part of such a small change can be training randomness. On 66 figurative sentences kept out of training, the fourth version decides 52 correctly, sends 13 to a person and 1 to the wrong department.

### Short sentences

`mock/demo_sentences.csv` has 160 short everyday sentences that are not in the training data. They were written by Claude and are reported separately from the test set. Set A was used while improving the data, set B was opened once at the end. With the second version, 60 of the 72 complaints in set B were routed, all correctly, and 1 of 8 unclear sentences was sent to a department. With the third version, 63 were routed, all correctly, and 1 of 8 unclear sentences was sent to a department. With the fourth, 65 were routed, all correctly, and no unclear sentence was sent to a department. In set A, the fourth version made one mistake, the figurative sentence above.

A further 48 sentences, mostly with careless spelling, were also written by Claude. Of the 38 with a department, the second version routed 25 (24 correctly) and the third 33 (32 correctly) and the fourth 34 (all correctly). The later improvements were made after both sets had been read, so for the third and fourth versions they are no longer independent exams.

## Architecture

`app.py` (screen) -> `src/router.py` (threshold and key words) -> `src/spelling.py` (repairs spelling) -> `src/preprocess.py` (hides place names) -> `src/ensemble.py` (average) -> TF-IDF and `src/berturk.py`.

Key words are found by removing each word in turn and measuring the drop in confidence. Neighboring words are then removed together: if each is weak alone (a drop below 0.10) but the pair is strong (at least 0.20, and 0.10 more than the two drops added), the strongest such pair is shown first, for example "sivrisinek + ilaçlaması". In 222 short synthetic sentences, single words missed such a pair in 27 and neighboring pairs found 21 of them; the gain on long real complaints was smaller (3 of 7). The decision does not change. In long complaints, TF-IDF first picks 12 candidate words to keep the answer fast.

## Messages with two problems

`src/topics.py` splits a message at connecting words such as "ayrıca" and "bir de". Messages of up to 25 words are also split at the end of sentences. Each part goes through the model. If the parts point to different departments, the message goes to a person together with the names of those departments.

A connecting word is a sign of a second problem, so 0.60 confidence is enough for each part. Without one, the next sentence is often a result of the first ("Pedestrians cannot pass any more"), so each part needs 0.80. The first rule used 0.60 everywhere and stopped single-problem messages by mistake in the second closed exam. The new value was chosen on 60 separate sentences, then checked on these:

| Check (sentences written by Claude) | 0.60 everywhere | Current rule |
|---|---|---|
| 30 one-problem messages of two sentences: stopped by mistake | 5 | 3 |
| 15 two-problem messages without a connecting word: sent to a person | 15 | 13 |
| 16 mixed two-problem messages: sent to a person | 13 | 13 |
| 16 messages with two complaints for one department: stopped by mistake | 0 | 0 |
| 293 test complaints: stopped although the model was right | 5 | 5 |

Two problems joined only by a comma or "ve" are usually missed.

## Incident detection

`src/incidents.py` opens one incident when at least 5 different people in the same neighborhood report the same problem within 24 hours. Every complaint is still routed on its own.

Similarity is 85% sentence meaning (`emrecan/bert-base-turkish-cased-mean-nli-stsb-tr`, Apache-2.0) and 15% department probabilities. Complaints are grouped with average-linkage clustering.

The threshold is the one that finds the most incidents while keeping false alarms at or below 5%. It was chosen on eight mock topics and then checked on six other topics (`src/evaluate_incidents.py`):

| Topics | Incidents found | False alarms |
|---|---|---|
| Used to choose the threshold (8) | 99.6% | 2.5% |
| Other topics (6) | 98.3% | 0% |

Each topic is tried 30 times with different unrelated complaints. With the earlier 8 tries, a single false alarm was enough to move the threshold and lose a topic. When two thresholds find the same share of incidents, the one with fewer false alarms wins. An earlier version chose the threshold on four topics and found 75% on four others; those topics are now part of the selection set.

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

To rebuild the data and retrain the models (this gives different weights, see "Place names"):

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
