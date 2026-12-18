# Fake and Real News Detection Report

## 1. Data Pre-processing
- Loaded `data/raw/True.csv` (21,417 rows) and `data/raw/Fake.csv` (7,787 rows), keeping only `title` and `text` (exclude `subject` and `date`).
- Dropped 3,731 null rows from `Fake.csv` and 1 empty text row from `True.csv`.
- Normalised Unicode punctuation and accents to ASCII.
- Stripped Reuters datelines and mentions, image and photo credits, URLs, @handles, and shortcodes, and replaced apostrophes with spaces.
- Removed 494 exact duplicates (493 Real, 1 Fake) and 51 TF-IDF near-duplicates (51 Real, 0 Fake).
- Final cleaned dataset: 24,927 articles (20,872 Real, 4,055 Fake).

## 2. Model and Text Vectorisation
- Split the cleaned dataset using a stratified 80% train (19,941 articles) and 20% test (4,986 articles) split.
- Used L2-regularised Logistic Regression (`class_weight="balanced"`, `solver="liblinear"`) since it efficiently handles high-dimensional sparse text, class imbalance, and exposes feature weights.
- Compared four text vectorisers using 5-fold stratified cross-validation on the 80% training set:

| Vectoriser | Accuracy Mean | Accuracy Std | Macro-F1 Mean | Macro-F1 Std |
|---|---:|---:|---:|---:|
| `bag_of_words` | 0.9912 | 0.0016 | 0.9839 | 0.0029 |
| `tfidf_words` | 0.9874 | 0.0013 | 0.9772 | 0.0023 |
| `tfidf_ngrams` | 0.9918 | 0.0019 | 0.9850 | 0.0034 |
| `tfidf_word_and_char` | 0.9975 | 0.0013 | 0.9954 | 0.0024 |

- Selected `tfidf_word_and_char` and trained the final model on the full 80% training set.

## 3. Test Set Results
Evaluated `tfidf_word_and_char` + L2 Logistic Regression on the 20% cleaned holdout test set (4,986 articles; majority-class dummy baseline accuracy is `0.8373`):

Overall Metrics:

| Metric | Score |
|---|---:|
| Test Accuracy | 0.9976 |
| Macro-F1 | 0.9956 |
| ROC-AUC | 0.9999 |
| PR-AUC | 0.9994 |

Per-Class Metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Real (0) | 0.9986 | 0.9986 | 0.9986 | 4,175 |
| Fake (1) | 0.9926 | 0.9926 | 0.9926 | 811 |

Confusion Matrix:

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| **Actual Real** | 4,169 | 6 |
| **Actual Fake** | 6 | 805 |

Raw vs. Cleaned Comparison (`tfidf_word_and_char`):

- Uncleaned text reached an artificially high 0.9994 Accuracy (0.9989 Macro-F1) by cheating on source leakage tags (`word__image`, `word__featured`, `word__getty`, `word__reuters`) and duplicate articles.
- Cleaned text dropped slightly to 0.9976 Accuracy (0.9956 Macro-F1) because those easy shortcuts were removed, forcing the model to rely on article content and style.
