# Fake and Real News Detection
A modular, reproducible Python pipeline for classifying news articles as **Real** (`0`) or **Fake** (`1`) using L2-regularised Logistic Regression.

## Project Structure
```text
News-Detection/
├── data/
│   ├── raw/                  # Raw source CSVs (Fake.csv, True.csv)
│   └── processed/            # Generated cleaned dataset (cleaned_news.csv)
├── models/                   # Saved trained Pipeline (best_model.joblib)
├── results/                  # Evaluation outputs (results.json)
├── src/
│   ├── preprocess.py         # Pre-processing, leakage stripping & deduplication
│   ├── model.py              # L2 Logistic Regression & text vectorisers
│   ├── train.py              # Stratified 80/20 split, 5-fold CV & fit
│   └── evaluate.py           # Holdout metrics, top weights & raw-vs-cleaned check
├── tests/
│   └── test_preprocess.py    # Unit tests for cleaning & deduplication
├── run.py                    # The main CLI entrypoint
├── setup_env.py              # Cross-platform .venv + dependency setup
├── requirements.txt          # Pinned package versions
├── Dockerfile                # Containerised execution
└── REPORT.md                 # Evaluation report & summary
```

## Quick Start

### Local Python
1. **Create virtual environment and install dependencies:**
   ```bash
   python setup_env.py
   ```

2. **Run the full pipeline (pre-processing, 5-fold CV, holdout evaluation):**
   - Windows:
     ```powershell
     .venv\Scripts\python.exe run.py
     ```
   - macOS / Linux:
     ```bash
     .venv/bin/python run.py
     ```
   Raw datasets under `data/raw/` are read-only. Cleaned data is written to `data/processed/cleaned_news.csv`, trained model to `models/best_model.joblib`, and full metrics to `results/results.json`.

3. **Run unit tests:**
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```

### Docker
Build and run the pipeline in an isolated `python:3.13.12-slim` container:

```bash
docker build -t news-detection .
docker run --rm news-detection
```
