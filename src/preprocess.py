"""Pre-processing: leakage stripping, unicode normalisation, and deduplication."""

import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
RAW_FAKE = ROOT / "data" / "raw" / "Fake.csv"
RAW_TRUE = ROOT / "data" / "raw" / "True.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

REUTERS_DATELINE = re.compile(r"^.{0,200}?\(Reuters\)\s*[-–—]?\s*", flags=re.I)
REUTERS_WORD = re.compile(r"\breuters\b", flags=re.I)
IMAGE_FOOTER = re.compile(
    r"(?:featured\s+image|image\s+via)\b.*$",
    flags=re.I | re.S,
)
PHOTO_CREDIT = re.compile(
    r"photo\s+by\b[^.\n]*?(?:getty\s+images)?\.?|\bgetty\s+images\b",
    flags=re.I,
)
NOISE_PATTERN = re.compile(
    r"\[[^\]]{1,40}\]|https?://\S+|pic\.twitter\.com/\S+|www\.\S+|@\w+",
    flags=re.I,
)
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalise_unicode(text: str) -> str:
    """Map typographic punctuation and accents to plain ASCII."""
    cleaned = "" if text is None else str(text)
    cleaned = cleaned.translate(
        str.maketrans(
            {
                "\u2018": "'",
                "\u2019": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u2013": "-",
                "\u2014": "-",
                "\u2026": "...",
                "\u00a0": " ",
            }
        )
    )
    if not cleaned.isascii():
        cleaned = (
            unicodedata.normalize("NFKD", cleaned)
            .encode("ascii", "ignore")
            .decode("ascii")
        )
    return cleaned


def clean_text(text: str) -> str:
    """Normalise text and remove wire and scraping leakage markers."""
    cleaned = normalise_unicode(text)
    cleaned = REUTERS_DATELINE.sub("", cleaned)
    cleaned = REUTERS_WORD.sub("", cleaned)
    cleaned = IMAGE_FOOTER.sub("", cleaned)
    cleaned = PHOTO_CREDIT.sub("", cleaned)
    cleaned = NOISE_PATTERN.sub("", cleaned)
    return " ".join(cleaned.replace("'", " ").split())


def deduplicate(
    df: pd.DataFrame,
    text_col: str = "clean_body",
    threshold: float = 0.95,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Run exact alphanumeric deduplication followed by TF-IDF near-deduplication."""
    # Normalise case and punctuation so formatting-only copies match
    keys = (
        df[text_col]
        .astype(str)
        .str.lower()
        .str.replace(NON_ALNUM, " ", regex=True)
        .str.strip()
    )
    exact_mask = keys.duplicated(keep="first")
    exact_stats = {
        "real": int((exact_mask & (df["label"] == 0)).sum()),
        "fake": int((exact_mask & (df["label"] == 1)).sum()),
    }
    df = df.loc[~exact_mask].reset_index(drop=True)

    near_stats = {"real": 0, "fake": 0}
    if len(df) > 1:
        vectoriser = TfidfVectorizer(
            stop_words="english",
            max_df=0.1 if len(df) >= 20 else 1.0,
            min_df=2 if len(df) >= 20 else 1,
            max_features=10000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        tfidf = vectoriser.fit_transform(df[text_col].astype(str))
        keep = np.ones(len(df), dtype=bool)
        # Compare in 1,000-row chunks to keep similarity matrix memory low
        for start in range(0, len(df), 1000):
            scores = cosine_similarity(tfidf[start : start + 1000], tfidf)
            rows, cols = np.where(scores >= threshold)
            for row, col in zip(rows + start, cols):
                # Keep the first occurrence in each near-duplicate pair
                if col > row and keep[row]:
                    keep[col] = False

        near_stats = {
            "real": int((~keep & (df["label"] == 0)).sum()),
            "fake": int((~keep & (df["label"] == 1)).sum()),
        }
        df = df.loc[keep].reset_index(drop=True)

    return df, {"exact": exact_stats, "near": near_stats}


def load_and_preprocess() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read raw CSVs non-destructively, clean text, deduplicate, and save."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    raw_rows: dict[str, int] = {}
    nulls_dropped: dict[str, int] = {}
    empty_dropped: dict[str, int] = {}

    # Load each CSV, drop null rows, empty texts, and leaking metadata
    for name, path, label in [("real", RAW_TRUE, 0), ("fake", RAW_FAKE, 1)]:
        raw_df = pd.read_csv(path, usecols=["title", "text"], encoding="utf-8")
        raw_rows[name] = len(raw_df)
        nulls_dropped[name] = int(raw_df.isna().all(axis=1).sum())

        df = raw_df.dropna(how="all").copy()
        df["title"] = df["title"].fillna("").astype(str)
        df["text"] = df["text"].fillna("").astype(str)

        non_empty = df["text"].str.strip() != ""
        empty_dropped[name] = int((~non_empty).sum())
        frames.append(df.loc[non_empty, ["title", "text"]].assign(label=label))

    valid = pd.concat(frames, ignore_index=True)
    del frames

    # Retain uncleaned text for the raw-vs-cleaned leakage comparison
    raw_text_df = pd.DataFrame(
        {
            "full_text": (valid["title"] + " " + valid["text"]).str.strip(),
            "label": valid["label"],
        }
    )

    valid["clean_title"] = valid["title"].map(clean_text)
    valid["clean_body"] = valid["text"].map(clean_text)
    valid = valid[valid["clean_body"] != ""].reset_index(drop=True)
    valid, dedup_stats = deduplicate(valid, text_col="clean_body")

    cleaned_df = pd.DataFrame(
        {
            "full_text": (valid["clean_title"] + " " + valid["clean_body"]).str.strip(),
            "label": valid["label"].astype(int),
        }
    )
    cleaned_df.to_csv(PROCESSED_DIR / "cleaned_news.csv", index=False, encoding="utf-8")

    real_count = int((cleaned_df["label"] == 0).sum())
    fake_count = int((cleaned_df["label"] == 1).sum())
    print("\nPre-processing Summary")
    print(f"Raw rows: Real={raw_rows['real']:,}, Fake={raw_rows['fake']:,}")
    print(f"All-null rows dropped: {nulls_dropped}")
    print(f"Empty text rows dropped: {empty_dropped}")
    print(f"Duplicates dropped: exact={dedup_stats['exact']}, near={dedup_stats['near']}")
    print(f"Final rows: Real={real_count:,}, Fake={fake_count:,}, Total={len(cleaned_df):,}")
    return raw_text_df, cleaned_df
