"""Unit tests for pre-processing, leakage stripping, and deduplication."""

import pandas as pd
from src.preprocess import (
    RAW_FAKE,
    RAW_TRUE,
    clean_text,
    deduplicate,
    normalise_unicode,
)


def test_normalise_unicode() -> None:
    """Check smart punctuation, NBSP, and accent folding to ASCII."""
    raw = "“Trump’s”\xa0plan — café\u200e…"
    assert normalise_unicode(raw) == '"Trump\'s" plan - cafe...'


def test_strip_reuters() -> None:
    """Verify all Reuters dateline formats and body mentions are removed."""
    samples = [
        "WASHINGTON (Reuters) - Lawmakers voted on Tuesday.",
        "NEW YORK/WASHINGTON (Reuters) - Lawmakers voted on Tuesday.",
        "(In Dec. 25 story) By Bernie Woodall (Reuters) - Lawmakers voted on Tuesday.",
        "(Reuters) - Lawmakers voted on Tuesday.",
        "Officials told Reuters that lawmakers voted on Tuesday.",
    ]
    for sample in samples:
        out = clean_text(sample)
        assert "reuters" not in out.lower()
        assert "lawmakers voted on tuesday." in out.lower()


def test_strip_scraping_artifacts() -> None:
    """Verify image credits, Twitter handles, URLs, and contractions are cleaned."""
    raw = (
        "He’s wrong and doesn't care @user https://t.co/abc [embed id=1] "
        "Photo by Jane/Getty Images. Featured Image: Screenshot"
    )
    out = clean_text(raw).lower()
    for term in ("featured image", "getty", "@user", "https://", "embed"):
        assert term not in out
    assert "he s wrong and doesn t care" in out


def test_exact_dedup() -> None:
    """Check case-insensitive and punctuation-insensitive exact deduplication."""
    df = pd.DataFrame(
        {
            "clean_body": [
                "Tax bill passed today.",
                "tax bill passed today!",
                "Distinct article.",
            ],
            "label": [0, 0, 1],
        }
    )
    out, stats = deduplicate(df)
    assert len(out) == 2
    assert stats["exact"] == {"real": 1, "fake": 0}


def test_near_dedup() -> None:
    """Check TF-IDF cosine similarity near-duplicate removal."""
    base = (
        "senate lawmakers debated defense authorization bill thursday morning "
        "after committee negotiations"
    )
    df = pd.DataFrame(
        {
            "clean_body": [
                base,
                base + " today",
                "local weather forecasters expect heavy coastal rainfall",
            ],
            "label": [0, 0, 1],
        }
    )
    out, stats = deduplicate(df, threshold=0.90)
    assert len(out) == 2
    assert stats["near"] == {"real": 1, "fake": 0}


def test_raw_files_present() -> None:
    """Verify raw CSV datasets exist under data/raw/."""
    assert RAW_FAKE.exists()
    assert RAW_TRUE.exists()
