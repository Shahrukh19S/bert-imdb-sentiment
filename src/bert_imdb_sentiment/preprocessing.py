"""Text preprocessing: sentiment label mapping and optional spaCy cleaning.

The cleaning step removes stop words and punctuation from each review. It is optional:
BERT can also be fine-tuned on raw text, which keeps more context and often works at least
as well. The --clean / --no-clean flag selects between the two; either way the rest of the
pipeline reads a `cleaned_review` column so downstream code does not branch.
"""

from __future__ import annotations  # allow modern type-hint syntax on Python 3.10

from pathlib import Path  # for typing the CSV path argument

import pandas as pd  # loads the reviews CSV and holds them in a DataFrame

# Sentiment strings <-> integer labels. BERT's classification head needs integer targets,
# and we map predictions back to strings for human-readable output.
LABEL_MAP = {"negative": 0, "positive": 1}
INVERSE_LABEL_MAP = {value: key for key, value in LABEL_MAP.items()}

_SPACY_MODEL = "en_core_web_md"
_nlp = None  # cached spaCy pipeline, loaded once on first use (loading is expensive)


def _load_spacy():
    """Load and cache the spaCy model, with a clear message if it is missing."""
    global _nlp
    if _nlp is None:
        import spacy  # imported lazily so --no-clean runs need neither spaCy nor the model

        try:
            _nlp = spacy.load(_SPACY_MODEL)
        except OSError as exc:
            raise OSError(
                f"spaCy model '{_SPACY_MODEL}' is not installed. Install it with:\n"
                f"    python -m spacy download {_SPACY_MODEL}\n"
                "or run with --no-clean to skip text cleaning."
            ) from exc
    return _nlp


def clean_text(text: str) -> str:
    """Return a review with stop words and punctuation removed, tokens rejoined by spaces."""
    nlp = _load_spacy()
    doc = nlp(text)  # run the spaCy pipeline: tokenizes and tags each word
    # keep only content-bearing words: drop stop words (the, is, a, ...) and punctuation
    kept = [token.text for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(kept)


def add_cleaned_column(df: pd.DataFrame, clean: bool = True) -> pd.DataFrame:
    """Return a copy of `df` with a `cleaned_review` column.

    When clean=True the column holds spaCy-cleaned text; when clean=False it is a plain copy
    of the raw review, so downstream code can always rely on `cleaned_review` existing.
    """
    out = df.copy()
    if clean:
        out["cleaned_review"] = out["review"].astype(str).apply(clean_text)
    else:
        out["cleaned_review"] = out["review"].astype(str)
    return out


def load_reviews(path: str | Path, n_reviews: int | None = None) -> pd.DataFrame:
    """Load the reviews CSV (columns: `review`, `sentiment`), optionally capping the row count.

    Rows are capped with a simple head slice to mirror the original workflow. The full
    dataset is interleaved by sentiment, so a leading slice still contains both classes.
    """
    df = pd.read_csv(path)
    # fail early with a clear message if the CSV does not have the columns we rely on
    expected = {"review", "sentiment"}
    missing = expected - set(df.columns)  # set difference: expected columns not present
    if missing:
        raise ValueError(f"CSV at {path} is missing required column(s): {sorted(missing)}")
    if n_reviews is not None:
        # head slice; .copy() avoids a pandas view / SettingWithCopy warning downstream
        df = df.iloc[:n_reviews].copy()
    return df
