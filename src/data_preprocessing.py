"""Dataset Loading, Exploratory Statistics, and Text Preprocessing Pipelines.

Implements the dual preprocessing branches presented in the project:
1. Classical ML branch: punctuation/non-alphanumeric removal, English stopword
   filtering, WordNet lemmatization, Porter stemming, and TF-IDF vectorization
   (`max_features=3000`).
2. Deep Learning branch: integer vocabulary tokenization and fixed-length sequence
   padding/truncation (`maxlen=50`) preserving word order for self-attention.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "SMSSpamCollection.txt"
)

_PORTER = PorterStemmer()
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_SENT_RE = re.compile(r"[.!?]+")


@dataclass(frozen=True)
class DatasetSummary:
    """Corpus counts and descriptive length statistics after deduplication."""

    raw_count: int
    duplicates_removed: int
    clean_count: int
    ham_count: int
    spam_count: int
    stats_all: pd.DataFrame
    stats_ham: pd.DataFrame
    stats_spam: pd.DataFrame


def ensure_nltk_resources(download_if_missing: bool = False) -> tuple[bool, bool, bool]:
    """Check (and optionally download) NLTK punkt, stopwords, and wordnet resources."""
    import nltk

    has_punkt = has_stopwords = has_wordnet = False
    for name, path in [
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    ]:
        try:
            nltk.data.find(path)
            if name == "punkt_tab":
                has_punkt = True
            elif name == "stopwords":
                has_stopwords = True
            elif name == "wordnet":
                has_wordnet = True
        except LookupError:
            if download_if_missing:
                nltk.download(name, quiet=True)
                if name == "punkt_tab":
                    has_punkt = True
                elif name == "stopwords":
                    has_stopwords = True
                elif name == "wordnet":
                    has_wordnet = True
    return has_punkt, has_stopwords, has_wordnet


def tokenize_words(text: str, use_nltk: bool = False) -> list[str]:
    """Tokenize text into words using NLTK if available, falling back to regex."""
    if use_nltk:
        import nltk

        return nltk.word_tokenize(text)
    return _WORD_RE.findall(text)


def count_sentences(text: str, use_nltk: bool = False) -> int:
    """Count sentences in an SMS message."""
    if use_nltk:
        import nltk

        return max(1, len(nltk.sent_tokenize(text)))
    parts = [p.strip() for p in _SENT_RE.split(text) if p.strip()]
    return max(1, len(parts))


def load_and_clean_dataset(dataset_path: Path | str = DEFAULT_DATASET_PATH) -> tuple[pd.DataFrame, int, int]:
    """Load the UCI SMS Spam Collection TSV, encode labels (0=ham, 1=spam), and drop duplicates.

    Returns
    -------
    tuple[pd.DataFrame, int, int]
        ``(clean_df, raw_count, duplicates_removed)``
    """
    df = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["target", "message"],
        encoding="utf-8",
    )
    raw_count = len(df)
    df["target"] = df["target"].map({"ham": 0, "spam": 1}).astype(int)
    duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return df, raw_count, duplicates_removed


def compute_corpus_statistics(
    df: pd.DataFrame,
    raw_count: int,
    duplicates_removed: int,
) -> DatasetSummary:
    """Compute character, word, and sentence distribution statistics by target class."""
    has_punkt, _, _ = ensure_nltk_resources(download_if_missing=False)
    data = df.copy()
    data["No_of_Characters"] = data["message"].str.len()
    data["No_of_Words"] = data["message"].apply(lambda m: len(tokenize_words(m, use_nltk=has_punkt)))
    data["No_of_sentence"] = data["message"].apply(lambda m: count_sentences(m, use_nltk=has_punkt))

    cols = ["No_of_Characters", "No_of_Words", "No_of_sentence"]
    ham_count = int((data["target"] == 0).sum())
    spam_count = int((data["target"] == 1).sum())

    return DatasetSummary(
        raw_count=raw_count,
        duplicates_removed=duplicates_removed,
        clean_count=len(data),
        ham_count=ham_count,
        spam_count=spam_count,
        stats_all=data[cols].describe().T,
        stats_ham=data[data["target"] == 0][cols].describe().T,
        stats_spam=data[data["target"] == 1][cols].describe().T,
    )


def build_text_transformer(download_nltk: bool = False):
    """Return a `transform_text(text)` callable performing stopword removal, lemmatization & stemming."""
    has_punkt, has_stopwords, has_wordnet = ensure_nltk_resources(download_if_missing=download_nltk)

    if has_stopwords:
        from nltk.corpus import stopwords

        stop_set = set(stopwords.words("english"))
    else:
        stop_set = set(ENGLISH_STOP_WORDS)

    lemmatizer = None
    if has_wordnet:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()

    def transform_text(text: str) -> str:
        text_lower = text.lower()
        tokens = tokenize_words(text_lower, use_nltk=has_punkt)
        cleaned: list[str] = []
        for tok in tokens:
            if not tok.isalnum() or tok in stop_set:
                continue
            if lemmatizer is not None:
                tok = lemmatizer.lemmatize(tok)
            cleaned.append(_PORTER.stem(tok))
        return " ".join(cleaned)

    return transform_text


def prepare_tfidf_splits(
    df: pd.DataFrame,
    max_features: int = 3000,
    test_size: float = 0.15,
    random_state: int = 42,
    download_nltk: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, TfidfVectorizer]:
    """Split dataset (85% train / 15% test), normalize text, and vectorize with TF-IDF."""
    X = df["message"].to_numpy()
    y = df["target"].to_numpy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    transform_fn = build_text_transformer(download_nltk=download_nltk)
    X_train_norm = [transform_fn(t) for t in X_train_raw]
    X_test_norm = [transform_fn(t) for t in X_test_raw]

    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train_norm)
    X_test_tfidf = vectorizer.transform(X_test_norm)
    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer
