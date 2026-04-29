"""High-performance news scraper and classifier for the COMP41680 archive.

Features:
- Robust scraping with requests + BeautifulSoup, retries, and timeouts.
- Parallel article fetching for improved throughput.
- NLTK preprocessing pipeline (tokenization, stop-word removal, lemmatization).
- TF-IDF vectorization with configurable n-grams.
- Automated hyperparameter tuning using GridSearchCV for SVM and kNN.
- Stratified K-fold cross-validation with detailed metrics.
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import urljoin

import nltk
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from urllib3.util.retry import Retry

ARCHIVE_URL = "http://mlg.ucd.ie/modules/COMP41680/archive/"
CATEGORY_HINTS = {"business", "sport", "technology", "tech", "politics", "entertainment"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------- NLTK setup ----------
def setup_nltk() -> None:
    """Download required NLTK resources if missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK resource: %s", name)
            nltk.download(name, quiet=True)


setup_nltk()

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402
from nltk.tokenize import word_tokenize  # noqa: E402

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
TOKEN_PATTERN = re.compile(r"^[a-z]+$")


def custom_analyzer(text: str) -> List[str]:
    """NLTK-based analyzer for TfidfVectorizer.

    Steps:
    1) tokenize
    2) lowercase + keep alphabetic tokens
    3) remove stop words and short tokens
    4) lemmatize
    """
    tokens = word_tokenize(text)
    cleaned: List[str] = []
    for tok in tokens:
        tok = tok.lower()
        if not TOKEN_PATTERN.match(tok):
            continue
        if tok in STOP_WORDS or len(tok) < 3:
            continue
        cleaned.append(LEMMATIZER.lemmatize(tok))
    return cleaned


# ---------- Scraper ----------
@dataclass
class Article:
    url: str
    title: str
    category: str
    text: str


def create_session() -> requests.Session:
    """Create a tuned requests session with retry strategy."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=50, pool_maxsize=50)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "news-classifier/2.0 (+research project)"})
    return session


def infer_category(url: str) -> str:
    """Best-effort category inference from URL path segments."""
    parts = [p.lower() for p in re.split(r"[/_.-]", url) if p]
    for p in parts:
        if p in CATEGORY_HINTS:
            return "technology" if p == "tech" else p
    return "unknown"


def get_archive_links(session: requests.Session, archive_url: str) -> List[str]:
    """Extract article links from archive pages."""
    logger.info("Fetching archive page: %s", archive_url)
    resp = session.get(archive_url, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        absolute = urljoin(archive_url, a["href"])
        if absolute.startswith("http") and "archive" in absolute and absolute.endswith(".html"):
            links.append(absolute)

    # Deduplicate while preserving order
    deduped = list(dict.fromkeys(links))
    logger.info("Discovered %d candidate article links", len(deduped))
    return deduped


def parse_article_html(url: str, html: str) -> Optional[Article]:
    """Parse article title, body and category from raw HTML."""
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    # Pull text from paragraphs first; fallback to full body text
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = " ".join([p for p in paragraphs if p])
    if len(text) < 100:
        body = soup.find("body")
        text = body.get_text(" ", strip=True) if body else ""

    if not text:
        return None

    return Article(url=url, title=title, category=infer_category(url), text=text)


def fetch_one(session: requests.Session, url: str) -> Optional[Article]:
    try:
        resp = session.get(url, timeout=20)
        if resp.status_code >= 400:
            logger.warning("Skipping %s due to HTTP %s", url, resp.status_code)
            return None
        return parse_article_html(url, resp.text)
    except requests.RequestException as exc:
        logger.warning("Request failed for %s: %s", url, exc)
        return None


def scrape_articles(archive_url: str = ARCHIVE_URL, workers: int = 20) -> pd.DataFrame:
    """Scrape archive + article pages in parallel and return DataFrame."""
    session = create_session()
    links = get_archive_links(session, archive_url)

    records: List[Article] = []
    start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_one, session, link): link for link in links}
        for fut in as_completed(futures):
            article = fut.result()
            if article and article.category != "unknown":
                records.append(article)

    elapsed = time.time() - start
    logger.info("Fetched %d usable articles in %.2fs", len(records), elapsed)

    df = pd.DataFrame([a.__dict__ for a in records])
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    return df


# ---------- ML pipeline ----------
def make_vectorizer(ngram_range: tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=custom_analyzer,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )


def build_search_spaces() -> dict[str, GridSearchCV]:
    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    svm_pipe = Pipeline(
        [
            ("tfidf", make_vectorizer()),
            ("clf", LinearSVC(dual=False, random_state=42, max_iter=10000)),
        ]
    )
    svm_params = {
        "tfidf__ngram_range": [(1, 2), (1, 3)],
        "tfidf__min_df": [2, 3],
        "clf__C": [0.1, 1.0, 3.0, 10.0],
    }

    knn_pipe = Pipeline(
        [
            ("tfidf", make_vectorizer()),
            ("clf", KNeighborsClassifier()),
        ]
    )
    knn_params = {
        "tfidf__ngram_range": [(1, 2), (1, 3)],
        "tfidf__min_df": [2, 3],
        "clf__n_neighbors": [3, 5, 7, 11],
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["cosine", "minkowski"],
    }

    return {
        "svm": GridSearchCV(
            svm_pipe,
            svm_params,
            scoring="accuracy",
            cv=cv_inner,
            n_jobs=-1,
            verbose=1,
        ),
        "knn": GridSearchCV(
            knn_pipe,
            knn_params,
            scoring="accuracy",
            cv=cv_inner,
            n_jobs=-1,
            verbose=1,
        ),
    }


def evaluate_models(df: pd.DataFrame) -> None:
    df = df[df["category"] != "unknown"].copy()
    if df.empty:
        raise ValueError("No labeled articles found. Verify category extraction logic.")

    X = (df["title"].fillna("") + " " + df["text"].fillna("")).tolist()
    y = df["category"].tolist()

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y)

    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    searches = build_search_spaces()

    best_models: dict[str, Pipeline] = {}

    for name, search in searches.items():
        logger.info("Running GridSearchCV for %s...", name.upper())
        search.fit(X, y_enc)

        logger.info("Best %s params: %s", name.upper(), search.best_params_)
        logger.info("Best %s CV accuracy: %.4f", name.upper(), search.best_score_)

        best_estimator = search.best_estimator_
        scores = cross_val_score(
            clone(best_estimator), X, y_enc, cv=outer_cv, scoring="accuracy", n_jobs=-1
        )
        logger.info(
            "%s Stratified 10-Fold Accuracy: %.4f ± %.4f",
            name.upper(),
            scores.mean(),
            scores.std(),
        )
        best_models[name] = best_estimator

    # Fit and report per-class details for the strongest model
    best_name = max(best_models, key=lambda n: np.mean(cross_val_score(best_models[n], X, y_enc, cv=5, n_jobs=-1)))
    final_model = best_models[best_name].fit(X, y_enc)
    preds = final_model.predict(X)
    acc = accuracy_score(y_enc, preds)

    logger.info("Selected best model: %s", best_name.upper())
    logger.info("Training-set accuracy (diagnostic): %.4f", acc)
    report = classification_report(y_enc, preds, target_names=label_encoder.classes_)
    print("\nClassification report (diagnostic on full data):\n")
    print(report)


def main() -> None:
    df = scrape_articles(ARCHIVE_URL, workers=20)
    print(df[["url", "category"]].head())
    print(f"Dataset size: {len(df)}")

    evaluate_models(df)


if __name__ == "__main__":
    main()
