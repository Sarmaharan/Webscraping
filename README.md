# Webscraping

High-performance news scraping and text classification pipeline for the COMP41680 archive:

- Robust scraping with `requests` + `BeautifulSoup` (timeouts, retries, error handling).
- NLTK-powered preprocessing (tokenization, stop-word removal, lemmatization).
- TF-IDF vectorization with bigrams/trigrams.
- Automated model tuning with `GridSearchCV` for SVM and kNN.
- Stable evaluation using stratified K-fold cross-validation.

## Run

```bash
python news_classifier.py
```

## Dependencies

```bash
pip install requests beautifulsoup4 pandas numpy nltk scikit-learn
```
