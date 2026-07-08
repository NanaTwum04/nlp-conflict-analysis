# NLP Conflict Analysis — Streamlit App

Sentiment analysis and topic modeling on US/Israel-Iran war coverage.

## Setup

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
streamlit run app.py
```

## Pages

| Page | What it does |
|------|-------------|
| Overview | Project summary, stats, pipeline map |
| Part A — Data Collection | Run live collection from BBC, AJ, Reuters, RT, Guardian, NewsAPI |
| Part B — Preprocessing | Interactive 10-step pipeline demo + corpus preprocessing |
| Part C — Topic Modeling | Train LDA, view topic keywords, explore by topic |
| Part D — Sentiment Analysis | Score corpus with VADER + TextBlob, 5-angle analysis, cross-outlet chart |

## Data folder

All output CSVs are saved to `./data/`:
- `raw_corpus.csv` — from Part A
- `preprocessed_corpus.csv` — from Part B
- `corpus_with_topics.csv` — from Part C
- `corpus_with_sentiment.csv` — from Part D

## Live Demo
-https://nlp-conflict-analysis.streamlit.app/
