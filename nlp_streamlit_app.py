"""
NLP Project — Sentiment Analysis & Topic Modeling
US/Israel-Iran War Coverage · International News & Social Media

"""

import os
import re
import time
import requests
import warnings
import feedparser
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from collections import Counter
from datetime import datetime
from bs4 import BeautifulSoup

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.util import ngrams

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

for r in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(r, quiet=True)

warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="NLP Conflict Analysis",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── GLOBAL STYLES ───────────────────────────────────────────────────────────

st.markdown("""
<style>
[data-testid="stSidebar"] { background-color: #1E2761; }
[data-testid="stSidebar"] * { color: #CADCFC !important; }
[data-testid="stSidebar"] .stRadio label { font-size: 0.95rem; padding: 4px 0; }

.card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.card-dark {
    background: #1E2761;
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.8rem;
    color: #CADCFC;
}
.stat-box {
    background: #1E2761;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    color: white;
}
.stat-number { font-size: 2.2rem; font-weight: 700; color: #F0A500; line-height: 1.1; }
.stat-label  { font-size: 0.8rem;  color: #CADCFC; margin-top: 4px; }

.section-header {
    color: #1E2761;
    font-size: 1rem;
    font-weight: 600;
    border-left: 4px solid #F0A500;
    padding-left: 10px;
    margin: 1.2rem 0 0.6rem 0;
}
.tag {
    display: inline-block;
    background: #EBF3FB;
    color: #1E2761;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin: 2px;
    font-weight: 500;
}
.tag-green { background: #e6f4ea; color: #1a6632; }
.tag-red   { background: #fce8e6; color: #8b1a12; }

.stButton > button {
    background-color: #1E2761;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.45rem 1.3rem;
    font-weight: 500;
}
.stButton > button:hover { background-color: #253480; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ───────────────────────────────────────────────────────────────

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

GUARDIAN_KEY = "990d6db6-86a2-4baf-a7ef-4170f7a96f49"
NEWSAPI_KEY  = "def148ddd60f4b0aba244e45181a7037"
YT_API_KEY   = "AIzaSyDDptYJe7lfPZEQsJ_pGIE1b8VKIzBz9ok"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}

SEARCH_KEYWORDS = [
    "Israel Iran war", "US Iran war", "Israel Iran conflict",
    "Iran Israel strike", "Iran missile attack", "Iran drone attack",
    "Israel air strike Iran", "Iran IRGC", "Iron Dome",
    "Iran nuclear", "Iran nuclear deal", "Iran US tensions",
    "Iran sanctions", "Iran retaliation", "US military Iran",
    "Middle East war 2026", "US Iran conflict",
    "Netanyahu Iran", "Khamenei Israel", "US Iran strike",
]

BBC_RSS_FEEDS = [
    ("BBC — Middle East", "http://feeds.bbci.co.uk/news/world/middle_east/rss.xml"),
    ("BBC — World",       "http://feeds.bbci.co.uk/news/world/rss.xml"),
]
AJ_RSS_FEEDS = [
    ("Al Jazeera — All",         "https://www.aljazeera.com/xml/rss/all.xml"),
    ("Al Jazeera — Middle East", "https://www.aljazeera.com/xml/rss/middleeast.xml"),
]
RT_FEEDS = [
    ("RT — News",        "https://www.rt.com/rss/news/"),
    ("RT — Middle East", "https://www.rt.com/rss/middle-east/"),
]
REUTERS_FEEDS = [
    ("Reuters — World",       "https://feeds.reuters.com/reuters/worldNews"),
    ("Reuters — Google Proxy", "https://news.google.com/rss/search?q=reuters+iran+israel&hl=en"),
]

SENT_COLORS = {"Positive": "#2D9D5A", "Neutral": "#9E9E9E", "Negative": "#C0392B"}

TOPIC_COLORS = [
    "#1E6B9E", "#1C7293", "#8E44AD", "#C0392B",
    "#E67E22", "#D35400", "#27AE60", "#2C3E50",
]

LDA_TOPIC_LABELS = {
    0: "Nuclear Diplomacy & Sanctions",
    1: "US-Iran Political Tensions",
    2: "RT News / Russia-Framed Coverage",
    3: "Drone & Missile Strike Operations",
    4: "YouTube Public Commentary",
    5: "Polarised Social Media Reactions",
    6: "Military Strikes & Regional Escalation",
    7: "Energy Markets & Strait of Hormuz",
}

ANGLE_CONFIG = {
    "i — Military Operations":    {"topics": [3, 6]},
    "ii — Geopolitical Tensions": {"topics": [0, 1, 2]},
    "iii — Economic Impact":      {"topics": [7]},
    "iv — Media Narratives":      {"topics": [4, 5]},
    "v — Support for the War":    {"topics": list(range(8))},
}

# ─── SHARED UTILITIES ─────────────────────────────────────────────────────────

BASE_STOPWORDS   = set(stopwords.words("english"))
CUSTOM_STOPWORDS = {
    "said","says","told","reported","reporting","according","statement",
    "news","report","official","officials","government","added","noted",
    "stated","announced","confirmed","spokesperson","ministry","minister",
    "president","prime","war","conflict","attack","military","strike",
    "force","forces","country","nation","region","area","world","global",
    "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    "week","month","year","day","today","http","https","www","com","amp",
    "rt","via","video","watch","click","link","read","more","also",
    "new","get","make","use","one","two","three","four","five","six",
    "seven","eight","nine","ten","hundred","thousand","million",
}
NEGATION_WORDS  = {"not","no","never","nor","neither","n't","cannot","without"}
FINAL_STOPWORDS = (BASE_STOPWORDS | CUSTOM_STOPWORDS) - NEGATION_WORDS

lemmatizer = WordNetLemmatizer()
vader_analyzer = SentimentIntensityAnalyzer()


# Preprocessing steps
def step1_lowercase(t):          return t.lower()
def step2_remove_urls(t):
    t = re.sub(r"https?://\S+", " ", t)
    return re.sub(r"www\.\S+", " ", t)
def step3_remove_html(t):        return BeautifulSoup(t, "html.parser").get_text(separator=" ")
def step4_social_media(t):
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    return re.sub(r"\bRT\s+", " ", t)
def step5_special_chars(t):
    t = re.sub(r"[^a-zA-Z\s']", " ", t)
    t = re.sub(r"'s\b", " ", t)
    return re.sub(r"'", " ", t)
def step6_whitespace(t):         return re.sub(r"\s+", " ", t).strip()
def step7_tokenise(t):           return word_tokenize(t)
def step8_stopwords(tokens):     return [tok for tok in tokens if tok not in FINAL_STOPWORDS and len(tok) > 1]
def step9_lemmatise(tokens):     return [lemmatizer.lemmatize(tok, pos="v") for tok in tokens]
def step10_filter_short(tokens): return [tok for tok in tokens if len(tok) >= 2]

PIPELINE_STEPS = [
    ("1. Lowercase",           step1_lowercase),
    ("2. Remove URLs",         step2_remove_urls),
    ("3. Strip HTML",          step3_remove_html),
    ("4. Social media",        step4_social_media),
    ("5. Special characters",  step5_special_chars),
    ("6. Normalise whitespace",step6_whitespace),
]

def full_pipeline(text, return_tokens=False):
    if not isinstance(text, str) or not text.strip():
        return [] if return_tokens else ""
    text = step1_lowercase(text)
    text = step2_remove_urls(text)
    text = step3_remove_html(text)
    text = step4_social_media(text)
    text = step5_special_chars(text)
    text = step6_whitespace(text)
    tokens = step7_tokenise(text)
    tokens = step8_stopwords(tokens)
    tokens = step9_lemmatise(tokens)
    tokens = step10_filter_short(tokens)
    return tokens if return_tokens else " ".join(tokens)

def light_pipeline(text):
    if not isinstance(text, str): return ""
    text = step2_remove_urls(text)
    text = step3_remove_html(text)
    text = step4_social_media(text)
    return step6_whitespace(text)

def is_relevant(text):
    t = text.lower()
    core_terms = [
        'iran', 'israel', 'irgc', 'tehran', 'khamenei',
        'netanyahu', 'middle east', 'hormuz', 'nuclear',
        'missile', 'drone', 'sanction', 'hezbollah'
    ]
    matched = sum(1 for term in core_terms if term in t)
    return matched >= 2

def sanitise_feed(raw_bytes):
    text = raw_bytes.decode("utf-8", errors="replace")
    text = re.sub(r"[^\x09\x0A\x0D\x20-\uD7FF\uE000-\uFFFD]", "", text)
    return text.encode("utf-8")

def score_vader(text):
    try:    return vader_analyzer.polarity_scores(str(text))["compound"]
    except: return 0.0

def score_tb_polarity(text):
    try:    return TextBlob(str(text)).sentiment.polarity
    except: return 0.0

def classify_sentiment(score, pos=0.05, neg=-0.05):
    if score >= pos:  return "Positive"
    if score <= neg:  return "Negative"
    return "Neutral"

def load_best_corpus():
    """Load the most processed corpus available."""
    for path in [
        f"{DATA_DIR}/corpus_with_sentiment.csv",
        f"{DATA_DIR}/corpus_with_topics.csv",
        f"{DATA_DIR}/preprocessed_corpus.csv",
        f"{DATA_DIR}/raw_corpus.csv",
    ]:
        if os.path.exists(path):
            df = pd.read_csv(path, encoding="utf-8")
            if "text_clean" not in df.columns and "text" in df.columns:
                df["text_clean"] = df["text"].fillna("")
            return df
    return None


# ─── DATA COLLECTION HELPERS ──────────────────────────────────────────────────

def fetch_rss_articles(feeds, outlet_name, max_per_feed=25):
    """Generic RSS fetcher — used for Reuters and RT News."""
    records = []
    for feed_name, feed_url in feeds:
        try:
            resp  = requests.get(feed_url, headers=HEADERS, timeout=12)
            clean = sanitise_feed(resp.content)
            feed  = feedparser.parse(clean)
            for entry in feed.entries[:max_per_feed]:
                title   = entry.get("title", "")
                summary = entry.get("summary", "") or entry.get("description", "")
                link    = entry.get("link", "")
                date    = entry.get("published", "N/A")
                text    = f"{title}. {BeautifulSoup(summary, 'html.parser').get_text()}"
                if is_relevant(text):
                    records.append({
                        "outlet": outlet_name, "title": title, "text": text.strip(),
                        "text_type": "article", "publish_date": date, "url": link,
                        "collection_method": f"RSS ({feed_name})",
                        "collection_date": datetime.now().strftime("%Y-%m-%d"),
                    })
        except Exception as e:
            st.warning(f"{feed_name}: {e}")
    return records


def _scrape_full_article(url):
    """Extract full article text via newspaper3k with BeautifulSoup fallback."""
    try:
        from newspaper import Article as _Art
        a = _Art(url)
        a.download()
        a.parse()
        text  = a.text.strip()
        title = a.title.strip() if a.title else ""
        date  = str(a.publish_date) if a.publish_date else "N/A"
        if not text or len(text) < 150:
            resp  = requests.get(url, headers=HEADERS, timeout=12)
            soup  = BeautifulSoup(resp.text, "lxml")
            paras = soup.find_all("p")
            text  = " ".join(p.get_text().strip() for p in paras
                             if len(p.get_text().strip()) > 40)
            if not title:
                h1 = soup.find("h1")
                title = h1.get_text().strip() if h1 else ""
        if not text or len(text) < 100:
            return None
        return {"title": title, "text": text[:4000], "publish_date": date, "url": url}
    except Exception:
        return None


def _make_article_record(outlet, url, art, method):
    return {
        "outlet": outlet, "title": art["title"], "text": art["text"],
        "text_type": "article", "publish_date": art["publish_date"], "url": url,
        "collection_method": method,
        "collection_date": datetime.now().strftime("%Y-%m-%d"),
    }


def fetch_bbc(max_per_feed=60, _max_items=None):
    """BBC — RSS only. Search pages require JS and return empty results."""
    records, seen, bbc_urls = [], set(), []
    for feed_name, feed_url in BBC_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=12)
            feed = feedparser.parse(sanitise_feed(resp.content))
            for entry in feed.entries[:max_per_feed]:
                url = entry.get("link", "")
                if url and url not in seen:
                    seen.add(url)
                    bbc_urls.append(url)
        except Exception as e:
            st.warning(f"BBC RSS '{feed_name}': {e}")
    bbc_urls = [
        u for u in bbc_urls
        if not any(x in u for x in ["/sport/", "/weather/", "/live/", "/av/"])
        and ("bbc.co.uk" in u or "bbc.com" in u)
    ]
    for url in bbc_urls:
        art = _scrape_full_article(url)
        if art:
            records.append(_make_article_record("BBC News", url, art, "RSS + newspaper3k"))
        time.sleep(1.5)
    return records


def fetch_aljazeera(max_per_feed=60, _max_items=None):
    """Al Jazeera — RSS only. Middle East feed returns 404; All feed used."""
    records, seen, aj_urls = [], set(), []
    for feed_name, feed_url in AJ_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=12)
            feed = feedparser.parse(sanitise_feed(resp.content))
            for entry in feed.entries[:max_per_feed]:
                url = entry.get("link", "")
                if url and url not in seen and "aljazeera.com" in url:
                    seen.add(url)
                    aj_urls.append(url)
        except Exception as e:
            st.warning(f"AJ RSS '{feed_name}': {e}")
    aj_urls = [
        u for u in aj_urls
        if not any(x in u for x in ["/tag/", "/program/", "/where/", "/features/"])
    ]
    for url in aj_urls:
        art = _scrape_full_article(url)
        if art:
            records.append(_make_article_record("Al Jazeera", url, art, "RSS + newspaper3k"))
        time.sleep(1.5)
    return records


def _scrape_full_article(url):
    """Extract full article text via newspaper3k with BeautifulSoup fallback."""
    try:
        from newspaper import Article as _Art
        a = _Art(url)
        a.download()
        a.parse()
        text  = a.text.strip()
        title = a.title.strip() if a.title else ""
        date  = str(a.publish_date) if a.publish_date else "N/A"
        if not text or len(text) < 150:
            resp  = requests.get(url, headers=HEADERS, timeout=12)
            soup  = BeautifulSoup(resp.text, "lxml")
            paras = soup.find_all("p")
            text  = " ".join(p.get_text().strip() for p in paras
                             if len(p.get_text().strip()) > 40)
            if not title:
                h1 = soup.find("h1")
                title = h1.get_text().strip() if h1 else ""
        if not text or len(text) < 100:
            return None
        return {"title": title, "text": text[:4000], "publish_date": date, "url": url}
    except Exception:
        return None


def _make_article_record(outlet, url, art, method):
    """Build a standardised article record dict."""
    return {
        "outlet": outlet, "title": art["title"], "text": art["text"],
        "text_type": "article", "publish_date": art["publish_date"], "url": url,
        "collection_method": method,
        "collection_date": datetime.now().strftime("%Y-%m-%d"),
    }


def fetch_bbc(max_per_keyword=10, max_rss=50):
    """
    Dual-strategy BBC collector.
    Step 1: Keyword search pages — results pre-filtered by topic.
    Step 2: RSS sweep for articles not surfaced by search.
    Chrome User-Agent required — BBC blocks generic bot strings.
    """
    from urllib.parse import quote_plus as _qp
    records, seen = [], set()
    for kw in SEARCH_KEYWORDS:
        try:
            resp = requests.get(
                f"https://www.bbc.co.uk/search?q={_qp(kw)}&d=NEWS_PS",
                headers=HEADERS, timeout=15,
            )
            soup  = BeautifulSoup(resp.text, "html.parser")
            links = list(set(
                l["href"] for l in soup.find_all("a", href=True)
                if "/news/" in l["href"]
                and l["href"].startswith("https://www.bbc.co.uk/news/")
            ))[:max_per_keyword]
            for link in links:
                if link in seen:
                    continue
                seen.add(link)
                art = _scrape_full_article(link)
                if art:
                    records.append(_make_article_record(
                        "BBC News", link, art, "Keyword search + newspaper3k"))
                time.sleep(1.5)
        except Exception as e:
            st.warning(f"BBC search '{kw}': {e}")
    for feed_name, feed_url in BBC_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=12)
            feed = feedparser.parse(sanitise_feed(resp.content))
            for entry in feed.entries[:max_rss]:
                url = entry.get("link", "")
                if not url or url in seen:
                    continue
                if any(x in url for x in ["/sport/", "/weather/", "/live/", "/av/"]):
                    continue
                seen.add(url)
                art = _scrape_full_article(url)
                if art:
                    records.append(_make_article_record(
                        "BBC News", url, art, f"RSS sweep ({feed_name})"))
                time.sleep(1.5)
        except Exception as e:
            st.warning(f"BBC RSS '{feed_name}': {e}")
    return records


def fetch_aljazeera(max_per_keyword=10, max_rss=50):
    """
    Dual-strategy Al Jazeera collector.
    Step 1: Keyword search pages.
    Step 2: RSS sweep.
    """
    from urllib.parse import quote_plus as _qp
    records, seen = [], set()
    for kw in SEARCH_KEYWORDS:
        try:
            resp  = requests.get(
                f"https://www.aljazeera.com/search/{_qp(kw)}",
                headers=HEADERS, timeout=15,
            )
            soup  = BeautifulSoup(resp.text, "html.parser")
            links = []
            for l in soup.find_all("a", href=True):
                href = l["href"]
                if "/news/" in href or "/opinions/" in href:
                    full = ("https://www.aljazeera.com" + href
                            if href.startswith("/") else href)
                    if "aljazeera.com" in full:
                        links.append(full)
            for link in list(set(links))[:max_per_keyword]:
                if link in seen:
                    continue
                seen.add(link)
                art = _scrape_full_article(link)
                if art:
                    records.append(_make_article_record(
                        "Al Jazeera", link, art, "Keyword search + newspaper3k"))
                time.sleep(1.5)
        except Exception as e:
            st.warning(f"AJ search '{kw}': {e}")
    for feed_name, feed_url in AJ_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=12)
            feed = feedparser.parse(sanitise_feed(resp.content))
            for entry in feed.entries[:max_rss]:
                url = entry.get("link", "")
                if not url or url in seen or "aljazeera.com" not in url:
                    continue
                if any(x in url for x in ["/tag/", "/program/", "/features/"]):
                    continue
                seen.add(url)
                art = _scrape_full_article(url)
                if art:
                    records.append(_make_article_record(
                        "Al Jazeera", url, art, f"RSS sweep ({feed_name})"))
                time.sleep(1.5)
        except Exception as e:
            st.warning(f"AJ RSS '{feed_name}': {e}")
    return records


def fetch_guardian(api_key, keywords, max_per_kw=20):
    records, seen = [], set()
    for kw in keywords[:5]:
        try:
            resp = requests.get(
                "https://content.guardianapis.com/search",
                params={"q": kw, "api-key": api_key,
                        "show-fields": "bodyText,byline",
                        "page-size": max_per_kw, "order-by": "relevance"},
                timeout=15,
            )
            data = resp.json()
            if data.get("response", {}).get("status") != "ok":
                continue
            for art in data["response"]["results"]:
                url = art.get("webUrl", "")
                if url in seen: continue
                seen.add(url)
                body = art.get("fields", {}).get("bodyText", "") or art.get("webTitle", "")
                records.append({
                    "outlet": "The Guardian", "title": art.get("webTitle", ""),
                    "text": body[:3000], "text_type": "article",
                    "publish_date": art.get("webPublicationDate", "N/A"),
                    "url": url, "collection_method": "Guardian Open API",
                    "collection_date": datetime.now().strftime("%Y-%m-%d"),
                })
            time.sleep(0.3)
        except Exception as e:
            st.warning(f"Guardian '{kw}': {e}")
    return records

def fetch_newsapi(api_key, keywords, max_per_kw=20):
    records, seen = [], set()
    for kw in keywords[:3]:
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={"q": kw, "language": "en", "sortBy": "relevancy",
                        "pageSize": max_per_kw, "apiKey": api_key},
                timeout=15,
            )
            data = resp.json()
            if data.get("status") != "ok": continue
            for art in data.get("articles", []):
                url, title = art.get("url", ""), art.get("title", "")
                if url in seen or "[Removed]" in str(title): continue
                seen.add(url)
                desc = art.get("description", "") or ""
                if is_relevant(f"{title} {desc}"):
                    records.append({
                        "outlet": f"NewsAPI / {art.get('source',{}).get('name','?')}",
                        "title": title, "text": f"{title}. {desc}".strip(),
                        "text_type": "headline",
                        "publish_date": art.get("publishedAt", "N/A"),
                        "url": url, "collection_method": "NewsAPI /everything",
                        "collection_date": datetime.now().strftime("%Y-%m-%d"),
                    })
            time.sleep(0.3)
        except Exception as e:
            st.warning(f"NewsAPI '{kw}': {e}")
    return records


YT_CHANNELS = {
    "BBC News":           "UCnUYZLuoy1rq1aVMwx4aTzw",
    "Al Jazeera English": "UCNye-wNBqNL5ZzHSJj3l8Bg",
    "Reuters":            "UChqUTb7kYRX8-EiaN3XFrSQ",
    "DW News":            "UCknLrEdhRCp1aegoMqRaCZg",
    "CNN":                "UCupvZG-5ko_eiXAupbDfxWw",
    "Fox News":           "UCXIJgqnII2ZOINSWNf17Ufw",
}

def fetch_youtube_comments(api_key, channels, query, max_videos=5, max_comments=150, date_from="2025-01-01"):
    try:
        from googleapiclient.discovery import build
    except ImportError:
        st.error("google-api-python-client not installed. Run: pip install google-api-python-client")
        return []

    yt = build("youtube", "v3", developerKey=api_key)
    published_after  = f"{date_from}T00:00:00Z"
    published_before = datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    all_records = []
    collection_date = datetime.now().strftime("%Y-%m-%d")

    for channel_name, channel_id in channels.items():
        st.write(f"  Searching videos for **{channel_name}**…")
        try:
            resp = yt.search().list(
                part="snippet", q=query, type="video", channelId=channel_id,
                maxResults=max_videos, relevanceLanguage="en", order="relevance",
                publishedAfter=published_after, publishedBefore=published_before,
            ).execute()
            videos = [(i["id"]["videoId"], i["snippet"]["title"])
                      for i in resp.get("items", []) if i["id"].get("videoId")]
        except Exception as e:
            st.warning(f"{channel_name} search: {e}")
            videos = []

        if not videos:
            try:
                resp = yt.search().list(
                    part="snippet", q=f"{channel_name} {query}", type="video",
                    maxResults=max_videos, relevanceLanguage="en", order="relevance",
                    publishedAfter=published_after, publishedBefore=published_before,
                ).execute()
                videos = [(i["id"]["videoId"], i["snippet"]["title"])
                          for i in resp.get("items", []) if i["id"].get("videoId")]
            except Exception as e:
                st.warning(f"{channel_name} fallback search: {e}")

        for video_id, video_title in videos:
            comments, page_token = [], None
            while len(comments) < max_comments:
                try:
                    params = dict(part="snippet", videoId=video_id, textFormat="plainText",
                                  maxResults=min(100, max_comments - len(comments)),
                                  order="relevance")
                    if page_token:
                        params["pageToken"] = page_token
                    cr = yt.commentThreads().list(**params).execute()
                    for item in cr.get("items", []):
                        snip = item["snippet"]["topLevelComment"]["snippet"]
                        text = snip.get("textDisplay", "").strip()
                        if len(text) >= 10:
                            comments.append({
                                "outlet": f"YouTube / {channel_name}",
                                "title": "", "text": text,
                                "text_type": "youtube_comment",
                                "publish_date": snip.get("publishedAt", "N/A"),
                                "url": f"https://youtube.com/watch?v={video_id}",
                                "collection_method": "YouTube Data API v3",
                                "collection_date": collection_date,
                                "video_title": video_title,
                                "channel": channel_name,
                                "likes": snip.get("likeCount", 0),
                                "reply_count": item["snippet"].get("totalReplyCount", 0),
                            })
                    page_token = cr.get("nextPageToken")
                    if not page_token:
                        break
                except Exception:
                    break
            all_records.extend(comments)
        time.sleep(0.2)

    return all_records


# ─── LDA ──────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def train_lda(texts_tuple, n_topics, max_iter, min_df, max_df, max_features, seed):
    texts = list(texts_tuple)
    vec = CountVectorizer(
        min_df=min_df, max_df=max_df,
        max_features=max_features, ngram_range=(1, 2),
    )
    dtm = vec.fit_transform(texts)
    lda = LatentDirichletAllocation(
        n_components=n_topics, max_iter=max_iter,
        learning_method="online", random_state=seed,
        doc_topic_prior=0.1, topic_word_prior=0.01,
    )
    lda.fit(dtm)
    return lda, vec, dtm

def get_top_keywords(lda, feature_names, n_top=10):
    return {
        i: [(feature_names[j], round(comp[j], 2)) for j in comp.argsort()[::-1][:n_top]]
        for i, comp in enumerate(lda.components_)
    }


# ─── CHART HELPERS ────────────────────────────────────────────────────────────

def plot_sentiment_angle(df_sub, angle_name):
    if df_sub.empty or "vader_compound" not in df_sub.columns:
        st.warning("No documents matched this filter — run scoring first.")
        return
    oc = "outlet_short" if "outlet_short" in df_sub.columns else "outlet"
    outlet_vader = df_sub.groupby(oc)["vader_compound"].mean().sort_values()
    class_dist   = df_sub.groupby([oc, "vader_class"]).size().unstack(fill_value=0)
    class_pct    = class_dist.div(class_dist.sum(axis=1), axis=0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(outlet_vader) * 0.56)))
    colors = [SENT_COLORS["Negative"] if v < 0 else SENT_COLORS["Positive"]
               for v in outlet_vader.values]
    bars = axes[0].barh(outlet_vader.index, outlet_vader.values,
                         color=colors, edgecolor="white", height=0.6, alpha=0.85)
    axes[0].axvline(0, color="black", lw=0.8, ls="--", alpha=0.4)
    for bar, val in zip(bars, outlet_vader.values):
        axes[0].text(val + (0.005 if val >= 0 else -0.005),
                     bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center",
                     ha="left" if val >= 0 else "right", fontsize=8)
    axes[0].set_xlabel("Avg VADER Compound Score")
    axes[0].set_title(f"{angle_name}\nAverage Sentiment by Outlet", fontweight="bold", fontsize=10)
    axes[0].tick_params(axis="y", labelsize=8)

    cols_order  = [c for c in ["Positive", "Neutral", "Negative"] if c in class_pct.columns]
    plot_colors = [SENT_COLORS[c] for c in cols_order]
    class_pct[cols_order].plot(kind="barh", stacked=True, ax=axes[1],
                                color=plot_colors, edgecolor="white", width=0.6, alpha=0.85)
    axes[1].set_xlabel("% of documents")
    axes[1].set_title(f"{angle_name}\nSentiment Class Distribution", fontweight="bold", fontsize=10)
    axes[1].legend(title="Sentiment", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    axes[1].tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def plot_cross_outlet(df_s):
    oc = "outlet_short" if "outlet_short" in df_s.columns else "outlet"
    summary    = df_s.groupby(oc).agg(
        avg_vader=("vader_compound", "mean"),
        avg_tb=("tb_polarity", "mean"),
    ).sort_values("avg_vader")
    class_dist = df_s.groupby([oc, "vader_class"]).size().unstack(fill_value=0)
    class_pct  = class_dist.div(class_dist.sum(axis=1), axis=0) * 100

    fig, axes = plt.subplots(1, 3, figsize=(18, max(5, len(summary) * 0.6)))
    for ax_i, col_key, title in [
        (0, "avg_vader", "VADER Sentiment by Outlet"),
        (1, "avg_tb",    "TextBlob Sentiment by Outlet"),
    ]:
        vals   = summary[col_key]
        colors = [SENT_COLORS["Negative"] if v < 0 else SENT_COLORS["Positive"] for v in vals]
        bars   = axes[ax_i].barh(summary.index, vals, color=colors, edgecolor="white", height=0.6)
        axes[ax_i].axvline(0, color="black", lw=0.8, ls="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            axes[ax_i].text(val + (0.003 if val >= 0 else -0.003),
                             bar.get_y() + bar.get_height() / 2,
                             f"{val:.3f}", va="center",
                             ha="left" if val >= 0 else "right", fontsize=7)
        axes[ax_i].set_xlabel("Score")
        axes[ax_i].set_title(title, fontweight="bold", fontsize=10)
        axes[ax_i].tick_params(axis="y", labelsize=7)
        if ax_i == 1: axes[ax_i].set_yticklabels([])

    cols_order  = [c for c in ["Positive", "Neutral", "Negative"] if c in class_pct.columns]
    class_pct[cols_order].reindex(summary.index).plot(
        kind="barh", stacked=True, ax=axes[2],
        color=[SENT_COLORS[c] for c in cols_order], edgecolor="white", width=0.6,
    )
    axes[2].set_xlabel("% of documents")
    axes[2].set_title("Sentiment Class Distribution", fontweight="bold", fontsize=10)
    axes[2].legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    axes[2].set_yticklabels([])
    plt.suptitle("Cross-Outlet Sentiment Comparison — Full Corpus",
                  fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("###  NLP Conflict Analysis")
    st.markdown(
        "<small style='color:#8BAED4'>US/Israel-Iran War Coverage<br>"
        "International News &amp; Social Media</small>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        [
 " Overview",
 " Part A — Data Collection",
 " Part B — Preprocessing",
 " Part C — Topic Modeling",
 " Part D — Sentiment Analysis",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

if "Overview" in page:
    st.title("NLP Project — Sentiment Analysis & Topic Modeling")
    st.markdown(
        "<p style='color:#3D4E7A;font-size:1.05rem'>"
        "US/Israel-Iran War Coverage · International News &amp; Social Media</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Stat row — computed from actual data
    _ov_df = load_best_corpus()
    if _ov_df is not None:
        _total     = len(_ov_df)
        _outlets   = _ov_df["outlet"].nunique()
        _yt        = int((_ov_df.get("text_type", pd.Series(dtype=str)) == "youtube_comment").sum())
        _guardian  = int((_ov_df["outlet"] == "The Guardian").sum())
    else:
        _total, _outlets, _yt, _guardian = 0, 0, 0, 0
    _lda_n = len(LDA_TOPIC_LABELS)
    for col, (num, label) in zip(
        st.columns(5),
        [(f"{_total:,}","Records Collected"),(f"{_outlets:,}","Outlet Sub-types"),
         (f"{_yt:,}","YouTube Comments"),(f"{_guardian:,}","Guardian Articles"),(f"{_lda_n}","LDA Topics")],
    ):
        col.markdown(
            f"<div class='stat-box'><div class='stat-number'>{num}</div>"
            f"<div class='stat-label'>{label}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns([1.1, 0.9])

    with col_l:
        st.markdown("<div class='section-header'>Outlets Covered</div>", unsafe_allow_html=True)
        outlet_rows = [
            ("BBC News",        "#1E2761", "RSS + Newspaper3k"),
            ("Al Jazeera",      "#1C7293", "RSS + Newspaper3k"),
            ("Reuters",         "#2D9D5A", "RSS fallback chain"),
            ("RT News",         "#C0392B", "RSS + XML sanitisation"),
            ("The Guardian",    "#8E44AD", "Open API — full body text"),
            ("NewsAPI",         "#E67E22", "REST API — 30-day limit"),
            ("YouTube (6 ch.)", "#1E2761", "Data API v3"),
        ]
        c1, c2 = st.columns(2)
        for i, (name, color, method) in enumerate(outlet_rows):
            (c1 if i % 2 == 0 else c2).markdown(
                f"<div class='card' style='padding:0.65rem 1rem;margin-bottom:0.45rem'>"
                f"<span style='color:{color};font-weight:600'>{name}</span>"
                f"<br><small style='color:#888'>{method}</small></div>",
                unsafe_allow_html=True,
            )

    with col_r:
        st.markdown("<div class='section-header'>Four-Part Pipeline</div>", unsafe_allow_html=True)
        for tag, title, color, desc in [
            ("Part A", "Data Collection",    "#F0A500", f"{_total:,} records · {_outlets} outlet sub-types"),
            ("Part B", "Preprocessing",      "#1C7293", "10-step pipeline · 3 output formats"),
            ("Part C", "Topic Modeling",     "#2D9D5A", "LDA 8 topics + BERTopic comparison"),
            ("Part D", "Sentiment Analysis", "#8E44AD", "VADER + TextBlob · 5 analytical angles"),
        ]:
            st.markdown(
                f"<div class='card' style='display:flex;align-items:center;gap:14px;padding:0.85rem 1.1rem'>"
                f"<div style='background:{color};color:white;border-radius:8px;"
                f"padding:6px 12px;font-weight:700;font-size:0.85rem;white-space:nowrap'>{tag}</div>"
                f"<div><div style='font-weight:600;color:#1E2761'>{title}</div>"
                f"<div style='font-size:0.82rem;color:#6b7280'>{desc}</div></div></div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div class='section-header'>Tech Stack</div>", unsafe_allow_html=True)
        st.markdown(
            " ".join(
                f"<span class='tag'>{t}</span>"
                for t in ["Python 3.13","NLTK","scikit-learn","BERTopic","VADER",
                           "TextBlob","feedparser","Newspaper3k","YouTube API","Guardian API"]
            ),
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATA COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════

elif "Collection" in page:
    st.title("Part A — Data Collection")
    st.markdown(
        "<p style='color:#3D4E7A'>Collect news articles from BBC, Al Jazeera, Reuters, "
        "RT News, The Guardian, and NewsAPI.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-header'>Collection Methods Overview</div>", unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame([
            ["BBC News",       "Keyword search + RSS sweep",     "Chrome User-Agent; results pre-filtered by topic"],
            ["Al Jazeera",     "Keyword search + RSS sweep",     "Search pages bypass JS-rendering limitation"],
            ["Reuters",        "RSS with 4-URL fallback chain",  "feeds.reuters.com blocked — Google News fallback"],
            ["RT News",        "RSS with XML byte sanitisation", "Malformed XML stripped before parsing"],
            ["The Guardian",   "Guardian Open API",              "Full article body text — best quality"],
            ["NewsAPI",        "REST /everything endpoint",      "Free tier: last 30 days only"],
            ["YouTube (6 ch.)","YouTube Data API v3",            "BBC, AJ, Reuters, DW, CNN, Fox — date-filtered"],
            ["Twitter/X",      "Not collected",                  "Paid API $100/month"],
            ["Facebook",       "Not collected",                  "Meta app review required"],
        ], columns=["Outlet", "Method", "Notes"]),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")
    guardian_key = GUARDIAN_KEY
    newsapi_key  = NEWSAPI_KEY
    yt_key       = YT_API_KEY
    max_items    = st.slider("Max items per feed / keyword", 5, 50, 20)

    st.markdown("<div class='section-header'>Select Sources</div>", unsafe_allow_html=True)
    ca, cb, cc = st.columns(3)
    run_bbc      = ca.checkbox("BBC News",    value=True,  key="chk_bbc")
    run_aj       = ca.checkbox("Al Jazeera",  value=True,  key="chk_aj")
    run_reuters  = cb.checkbox("Reuters",     value=True,  key="chk_reuters")
    run_rt       = cb.checkbox("RT News",     value=False, key="chk_rt")
    run_guardian = cc.checkbox("The Guardian",value=True,  key="chk_guardian")
    run_newsapi  = cc.checkbox("NewsAPI",     value=False, key="chk_newsapi")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>YouTube Comments Collection</div>", unsafe_allow_html=True)
    yt_c1, yt_c2 = st.columns(2)
    yt_query      = yt_c1.text_input("Search query", value="Israel Iran war", key="yt_query")
    yt_date_from  = yt_c1.text_input("Published after (YYYY-MM-DD)", value="2025-01-01", key="yt_date")
    yt_max_videos = yt_c2.slider("Max videos per channel", 1, 20, 5, key="yt_vids")
    yt_max_comms  = yt_c2.slider("Max comments per video", 10, 300, 150, key="yt_comms")

    yt_ch_cols = st.columns(6)
    yt_selected = {
        name: col.checkbox(name, value=True, key=f"yt_ch_{name}")
        for col, name in zip(yt_ch_cols, YT_CHANNELS.keys())
    }

    bt1, bt2 = st.columns(2)
    run_news_btn = bt1.button("▶  Run News Collection")
    run_yt_btn   = bt2.button("▶  Collect YouTube Comments")

    if run_news_btn:
        all_records = []
        steps = sum([run_bbc, run_aj, run_reuters, run_rt, run_guardian, run_newsapi])
        if steps == 0:
            st.warning("Select at least one source.")
        else:
            prog, status, done = st.progress(0), st.empty(), 0
            sources = [
                (run_bbc,      "BBC News",    lambda: fetch_bbc()),
                (run_aj,       "Al Jazeera",  lambda: fetch_aljazeera()),
                (run_reuters,  "Reuters",     lambda: fetch_rss_articles(REUTERS_FEEDS,    "Reuters",     max_items)),
                (run_rt,       "RT News",     lambda: fetch_rss_articles(RT_FEEDS,         "RT News",     max_items)),
                (run_guardian, "The Guardian",lambda: fetch_guardian(guardian_key, SEARCH_KEYWORDS[:5], max_items)),
                (run_newsapi,  "NewsAPI",     lambda: fetch_newsapi(newsapi_key,  SEARCH_KEYWORDS[:3], max_items)),
            ]
            for enabled, name, fn in sources:
                if not enabled: continue
                status.info(f"Collecting {name}…")
                recs = fn()
                all_records.extend(recs)
                done += 1
                prog.progress(done / steps)
                st.success(f"{name}: {len(recs)} records")
            status.empty()

            if all_records:
                df = pd.DataFrame(all_records).drop_duplicates(subset=["text"]).reset_index(drop=True)
                df.to_csv(f"{DATA_DIR}/raw_corpus.csv", index=False, encoding="utf-8")
                st.markdown("---")
                st.markdown("<div class='section-header'>Results</div>", unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Records",  len(df))
                m2.metric("Unique Outlets", df["outlet"].nunique())
                m3.metric("Saved to",       f"{DATA_DIR}/raw_corpus.csv")
                st.dataframe(df[["outlet","title","publish_date","text_type"]], use_container_width=True, hide_index=True)
                st.download_button("⬇  Download raw_corpus.csv",
                    df.to_csv(index=False).encode("utf-8"), "raw_corpus.csv", "text/csv")
            else:
                st.warning("No records collected — check API keys and network.")

    elif run_yt_btn:
        channels_to_run = {k: v for k, v in YT_CHANNELS.items() if yt_selected.get(k)}
        if not channels_to_run:
            st.warning("Select at least one channel.")
        elif not yt_key.strip():
            st.warning("YouTube API key not configured.")
        else:
            with st.spinner("Collecting YouTube comments…"):
                yt_records = fetch_youtube_comments(
                    yt_key, channels_to_run, yt_query,
                    max_videos=yt_max_videos,
                    max_comments=yt_max_comms,
                    date_from=yt_date_from,
                )
            if yt_records:
                yt_df = pd.DataFrame(yt_records).drop_duplicates(subset=["text"]).reset_index(drop=True)
                existing_path = f"{DATA_DIR}/raw_corpus.csv"
                if os.path.exists(existing_path):
                    existing = pd.read_csv(existing_path)
                    merged = pd.concat([existing, yt_df], ignore_index=True).drop_duplicates(subset=["text"])
                    merged.to_csv(existing_path, index=False, encoding="utf-8")
                    st.success(f"Added {len(yt_df)} YouTube comments → corpus now {len(merged)} records.")
                else:
                    yt_df.to_csv(existing_path, index=False, encoding="utf-8")
                    st.success(f"Collected {len(yt_df)} YouTube comments saved to raw_corpus.csv.")
                st.dataframe(yt_df[["outlet","video_title","publish_date","text"]].head(20),
                             use_container_width=True, hide_index=True)
                st.download_button("⬇  Download YouTube comments",
                    yt_df.to_csv(index=False).encode("utf-8"), "youtube_comments.csv", "text/csv")
            else:
                st.warning("No comments collected — check API key, quota, and network.")

    elif os.path.exists(f"{DATA_DIR}/raw_corpus.csv"):
        df = pd.read_csv(f"{DATA_DIR}/raw_corpus.csv")
        st.info(f"Existing corpus: {len(df)} records.")
        st.dataframe(df[["outlet","title","publish_date","text_type"]].head(30),
                     use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("<div class='section-header'>Challenges Encountered</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    challenges = [
        ("JavaScript Rendering",   "BBC/AJ return empty HTML to static scrapers. Fixed: keyword search scraping with Chrome User-Agent (pre-filters results by topic) + RSS sweep.", "left",  "#F0A500"),
        ("Reuters Domain Block",   "feeds.reuters.com blocked on collection network. Fixed via 4-URL fallback chain.",            "right", "#C0392B"),
        ("RT XML Malformation",    "RT feeds contain illegal XML 1.0 bytes. Fixed by sanitising raw bytes before parsing.",       "left",  "#E67E22"),
        ("API Paywalls",           "Twitter/X ($100/month), Facebook (app review), Reddit (phone verification) — inaccessible.", "right", "#8E44AD"),
        ("NewsAPI Free Tier",      "Restricted to last 30 days — older conflict coverage unavailable.",                          "left",  "#1C7293"),
        ("Translation Needed",     "RT News publishes Arabic/Russian. deep_translator used for translation.",                    "right", "#2D9D5A"),
    ]
    for title, body, side, accent in challenges:
        (c1 if side == "left" else c2).markdown(
            f"<div style='background:#1E2761;border-radius:10px;padding:1rem 1.2rem;"
            f"margin-bottom:0.7rem;border-left:4px solid {accent}'>"
            f"<div style='color:{accent};font-weight:700;font-size:0.9rem;margin-bottom:0.4rem'>{title}</div>"
            f"<div style='color:#CADCFC;font-size:0.85rem;line-height:1.5'>{body}</div></div>",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

elif "Preprocessing" in page:
    st.title("Part B — Text Preprocessing")
    st.markdown(
        "<p style='color:#3D4E7A'>A 10-step pipeline converting raw scraped text "
        "into clean input for LDA and sentiment analysis.</p>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["Live Demo", "Run on Corpus", "Stopword Explorer"])

    # ── Live Demo ─────────────────────────────────────────────
    with tab1:
        st.markdown("<div class='section-header'>Trace Any Text Through All 10 Steps</div>",
                    unsafe_allow_html=True)
        default_text = (
            "BREAKING: Iran launched 200+ drones & missiles at Israel overnight!!! "
            "@BBCNews reports ALL were intercepted. #IranAttack https://t.co/example123 "
            "<b>The world is watching</b>. Isn't this escalation the West's fault? RT @user"
        )
        raw_text = st.text_area("Enter text:", value=default_text, height=100)

        if st.button("▶  Run Pipeline Trace"):
            st.markdown("---")
            st.markdown(f"**Original:** `{raw_text[:150]}`")
            current = raw_text
            for step_name, fn in PIPELINE_STEPS:
                current = fn(current)
                st.markdown(
                    f"<div class='card' style='padding:0.65rem 1rem;margin-bottom:0.35rem'>"
                    f"<span style='color:#1E2761;font-weight:600'>{step_name}</span><br>"
                    f"<code style='font-size:0.82rem;color:#333'>{str(current)[:180]}</code></div>",
                    unsafe_allow_html=True,
                )
            tokens = step7_tokenise(current)
            for step_name, fn in [
                ("7. Tokenise",        step8_stopwords),
                ("8. Remove stopwords",step9_lemmatise),
                ("9. Lemmatise",       step10_filter_short),
                ("10. Filter short",   None),
            ]:
                if step_name == "7. Tokenise":
                    tokens = step7_tokenise(current)
                elif step_name == "8. Remove stopwords":
                    tokens = step8_stopwords(tokens)
                elif step_name == "9. Lemmatise":
                    tokens = step9_lemmatise(tokens)
                else:
                    tokens = step10_filter_short(tokens)
                st.markdown(
                    f"<div class='card' style='padding:0.65rem 1rem;margin-bottom:0.35rem'>"
                    f"<span style='color:#1E2761;font-weight:600'>{step_name}</span><br>"
                    f"<code style='font-size:0.82rem;color:#333'>{str(tokens[:20])}</code></div>",
                    unsafe_allow_html=True,
                )
            st.success(f" Final: **{' '.join(tokens[:20])}**")

        st.markdown("---")
        st.markdown("<div class='section-header'>Three Output Columns</div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.markdown("<div class='card-dark'><strong>text_clean</strong><br><small>"
                    "Full 10 steps · joined string<br><br>"
                    "→ LDA topic modeling<br>→ Supervised ML classifiers</small></div>",
                    unsafe_allow_html=True)
        c2.markdown("<div class='card-dark' style='border-top:4px solid #2D9D5A'><strong>tokens</strong><br><small>"
                    "Full 10 steps · Python list<br><br>"
                    "→ Word clouds<br>→ N-gram analysis<br>→ LDA vocabulary</small></div>",
                    unsafe_allow_html=True)
        c3.markdown("<div class='card-dark' style='border-top:4px solid #1C7293'><strong>text_light</strong><br><small>"
                    "Steps 2,3,4,6 only<br>Preserves punctuation + negation<br><br>"
                    "→ VADER sentiment<br>→ TextBlob polarity</small></div>",
                    unsafe_allow_html=True)

    # ── Run on Corpus ─────────────────────────────────────────
    with tab2:
        corpus_path = f"{DATA_DIR}/raw_corpus.csv"
        if not os.path.exists(corpus_path):
            st.warning("No corpus found. Run Part A first.")
        else:
            df = pd.read_csv(corpus_path, encoding="utf-8")
            st.info(f"Corpus loaded: **{len(df)} records** from {df['outlet'].nunique()} outlets.")

            if st.button("▶  Run Preprocessing Pipeline"):
                with st.spinner("Processing all documents…"):
                    df["text_clean"]  = df["text"].apply(lambda x: full_pipeline(x, False))
                    df["tokens"]      = df["text"].apply(lambda x: full_pipeline(x, True))
                    df["text_light"]  = df["text"].apply(light_pipeline)
                    df["token_count"] = df["tokens"].apply(len)
                    df = df[df["token_count"] >= 3].reset_index(drop=True)
                    df["tokens_str"]  = df["tokens"].apply(lambda t: " | ".join(t))
                    df_save = df.drop(columns=["tokens"])
                    df_save.to_csv(f"{DATA_DIR}/preprocessed_corpus.csv", index=False)

                st.success("Preprocessing complete!")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Records after cleaning", len(df))
                m2.metric("Avg tokens / doc",        f"{df['token_count'].mean():.1f}")
                m3.metric("Max tokens",               df["token_count"].max())
                all_toks = [t for tl in df["tokens"] for t in tl]
                m4.metric("Unique vocabulary",        f"{len(set(all_toks)):,}")

                fig, ax = plt.subplots(figsize=(8, 3))
                ax.hist(df["token_count"], bins=25, color="#1E2761", edgecolor="white", alpha=0.85)
                ax.axvline(df["token_count"].mean(), color="#F0A500", ls="--",
                            label=f"Mean: {df['token_count'].mean():.1f}")
                ax.set_xlabel("Token Count"); ax.set_ylabel("Documents")
                ax.set_title("Document Length After Preprocessing"); ax.legend()
                fig.tight_layout(); st.pyplot(fig); plt.close()

                st.dataframe(df[["outlet","publish_date","token_count","text_clean"]].head(20),
                              use_container_width=True, hide_index=True)
                st.download_button("⬇  Download preprocessed_corpus.csv",
                    df_save.to_csv(index=False).encode("utf-8"),
                    "preprocessed_corpus.csv", "text/csv")

            elif os.path.exists(f"{DATA_DIR}/preprocessed_corpus.csv"):
                df_pre = pd.read_csv(f"{DATA_DIR}/preprocessed_corpus.csv")
                st.info(f"Preprocessed corpus ready: {len(df_pre)} records.")
                st.dataframe(df_pre[["outlet","token_count","text_clean"]].head(15),
                              use_container_width=True, hide_index=True)

    # ── Stopword Explorer ─────────────────────────────────────
    with tab3:
        c1, c2, c3, c4 = st.columns(4)
        for col, num, label, bg in [
            (c1, len(BASE_STOPWORDS),   "NLTK Base",       "#1E2761"),
            (c2, f"+{len(CUSTOM_STOPWORDS)}", "Custom Domain", "#F0A500"),
            (c3, f"−{len(NEGATION_WORDS)}",  "Negation Kept",  "#C0392B"),
            (c4, f"={len(FINAL_STOPWORDS)}",  "Final List",     "#2D9D5A"),
        ]:
            col.markdown(
                f"<div class='stat-box' style='background:{bg}'>"
                f"<div class='stat-number' style='color:white'>{num}</div>"
                f"<div class='stat-label'>{label}</div></div>",
                unsafe_allow_html=True,
            )

        st.warning(
 " Critical: NLTK's base list includes 'not', 'no', 'never'. "
            "These were **explicitly retained** — removing them turns *'not good'* "
            "into *'good'*, corrupting VADER scores."
        )
        st.markdown("<div class='section-header'>Custom Domain Stopwords</div>", unsafe_allow_html=True)
        st.markdown(
            " ".join(f"<span class='tag'>{w}</span>" for w in sorted(CUSTOM_STOPWORDS)),
            unsafe_allow_html=True,
        )
        st.markdown("<div class='section-header'>Negation Words Retained</div>", unsafe_allow_html=True)
        st.markdown(
            " ".join(f"<span class='tag tag-green'>{w}</span>" for w in sorted(NEGATION_WORDS)),
            unsafe_allow_html=True,
        )
        st.markdown("---")
        word = st.text_input("Test a word — is it removed or kept?",
                              placeholder="e.g.  not  /  said  /  missile")
        if word.strip():
            w = word.strip().lower()
            if w in NEGATION_WORDS:
                st.success(f"**'{w}'** → RETAINED (negation word — critical for sentiment)")
            elif w in FINAL_STOPWORDS:
                st.error(f"**'{w}'** → REMOVED (in final stopword list)")
            else:
                st.info(f"**'{w}'** → KEPT (not in stopword list)")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — TOPIC MODELING
# ═══════════════════════════════════════════════════════════════════════════════

elif "Topic" in page:
    st.title("Part C — Topic Modeling")
    st.markdown(
        "<p style='color:#3D4E7A'>Train LDA on the preprocessed corpus "
        "to discover hidden thematic structure.</p>",
        unsafe_allow_html=True,
    )

    df = load_best_corpus()
    if df is None:
        st.warning("No corpus found. Run Part A and Part B first.")
    else:
        texts  = df["text_clean"].fillna("").tolist()
        valid  = [t for t in texts if len(t.split()) >= 5]
        st.info(f"Corpus loaded: **{len(valid)} documents** ready for topic modeling.")

        tab1, tab2, tab3 = st.tabs(["Train LDA", "Topic Results", "Explore by Topic"])

        # ── Train ─────────────────────────────────────────────
        with tab1:
            st.markdown("<div class='section-header'>LDA Configuration</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            n_topics     = c1.slider("Number of Topics",     4,  12,   8)
            max_iter     = c1.slider("Max Iterations",       5,  30,  20)
            max_features = c1.slider("Vocabulary Size",   1000,8000,5000,step=500)
            min_df       = c2.slider("Min Doc Frequency",    2,  10,   3)
            max_df       = c2.slider("Max Doc Frequency",  0.70,0.99,0.90,step=0.05)
            seed         = int(c2.number_input("Random Seed", value=42, step=1))

            if st.button("▶  Train LDA Model"):
                with st.spinner("Training LDA — this takes 30–90 seconds…"):
                    lda, vec, dtm = train_lda(
                        tuple(valid), n_topics, max_iter, min_df, max_df, max_features, seed
                    )
                    kw  = get_top_keywords(lda, vec.get_feature_names_out(), 10)
                    dtp = lda.transform(dtm)
                    df_sub = df[df["text_clean"].fillna("").str.split().str.len() >= 5].copy().reset_index(drop=True)
                    df_sub = df_sub.iloc[:len(dtp)]
                    df_sub["lda_topic"]      = dtp.argmax(axis=1)
                    df_sub["lda_confidence"] = dtp.max(axis=1)
                    labs = {i: LDA_TOPIC_LABELS.get(i, f"Topic {i}") for i in range(n_topics)}
                    df_sub["lda_topic_label"] = df_sub["lda_topic"].map(labs)
                    df_sub.to_csv(f"{DATA_DIR}/corpus_with_topics.csv", index=False)
                    st.session_state.update({"lda_kw": kw, "lda_df": df_sub,
                                              "n_topics": n_topics, "lda_labs": labs})

                st.success("LDA training complete!")
                m1, m2, m3 = st.columns(3)
                m1.metric("Topics",     n_topics)
                m2.metric("Perplexity", f"{lda.perplexity(dtm):,.1f}")
                m3.metric("Vocabulary", f"{dtm.shape[1]:,} terms")

            elif os.path.exists(f"{DATA_DIR}/corpus_with_topics.csv"):
                st.info("Saved model found. Train again to refresh or view results in the  tab.")

        # ── Results ───────────────────────────────────────────
        with tab2:
            if "lda_kw" not in st.session_state:
                if os.path.exists(f"{DATA_DIR}/corpus_with_topics.csv"):
                    df_t = pd.read_csv(f"{DATA_DIR}/corpus_with_topics.csv")
                    st.info("Showing saved topic assignments. Train a model in  for live keyword charts.")
                    if "lda_topic" in df_t.columns:
                        tc  = df_t["lda_topic"].value_counts().sort_index()
                        fig, ax = plt.subplots(figsize=(10, 3.5))
                        ax.bar([f"T{i}" for i in tc.index], tc.values,
                                color=[TOPIC_COLORS[i % len(TOPIC_COLORS)] for i in tc.index],
                                edgecolor="white")
                        ax.set_ylabel("Documents"); ax.set_title("LDA Topic Distribution")
                        plt.xticks(rotation=30, ha="right", fontsize=8)
                        fig.tight_layout(); st.pyplot(fig); plt.close()
                else:
                    st.info("Train an LDA model in the  tab to see results.")
            else:
                kw   = st.session_state["lda_kw"]
                n    = st.session_state["n_topics"]
                labs = st.session_state["lda_labs"]
                df_t = st.session_state["lda_df"]

                st.markdown("<div class='section-header'>Top Keywords per Topic</div>",
                            unsafe_allow_html=True)
                for row_start in range(0, n, 4):
                    row_cols = st.columns(4)
                    for j, tid in enumerate(list(kw.keys())[row_start:row_start+4]):
                        words  = [w for w, _ in kw[tid][:8]]
                        n_docs = (df_t["lda_topic"] == tid).sum()
                        col_h  = TOPIC_COLORS[tid % len(TOPIC_COLORS)]
                        row_cols[j].markdown(
                            f"<div class='card' style='border-top:4px solid {col_h};padding:0.75rem'>"
                            f"<div style='font-weight:700;color:{col_h}'>T{tid} · {n_docs} docs</div>"
                            f"<div style='font-size:0.85rem;font-weight:600;color:#1E2761'>"
                            f"{labs.get(tid,'Topic '+str(tid))}</div>"
                            f"<div style='font-size:0.78rem;color:#666'>{', '.join(words)}</div></div>",
                            unsafe_allow_html=True,
                        )

                tc  = df_t["lda_topic"].value_counts().sort_index()
                fig, ax = plt.subplots(figsize=(10, 3.5))
                ax.bar([f"T{i}: {labs.get(i,'')[:18]}" for i in tc.index], tc.values,
                        color=[TOPIC_COLORS[i % len(TOPIC_COLORS)] for i in tc.index],
                        edgecolor="white")
                plt.xticks(rotation=30, ha="right", fontsize=8)
                ax.set_ylabel("Documents"); ax.set_title("Documents per LDA Topic")
                fig.tight_layout(); st.pyplot(fig); plt.close()

                if "outlet" in df_t.columns:
                    pivot     = df_t.groupby(["outlet","lda_topic"]).size().unstack(fill_value=0)
                    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
                    fig2, ax2 = plt.subplots(figsize=(12, max(4, len(pivot_pct) * 0.55)))
                    pivot_pct.plot(kind="barh", stacked=True, ax=ax2,
                                    color=TOPIC_COLORS[:pivot_pct.shape[1]],
                                    edgecolor="white", width=0.65)
                    ax2.set_xlabel("% of outlet documents")
                    ax2.set_title("Topic Distribution by Outlet")
                    ax2.legend([f"T{i}" for i in pivot_pct.columns],
                                bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
                    fig2.tight_layout(); st.pyplot(fig2); plt.close()

                st.download_button("⬇  Download corpus_with_topics.csv",
                    df_t.to_csv(index=False).encode("utf-8"),
                    "corpus_with_topics.csv", "text/csv")

        # ── Explore ───────────────────────────────────────────
        with tab3:
            path = f"{DATA_DIR}/corpus_with_topics.csv"
            if not os.path.exists(path):
                st.info("Train an LDA model first.")
            else:
                df_t = pd.read_csv(path)
                if "lda_topic" not in df_t.columns:
                    st.info("No topic assignments found.")
                else:
                    topic_sel = st.selectbox(
                        "Select a topic",
                        sorted(df_t["lda_topic"].unique()),
                        format_func=lambda x: f"T{x} — {LDA_TOPIC_LABELS.get(x, 'Topic '+str(x))}",
                    )
                    subset = df_t[df_t["lda_topic"] == topic_sel]
                    st.markdown(f"**{len(subset)} documents** in this topic.")
                    if "outlet" in df_t.columns:
                        oc = subset["outlet"].value_counts()
                        fig, ax = plt.subplots(figsize=(8, 3))
                        ax.barh(oc.index, oc.values,
                                color=TOPIC_COLORS[topic_sel % len(TOPIC_COLORS)],
                                edgecolor="white")
                        ax.set_xlabel("Documents")
                        ax.set_title(f"Outlet Breakdown — T{topic_sel}")
                        fig.tight_layout(); st.pyplot(fig); plt.close()
                    show_cols = [c for c in ["outlet","title","publish_date","lda_confidence"]
                                  if c in subset.columns]
                    st.dataframe(subset[show_cols].head(30), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — SENTIMENT ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

elif "Sentiment" in page:
    st.title("Part D — Sentiment Analysis")
    st.markdown(
        "<p style='color:#3D4E7A'>VADER + TextBlob unsupervised analysis across "
        "five analytical angles of the conflict.</p>",
        unsafe_allow_html=True,
    )

    df = load_best_corpus()
    if df is None:
        st.warning("No corpus found. Run Part A and Part B first.")
    else:
        text_col = "text_light" if "text_light" in df.columns else "text"
        st.info(f"Corpus: **{len(df)} records** · text column: `{text_col}`")

        tab1, tab2, tab3 = st.tabs(["Score Corpus", "Angle Analysis", "Text Explorer"])

        # ── Score Corpus ──────────────────────────────────────
        with tab1:
            st.markdown("<div class='section-header'>Classification Thresholds</div>",
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            pos_t = c1.slider("Positive threshold (≥)",  0.01, 0.20,  0.05, 0.01)
            neg_t = c2.slider("Negative threshold (≤)", -0.20, -0.01, -0.05, 0.01)
            st.markdown(
                "<div class='card-dark'><b>Rule (Hutto &amp; Gilbert 2014):</b> "
                "Positive ≥ threshold · Negative ≤ threshold · Neutral between</div>",
                unsafe_allow_html=True,
            )

            if st.button("▶  Score All Documents"):
                with st.spinner("Scoring with VADER and TextBlob…"):
                    df["vader_compound"]  = df[text_col].apply(score_vader)
                    df["tb_polarity"]     = df[text_col].apply(score_tb_polarity)
                    df["tb_subjectivity"] = df[text_col].apply(
                        lambda x: TextBlob(str(x)).sentiment.subjectivity if isinstance(x, str) else 0.0
                    )
                    df["vader_class"]  = df["vader_compound"].apply(
                        lambda s: classify_sentiment(s, pos_t, neg_t))
                    df["tb_class"]     = df["tb_polarity"].apply(
                        lambda s: classify_sentiment(s, pos_t, neg_t))
                    df["outlet_short"] = df["outlet"].apply(lambda x: str(x)[:32])
                    df.to_csv(f"{DATA_DIR}/corpus_with_sentiment.csv", index=False)
                    st.session_state["sentiment_df"] = df

                agreement = (df["vader_class"] == df["tb_class"]).mean()
                st.success("Scoring complete!")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Avg VADER",        f"{df['vader_compound'].mean():.4f}")
                m2.metric("Avg TextBlob",      f"{df['tb_polarity'].mean():.4f}")
                m3.metric("VADER/TB Agreement",f"{agreement:.1%}")
                m4.metric("Neutral %",         f"{(df['vader_class']=='Neutral').mean():.1%}")

                vc  = df["vader_class"].value_counts()
                fig, ax = plt.subplots(figsize=(4.5, 3))
                ax.pie(vc.values, labels=vc.index,
                        colors=[SENT_COLORS.get(k, "#ccc") for k in vc.index],
                        autopct="%1.1f%%", startangle=140,
                        wedgeprops={"edgecolor": "white", "linewidth": 1.5})
                ax.set_title("Overall Sentiment Distribution")
                st.pyplot(fig); plt.close()

                st.dataframe(
                    df[["outlet","title","vader_compound","vader_class","tb_polarity"]].head(20),
                    use_container_width=True, hide_index=True,
                )
                st.download_button("⬇  Download corpus_with_sentiment.csv",
                    df.to_csv(index=False).encode("utf-8"),
                    "corpus_with_sentiment.csv", "text/csv")

            elif "sentiment_df" not in st.session_state and \
                 os.path.exists(f"{DATA_DIR}/corpus_with_sentiment.csv"):
                st.session_state["sentiment_df"] = pd.read_csv(
                    f"{DATA_DIR}/corpus_with_sentiment.csv"
                )
                df_s = st.session_state["sentiment_df"]
                st.info(f"Saved scored corpus loaded: {len(df_s)} records.")
                m1, m2, m3 = st.columns(3)
                m1.metric("Avg VADER",   f"{df_s['vader_compound'].mean():.4f}")
                m2.metric("Avg TextBlob", f"{df_s['tb_polarity'].mean():.4f}")
                m3.metric("Records",      len(df_s))

        # ── Angle Analysis ────────────────────────────────────
        with tab2:
            if "sentiment_df" not in st.session_state:
                if os.path.exists(f"{DATA_DIR}/corpus_with_sentiment.csv"):
                    st.session_state["sentiment_df"] = pd.read_csv(
                        f"{DATA_DIR}/corpus_with_sentiment.csv"
                    )
                else:
                    st.info("Score the corpus in the  tab first.")
                    st.stop()

            df_s = st.session_state["sentiment_df"].copy()
            if "outlet_short" not in df_s.columns:
                df_s["outlet_short"] = df_s["outlet"].apply(lambda x: str(x)[:32])

            angle = st.selectbox("Analytical Angle", list(ANGLE_CONFIG.keys()))
            cfg   = ANGLE_CONFIG[angle]

            # Filter
            if "lda_topic" in df_s.columns and angle != "v — Support for the War":
                subset = df_s[df_s["lda_topic"].isin(cfg["topics"])].copy()
            elif angle == "v — Support for the War":
                pro_kw  = ["support","justified","necessary","defend","self-defense",
                            "victory","stand with","legitimate"]
                anti_kw = ["ceasefire","stop the war","peace","condemn","genocide",
                            "war crime","illegal","disproportionate","massacre"]
                has_kw  = lambda text, kws: any(k in str(text).lower() for k in kws)
                df_s["is_pro_war"]  = df_s["text"].apply(lambda t: has_kw(t, pro_kw))
                df_s["is_anti_war"] = df_s["text"].apply(lambda t: has_kw(t, anti_kw))
                pro  = df_s[df_s["is_pro_war"]]
                anti = df_s[df_s["is_anti_war"]]
                c1, c2, c3 = st.columns(3)
                c1.metric("Pro-war docs",  len(pro),  delta=f"{len(pro)/max(1,len(df_s)):.1%}")
                c2.metric("Anti-war docs", len(anti), delta=f"{len(anti)/max(1,len(df_s)):.1%}")
                if len(pro): c3.metric("Pro avg VADER", f"{pro['vader_compound'].mean():.4f}")
                subset = df_s.copy()
            else:
                subset = df_s.copy()

            st.markdown(f"**{len(subset)} documents** matched this filter.")
            if len(subset) > 0 and "vader_compound" in subset.columns:
                plot_sentiment_angle(subset, angle)

                oc  = "outlet_short" if "outlet_short" in subset.columns else "outlet"
                tbl = subset.groupby(oc).agg(
                    avg_vader=("vader_compound", "mean"),
                    avg_tb=("tb_polarity", "mean"),
                    n_docs=("vader_compound", "count"),
                ).round(4).sort_values("avg_vader")
                st.markdown("<div class='section-header'>Average Sentiment by Outlet</div>",
                            unsafe_allow_html=True)
                st.dataframe(tbl, use_container_width=True)

            st.markdown("---")
            st.markdown("<div class='section-header'>Cross-Outlet Comparison — Full Corpus</div>",
                        unsafe_allow_html=True)
            if "vader_compound" in df_s.columns:
                plot_cross_outlet(df_s)

        # ── Text Explorer ─────────────────────────────────────
        with tab3:
            st.markdown("<div class='section-header'>Score Any Text Live</div>",
                        unsafe_allow_html=True)
            user_text = st.text_area("Enter text to analyse:",
                placeholder="Paste a news headline or YouTube comment…", height=100)
            if user_text.strip():
                vc  = vader_analyzer.polarity_scores(user_text)
                tb  = TextBlob(user_text).sentiment
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("VADER Compound",    f"{vc['compound']:.4f}")
                c2.metric("VADER Positive",    f"{vc['pos']:.3f}")
                c3.metric("VADER Negative",    f"{vc['neg']:.3f}")
                c4.metric("TextBlob Polarity", f"{tb.polarity:.4f}")
                cls   = classify_sentiment(vc["compound"])
                color = {"Positive":"#2D9D5A","Neutral":"#888","Negative":"#C0392B"}[cls]
                st.markdown(
                    f"<div style='background:{color};color:white;border-radius:8px;"
                    f"padding:0.8rem 1.2rem;font-weight:600;font-size:1.1rem'>"
                    f"Classification: {cls}</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("---")
            st.markdown("<div class='section-header'>Browse Scored Corpus</div>",
                        unsafe_allow_html=True)
            if "sentiment_df" in st.session_state:
                df_s = st.session_state["sentiment_df"]
                c1, c2 = st.columns(2)
                cls_f    = c1.selectbox("Filter by class",  ["All","Positive","Neutral","Negative"])
                outlet_f = c2.selectbox("Filter by outlet",
                    ["All"] + sorted(df_s["outlet"].dropna().unique().tolist()))
                view = df_s.copy()
                if cls_f    != "All": view = view[view["vader_class"] == cls_f]
                if outlet_f != "All": view = view[view["outlet"]      == outlet_f]
                show_cols = [c for c in ["outlet","title","vader_compound","vader_class",
                                          "tb_polarity","text"] if c in view.columns]
                st.dataframe(view[show_cols].head(50), use_container_width=True, hide_index=True)
            else:
                st.info("Score the corpus in the  tab first.")
