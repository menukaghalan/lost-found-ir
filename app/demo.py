"""Live demo: type a lost report, see the top matches.

  streamlit run app/demo.py
Needs data/processed/corpus.csv and the indexes (scripts/01 and 04).
"""
import datetime as dt

import pandas as pd
import streamlit as st

from lfir import config
from lfir.pipeline import load_corpus, make_locator, make_preprocessor
from lfir.rerank import rerank
from lfir.retrieval import build_index, retriever, search

st.set_page_config(page_title="Lost & Found Matcher", layout="wide")
st.title("Lost & Found Matcher")


@st.cache_resource
def setup():
    corpus = load_corpus()
    return corpus, make_locator(corpus)


corpus, locator = setup()

with st.sidebar:
    st.header("System")
    tok = st.radio("Tokenization", config.TOKENIZERS, index=1)
    stem = st.radio("Stemming", config.STEMMERS, index=0)
    stop = st.radio("Stopwords", config.STOPWORDS, index=0)
    wm = st.radio("Ranking", config.WMODELS, index=2)
    use_rr = st.checkbox("Date + location re-ranking", value=True)

report = st.text_area("Describe what you lost",
                      "I lost my dark laptop bag with my lunch box near Rajiv Chowk")
c1, c2 = st.columns(2)
lost_date = c1.date_input("Date lost", dt.date(2024, 3, 18))
location = c2.text_input("Where (station or line)", "Rajiv Chowk")

if st.button("Find matches", type="primary") and report.strip():
    pre = make_preprocessor(tok, corpus)
    idx = build_index(corpus, pre, tok, stem, stop)
    topics = pd.DataFrame([{"qid": "q1", "query": report, "lost_date": str(lost_date), "location": location}])
    run = search(retriever(idx, wm), topics, pre)
    if use_rr:
        run = rerank(run, topics, corpus, locator)
    top = run.head(10).merge(corpus, on="docno")
    st.caption(f"Query as indexed: `{pre(report)}`")
    st.dataframe(top[["docno", "item_name", "description", "station", "found_date", "score"]],
                 hide_index=True, use_container_width=True)
