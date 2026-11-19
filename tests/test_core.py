"""Tests for everything that does not need Java. Run: pytest -q"""
import pandas as pd
import pytest
from ir_measures import RR, nDCG
import ir_measures

from lfir import config
from lfir.data import build_corpus, mask_names
from lfir.metrics import per_query
from lfir.preprocess import AttributePreprocessor, load_lexicon, make_token, sanitise, station_key
from lfir.rerank import rerank
from lfir.topics import build_topics, merge_judgments, sample_targets

RAW = pd.DataFrame({
    "item_name": ["BAG", "MOBILE", "PURSE", "EARBUDS", "BAG", "[null]", "TROLLEY BAG"],
    "description": ["WITH LUNCH BOX", "ONEPLUS MOBILE", "BANK CARDS OF SANJAY YADAV",
                    "BLACK EARBUDS", "[null]", "x", "RED TROLLEY BAG WITH CLOTHS"],
    "item_quantity": ["1"] * 7,
    "station_name": ["KAROL BAGH", "LAJPAT NAGAR", "BOTANICAL GARDEN", "JHILMIL",
                     "RAJIV CHOWK", "RAJIV CHOWK", "NEW DELHI (Yellow & Airport Line)"],
    "receiving_date": ["20/03/2024", "19/03/2024", "20/03/2024", "19/03/2024",
                       "18/03/2024", "18/03/2024", "18/03/2024"],
    "receiving_time": ["10:00:00"] * 7,
})


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(RAW)


@pytest.fixture(scope="module")
def pre(corpus):
    return AttributePreprocessor(load_lexicon(config.LEXICON), stations=list(corpus["station"].unique()),
                                 station_lines={"RAJIV CHOWK": ["yellow", "blue"], "KAROL BAGH": ["blue"]})


# ---- data ---------------------------------------------------------------
def test_corpus_drops_empty_items_and_masks(corpus):
    assert len(corpus) == 6
    assert list(corpus["docno"][:2]) == ["DM00001", "DM00002"]
    assert "SANJAY" not in " ".join(corpus["description"])
    assert "[NAME]" in corpus.loc[2, "description"] and "NAME" not in corpus.loc[2, "text"]
    assert corpus.loc[0, "found_date"] == "2024-03-20"
    assert corpus.loc[4, "description"] == ""


@pytest.mark.parametrize("text,expected", [
    ("AADHAR CARD & CASH OF MS. MAHIMA JAIN", "AADHAR CARD & CASH OF [NAME]"),
    ("PASSPORT OF RUSSIAN LADY X", "PASSPORT OF [NAME]"),
    ("BLACK EARBUDS", "BLACK EARBUDS"),
    ("CARD NO 1234 5678 9012", "CARD NO [NUMBER]"),
])
def test_mask_names(text, expected):
    assert mask_names(text) == expected


# ---- preprocessing ------------------------------------------------------
def test_sanitise_strips_punctuation():
    assert sanitise("I've lost my BAG, near CP!") == "i ve lost my bag near cp"


def test_tokens_fit_terrier_term_length():
    tok = make_token("stn", "yashobhoomi dwarka sector 25")
    assert len(tok) <= 20 and tok.isalnum()
    assert station_key("NEW DELHI (Yellow & Airport Line)") == "new delhi"


def test_backpack_and_carry_bag_share_type(pre):
    a = pre.attribute_set("black backpack")
    b = pre.attribute_set("dark laptop bag")
    assert "typebag" in a & b
    assert "coldark" in a & b          # black -> {black, dark}; dark -> {dark}


def test_location_words_are_not_colours(pre):
    attrs = pre.attribute_set("lost it on the red line")
    assert "linered" in attrs and "colred" not in attrs


def test_station_alias_and_lines(pre):
    attrs = pre.attribute_set("near connaught place")
    assert make_token("stn", "rajiv chowk") in attrs
    assert {"lineyellow", "lineblue"} <= attrs


def test_spelling_and_compounds(pre):
    out = pre("RED TROLLEY BAG WITH CLOTHS and air pods")
    assert "clothes" in out.split() and "airpods" in out.split()
    assert "brandapple" in out.split() and "typeaudio" in out.split()


# ---- re-ranking ---------------------------------------------------------
def test_rerank_promotes_same_station_and_date(corpus, pre):
    run = pd.DataFrame({"qid": ["q1"] * 3, "docno": ["DM00001", "DM00005", "DM00006"],
                        "score": [5.0, 4.9, 1.0], "rank": [0, 1, 2]})
    topics = pd.DataFrame({"qid": ["q1"], "lost_date": ["2024-03-18"], "location": ["Rajiv Chowk"]})
    out = rerank(run, topics, corpus, pre)
    assert out.iloc[0]["docno"] == "DM00005"        # same station + right date beats raw score
    assert list(out["rank"]) == [0, 1, 2]


# ---- metrics ------------------------------------------------------------
def test_metrics_match_hand_calculation():
    qrels = pd.DataFrame({"qid": ["a", "a", "b"], "docno": ["d2", "d3", "d9"], "label": [2, 1, 2]})
    run = pd.DataFrame({"qid": ["a"] * 3, "docno": ["d1", "d2", "d3"], "score": [3, 2, 1]})
    pq = per_query(run, qrels).set_index("qid")
    assert pq.loc["a", "MRR"] == pytest.approx(0.5)
    assert pq.loc["a", "R@5"] == pytest.approx(1.0)
    assert pq.loc["a", "P@5"] == pytest.approx(2 / 5)
    assert pq.loc["a", "Success@1"] == 0
    # query b retrieved nothing -> zeros, but still counted
    assert pq.loc["b"].drop("qid", errors="ignore").sum() == 0
    # DCG@5 = 2/log2(3) + 1/log2(4)
    assert pq.loc["a", "DCG@5"] == pytest.approx(2 / 1.5849625 + 0.5, rel=1e-6)


def test_ndcg_agrees_with_ir_measures():
    qrels = pd.DataFrame({"qid": ["a", "a"], "docno": ["d2", "d3"], "label": [2, 1]})
    run = pd.DataFrame({"qid": ["a"] * 3, "docno": ["d1", "d2", "d3"], "score": [3, 2, 1]})
    ref = ir_measures.calc_aggregate([nDCG @ 5, RR(rel=2)],
                                     qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"}),
                                     run.rename(columns={"qid": "query_id", "docno": "doc_id"}))
    pq = per_query(run, qrels)
    assert pq["nDCG@5"].mean() == pytest.approx(ref[nDCG @ 5])
    assert pq["MRR"].mean() == pytest.approx(ref[RR(rel=2)])


# ---- topics -------------------------------------------------------------
def test_sampling_and_topic_building(corpus):
    ws = sample_targets(corpus, n=4, dev_n=2, seed=1, min_per_group=1)
    assert len(ws) == 4 and (ws["split"] == "dev").sum() == 2
    with pytest.raises(ValueError):
        build_topics(ws)                       # not filled in yet
    ws["lost_report"] = "my black bag"
    ws["lost_date"] = "2024-03-18"
    ws["tags"] = "synonym;vague-location"
    topics, qrels = build_topics(ws)
    assert set(qrels["label"]) == {2} and len(topics) == 4


def test_merge_judgments_keeps_grade_two():
    qrels = pd.DataFrame({"qid": ["a"], "docno": ["d1"], "label": [2]})
    sheet = pd.DataFrame({"qid": ["a", "a", "a"], "docno": ["d1", "d2", "d3"], "grade": ["0", "1", ""]})
    merged = merge_judgments(qrels, sheet).set_index("docno")["label"]
    assert merged["d1"] == 2 and merged["d2"] == 1 and "d3" not in merged
