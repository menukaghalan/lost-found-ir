"""Unit tests for the IR components: tokenizers, index/ranking models, metrics, matcher."""
import math
from datetime import date

from lfir.analysis import (AttributeAwareTokenizer, CharNgramTokenizer, StandardTokenizer, analyse, attributes,
                           extract_dates)
from lfir.engine import Index
from lfir.metrics import evaluate_query
from lfir.ranker import Matcher, attr_signals

DOCS = [
    dict(docno="A", date="2026-10-04", text="Found a dark laptop bag in the engineering building on Oct 4. Looks like Jansport."),
    dict(docno="B", date="2026-10-04", text="Black phone with a clear case found at Waldo Library."),
    dict(docno="C", date="2026-09-01", text="Blue Hydroflask water bottle covered in stickers at the rec center."),
    dict(docno="D", date="2026-10-05", text="Red notebook with calculus homework, Rood Hall."),
]


def test_standard_tokenizer():
    assert StandardTokenizer().tokenize("Lost my TI-84!") == ["lost", "my", "ti", "84"]


def test_attribute_tokenizer_maps_synonyms_to_same_attribute():
    tok = AttributeAwareTokenizer()
    a = tok.tokenize("black backpack at Waldo Library")
    b = tok.tokenize("dark laptop bag near the library")
    assert "TYPE_backpack" in a and "TYPE_backpack" in b          # "laptop bag" -> backpack (longest match)
    assert "TYPE_laptop" not in b
    assert "COLOR_black" in a and "COLOR_black" in b              # "dark" -> black (and navy)
    assert "LOC_waldo" in a and "LOC_waldo" in b


def test_typo_correction_and_protected_words():
    toks = AttributeAwareTokenizer().tokenize("blue bottel with a patch")
    assert "bottle" in toks and "TYPE_water_bottle" in toks
    assert "patch" in toks and "TYPE_watch" not in toks           # real word must not become "watch"


def test_dates_parsed_in_many_formats():
    for s in ("10/03", "Oct 3", "October 3rd", "10/3/2026", "Saturday Oct 3", "Oct 3, 2026"):
        assert extract_dates(s.lower(), ref=date(2026, 10, 5))[0] == [date(2026, 10, 3)], s


def test_date_year_comes_from_the_text_or_the_report_date():
    # a written year wins, two-digit years are 20xx
    for s in ("11/17/2025", "11/17/25", "Nov 17 2025", "November 17, 2025"):
        assert extract_dates(s.lower(), ref=date(2026, 12, 1))[0] == [date(2025, 11, 17)], s
    # no year: the occurrence closest to the report's own date, across New Year in both directions
    assert extract_dates("lost on 12/28", ref=date(2027, 1, 3))[0] == [date(2026, 12, 28)]
    assert extract_dates("found jan 2", ref=date(2026, 12, 30))[0] == [date(2027, 1, 2)]
    assert extract_dates("lost 2/29", ref=date(2027, 3, 1))[0] == [date(2028, 2, 29)]   # the only 29 Feb in reach
    assert extract_dates("13/45 and 2/30")[0] == []                                    # not dates
    # the tokenizer and the index use the document's own date
    assert "DATE_20261228" in AttributeAwareTokenizer().tokenize("black bag, 12/28", ref="2027-01-02")
    idx = Index([dict(docno="X", date="2027-01-02", text="black bag found Dec 31")], "attribute")
    assert "DATE_20261231" in idx.doc_tf[0]


def test_char_ngrams():
    assert CharNgramTokenizer().post(["bag"]) == ["#ba", "bag", "ag#"]


def test_stopwords_and_stemming_leave_attribute_tokens_alone():
    out = analyse(["the", "running", "TYPE_backpack"], stop=True, stem=True)
    assert out == ["run", "TYPE_backpack"]


def test_rankers_put_relevant_doc_first():
    q = "lost black jansport backpack engineering"
    for tok in ("standard", "attribute", "char3"):
        idx = Index(DOCS, tok, stop=True, stem=tok != "char3")
        for model in ("tf", "tfidf", "bm25"):
            assert idx.search(q, model, k=1)[0][0] == "A", (tok, model)


def test_temporal_filter_drops_impossible_dates():
    idx = Index(DOCS, "attribute")
    res = idx.search("blue hydroflask bottle", "bm25", k=5, query_date="2026-10-01", temporal=True)
    assert "C" not in [d for d, _ in res]                          # found a month BEFORE it was lost


def test_rm3_returns_normalised_weights():
    idx = Index(DOCS, "attribute")
    q = idx.rm3(idx.query_weights("black backpack"))
    assert math.isclose(sum(q.values()), 1.0, rel_tol=1e-6)


def test_metrics_perfect_and_miss():
    rels = {"A": 2, "B": 1}
    m = evaluate_query(["A", "B", "X"], rels, 5)
    assert m["MRR"] == 1.0 and m["Success@5"] == 1.0 and math.isclose(m["NDCG@5"], 1.0)
    m = evaluate_query(["X", "Y"], rels, 5)
    assert m["MRR"] == 0.0 and m["NDCG@5"] == 0.0


def test_soft_attribute_signals():
    q = attributes("navy jacket at Waldo")
    d = attributes("blue coat found in Sangren")
    f = attr_signals(q, d)
    assert f["type_match"] == 1 and f["color_similar"] == 1 and f["loc_adjacent"] == 1 and f["n_conflicts"] == 0


def test_matcher_fallback_and_explanations():
    m = Matcher(DOCS)                                              # no model file -> heuristic fallback
    res = m.rank("lost my black jansport backpack in floyd hall", "2026-10-03", k=3)
    assert res[0]["docno"] == "A"
    assert 0 <= res[0]["confidence"] <= 1
    fields = {f for _, f, _ in res[0]["explanation"]}
    assert {"Item type", "Brand", "Date"} <= fields


def test_nodate_tokenizer_only_withholds_date_tokens():
    from lfir.analysis import TOKENIZERS
    text = "Lost my black backpack at Waldo on 10/03"
    full = TOKENIZERS["attribute"]().tokenize(text)
    nodate = TOKENIZERS["attribute_nodate"]().tokenize(text)
    assert "DATE_20261003" in full
    assert nodate == [t for t in full if not t.startswith("DATE_")]


def test_data_generator_is_portable_and_reproduces_committed_collection(tmp_path):
    """The generator must run on Windows too (no glibc-only strftime flags) and seed 42 must give the committed data."""
    import csv, os, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "scripts"))
    import data_gen
    stats = data_gen.generate(str(tmp_path), seed=42)
    assert stats["lost_reports"] == 400 and stats["found_items"] == 2000
    for name in ("lost_reports.csv", "found_items.csv", "qrels.csv"):
        new = list(csv.reader(open(tmp_path / name, newline="")))
        old = list(csv.reader(open(os.path.join(root, "data", name), newline="")))
        assert new == old, name


def test_generated_finder_text_has_no_dropoff_desk(tmp_path):
    """The desk an item is held at is metadata: in the text, 'Waldo circulation desk' or 'WMU Public Safety' would be
    read as the place it was found or as a brand."""
    import csv, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import data_gen
    data_gen.generate(str(tmp_path), seed=3)
    rows = list(csv.DictReader(open(tmp_path / "found_items.csv")))
    assert rows and all(r["held_at"] in data_gen.DESKS for r in rows)
    assert not any("dropped off" in r["text"].lower() or "circulation desk" in r["text"].lower() for r in rows)
    assert not any(d.lower() in r["text"].lower() for r in rows for d in data_gen.DESKS)


def test_lgbm_lite_matches_lightgbm():
    """The NumPy model reader used by the browser demo must agree with LightGBM on the shipped model."""
    import os
    import numpy as np
    import pytest
    from lfir.lgbm_lite import Booster
    from lfir.ranker import FEATURES
    lgb = pytest.importorskip("lightgbm")
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "ranker.txt")
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (500, len(FEATURES)))
    X[:, FEATURES.index("bm25_attr")] *= 50
    X[:, FEATURES.index("date_gap")] = rng.integers(-30, 31, 500)
    X[rng.uniform(size=X.shape) < 0.3] = 0.0
    assert np.allclose(Booster(model_file=path).predict(X), lgb.Booster(model_file=path).predict(X), atol=1e-9)
