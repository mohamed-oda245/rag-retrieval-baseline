from ragbase.bm25 import BM25, tokenize
from ragbase.evaluate import evaluate


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("How do I Top-up the SIM") == ["top", "up", "sim"]


def test_exact_term_ranks_first():
    idx = BM25([("a", "voicemail setup guide"), ("b", "roaming packs abroad"), ("c", "invoice due date")])
    assert idx.search("roaming abroad", k=1)[0][0] == "b"


def test_ranking_is_deterministic_and_zero_scores_sort_by_id():
    idx = BM25([("b", "alpha"), ("a", "beta")])
    assert [d for d, _ in idx.search("zzz")] == ["a", "b"]


def test_length_normalisation_prefers_shorter_match():
    idx = BM25([("long", "sim " + "filler " * 50), ("short", "sim card")])
    assert idx.search("sim", k=1)[0][0] == "short"


def test_baseline_quality_on_sample_set():
    r = evaluate(k=3)
    assert r["questions"] == 16 and r["recall@3"] >= 0.9 and r["mrr"] >= 0.8
