import numpy as np
import pandas as pd

from src.rag.answer import best_sentence, contains_answer, split_sentences
from src.rag.assistant import Guard, RAGAssistant
from src.rag.data import split_by_article
from src.rag.generator import build_prompt
from src.rag.retrieval import BM25Retriever, HybridRetriever, LSARetriever, rrf, tokenize, top_k

DOCS = [
    "The steam engine was improved by James Watt in 1776. It powered factories.",
    "Oxygen is a chemical element with symbol O. It was discovered in 1774.",
    "The Rhine river flows from the Swiss Alps to the North Sea.",
    "Warsaw is the capital of Poland. It lies on the Vistula river.",
]
CFG = {"retrieval": {"bm25_k1": 1.5, "bm25_b": 0.75, "lsa_components": 3, "rrf_k": 60,
                     "top_k": 2, "method": "bm25", "dense_weight": 0.1},
       "answer": {"generator": "extractive"}}


def test_tokenize_removes_stopwords_and_stems():
    assert tokenize("The engines were running") == ["engin", "runn"]


def test_bm25_ranks_the_right_document_first():
    r = BM25Retriever().fit(DOCS)
    s = r.scores(["Who improved the steam engine?", "capital of Poland"])
    assert list(top_k(s, 1)[:, 0]) == [0, 3]


def test_dense_and_hybrid_return_one_score_per_doc():
    bm, dn = BM25Retriever().fit(DOCS), LSARetriever(3).fit(DOCS)
    for h in [HybridRetriever([bm, dn]), HybridRetriever([bm, dn], fusion="weighted", weights=[1, 0.1])]:
        assert h.scores(["Rhine river Swiss Alps North Sea"]).shape == (1, len(DOCS))
        s = h.scores(["Rhine river Swiss Alps North Sea"])[0]
        assert s[2] == s.max()


def test_rrf_prefers_documents_ranked_high_by_both():
    a = np.array([[3.0, 2.0, 1.0]])
    b = np.array([[2.0, 3.0, 1.0]])
    assert rrf([a, b])[0, 2] < rrf([a, b])[0, 0]


def test_sentence_split_and_answer_matching():
    assert len(split_sentences(DOCS[0])) == 2
    assert contains_answer("It was discovered in 1774.", ["1774"])
    assert contains_answer("The Rhine flows north", ["the Rhine"])
    assert not contains_answer("It powered factories.", ["1776"])


def test_best_sentence_picks_the_matching_sentence():
    best = best_sentence("When did James Watt improve the steam engine?",
                         [("p0", "Steam", DOCS[0])], {})
    assert "1776" in best["sentence"]


def test_assistant_cites_or_declines():
    passages = pd.DataFrame({"pid": [f"d#{i}" for i in range(4)], "title": ["Doc"] * 4, "text": DOCS})
    n = 10
    open_guard = Guard([0] * n, [1] * n, [0] * n, 5.0, 0.5)     # always confident
    shut_guard = Guard([0] * n, [1] * n, [0] * n, -5.0, 0.5)    # never confident
    yes = RAGAssistant(passages, CFG, guard=open_guard).ask("When did James Watt improve the steam engine?")
    assert "1776" in yes["answer"] and "[source: Doc, d#0]" in yes["answer"]
    no = RAGAssistant(passages, CFG, guard=shut_guard).ask("When did James Watt improve the steam engine?")
    assert no["cited_pid"] is None and "couldn't find" in no["answer"]


def test_prompt_numbers_passages():
    p = build_prompt("Q?", [("a", "A", "text a"), ("b", "B", "text b")])
    assert "[1] (A) text a" in p and "[2] (B) text b" in p and "Question: Q?" in p


def test_split_keeps_articles_apart():
    q = pd.DataFrame({"title": list("aabbccdd"), "x": range(8)})
    tune, test = split_by_article(q, 2)
    assert not set(tune.title) & set(test.title)
