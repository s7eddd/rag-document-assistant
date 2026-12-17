"""Turn retrieved passages into a cited answer, or decline to answer."""
import re

import numpy as np

from .retrieval import tokenize

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])|(?<=[.!?][\"\u201d])\s+(?=[A-Z0-9])")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,}|\d+)\b")
NEGATIONS = {"not", "never", "no", "n't", "without", "neither", "nor"}

FEATURES = [
    "bm25_top1", "bm25_gap", "dense_top1", "dense_gap",
    "sent_coverage", "sent_gap", "passage_coverage",
    "entity_match", "question_terms", "has_negation",
]


def split_sentences(text):
    return [s.strip() for s in SENT_RE.split(text) if s.strip()]


def coverage(q_terms, text_terms, idf):
    """Share of the question's IDF weight that appears in the text."""
    if not q_terms:
        return 0.0
    total = sum(idf.get(t, 1.0) for t in q_terms)
    hit = sum(idf.get(t, 1.0) for t in q_terms if t in text_terms)
    return hit / total


def best_sentence(question, passages, idf):
    """passages: list of (pid, title, text) in rank order.
    Returns the best sentence, its source and the top two sentence scores."""
    q_terms = set(tokenize(question))
    candidates = []
    for rank, (pid, title, text) in enumerate(passages):
        for sent in split_sentences(text):
            score = coverage(q_terms, set(tokenize(sent)), idf) + 0.05 / (rank + 1)
            candidates.append((score, sent, pid, title))
    candidates.sort(key=lambda c: -c[0])
    top = candidates[0]
    second = candidates[1][0] if len(candidates) > 1 else 0.0
    return {"sentence": top[1], "pid": top[2], "title": top[3],
            "score": top[0], "second": second}


def guard_features(question, bm25_row, dense_row, passages, idf, best):
    """Signals used by the 'should I answer?' classifier."""
    b = np.sort(bm25_row)[::-1]
    d = np.sort(dense_row)[::-1]
    q_terms = set(tokenize(question))
    top_text = passages[0][2]
    entities = set(ENTITY_RE.findall(question[1:]))  # skip first capitalised word
    entity_match = (np.mean([e in top_text for e in entities]) if entities else 1.0)
    words = set(re.findall(r"[a-z']+", question.lower()))
    return {
        "bm25_top1": b[0],
        "bm25_gap": b[0] - b[1],
        "dense_top1": d[0],
        "dense_gap": d[0] - d[1],
        "sent_coverage": best["score"],
        "sent_gap": best["score"] - best["second"],
        "passage_coverage": coverage(q_terms, set(tokenize(top_text)), idf),
        "entity_match": entity_match,
        "question_terms": len(q_terms),
        "has_negation": float(bool(words & NEGATIONS)),
    }


def normalize_text(s):
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def contains_answer(text, answers):
    t = normalize_text(text)
    return any(normalize_text(a) and normalize_text(a) in t for a in answers)


def format_answer(best, confidence, threshold):
    if confidence < threshold:
        return ("I couldn't find a reliable answer to that in the documents.", None)
    return (f"{best['sentence']} [source: {best['title']}, {best['pid']}]", best["pid"])
