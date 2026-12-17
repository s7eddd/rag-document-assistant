"""The assistant: retrieve, pick an answer, decide whether to trust it."""
import json

import numpy as np

from .answer import FEATURES, best_sentence, format_answer, guard_features
from .generator import generate
from .retrieval import BM25Retriever, HybridRetriever, LSARetriever, top_k


class Guard:
    """Logistic regression stored as plain numbers so it loads anywhere."""

    def __init__(self, mean, scale, coef, intercept, threshold):
        self.mean, self.scale = np.array(mean), np.array(scale)
        self.coef, self.intercept = np.array(coef), float(intercept)
        self.threshold = float(threshold)

    def confidence(self, feats):
        x = (np.array([feats[f] for f in FEATURES]) - self.mean) / self.scale
        return float(1 / (1 + np.exp(-(x @ self.coef + self.intercept))))

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


class RAGAssistant:
    def __init__(self, passages, cfg, guard=None):
        r = cfg["retrieval"]
        self.cfg = cfg
        self.passages = passages.reset_index(drop=True)
        texts = self.passages["text"].tolist()
        self.bm25 = BM25Retriever(r["bm25_k1"], r["bm25_b"]).fit(texts)
        self.dense = LSARetriever(r["lsa_components"]).fit(texts)
        self.hybrid = HybridRetriever([self.bm25, self.dense], fusion="weighted",
                                      weights=[1.0, r["dense_weight"]])
        self.method = r.get("method", "bm25")
        self.idf = dict(zip(self.bm25.vec.get_feature_names_out(), self.bm25.idf))
        self.k = r["top_k"]
        self.guard = guard

    def retrieve(self, question):
        b = self.bm25.scores([question])[0]
        d = self.dense.scores([question])[0]
        ranking = b if self.method == "bm25" else self.hybrid.scores([question])[0]
        idx = top_k(ranking[None], self.k)[0]
        rows = self.passages.iloc[idx]
        return list(zip(rows["pid"], rows["title"], rows["text"])), b, d

    def ask(self, question):
        passages, b, d = self.retrieve(question)
        best = best_sentence(question, passages, self.idf)
        feats = guard_features(question, b, d, passages, self.idf, best)
        conf = self.guard.confidence(feats) if self.guard else 1.0
        threshold = self.guard.threshold if self.guard else 0.0
        mode = self.cfg["answer"].get("generator", "extractive")
        if mode == "extractive":
            text, cited = format_answer(best, conf, threshold)
        elif conf < threshold:
            text, cited = format_answer(best, conf, threshold)
        else:
            text, cited = generate(question, passages, self.cfg["answer"]), None
        return {"answer": text, "cited_pid": cited, "confidence": round(conf, 3),
                "sources": [(pid, title) for pid, title, _ in passages]}
