"""Sparse, dense and hybrid retrievers over a passage corpus."""
import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set(ENGLISH_STOP_WORDS)


def stem(word):
    """Very light suffix stripping, enough to match 'engines' with 'engine'."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text):
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class BM25Retriever:
    name = "BM25"

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, texts):
        self.vec = CountVectorizer(analyzer=tokenize)
        tf = self.vec.fit_transform(texts).tocsr().astype(np.float64)
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tf.data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        self.weights = (tf @ sparse.diags(self.idf)).tocsr()
        return self

    def scores(self, queries):
        q = self.vec.transform(queries)
        q.data[:] = 1.0
        return np.asarray((q @ self.weights.T).todense())


class TfidfRetriever:
    name = "TF-IDF"

    def fit(self, texts):
        self.vec = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self.doc = self.vec.fit_transform(texts)
        return self

    def scores(self, queries):
        return np.asarray((self.vec.transform(queries) @ self.doc.T).todense())


class LSARetriever:
    """Dense vectors from TF-IDF + SVD. A stand-in for neural embeddings
    that needs no model download."""
    name = "Dense (LSA)"

    def __init__(self, n_components=200, random_state=42):
        self.n_components, self.random_state = n_components, random_state

    def fit(self, texts):
        self.vec = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        x = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(self.n_components, random_state=self.random_state)
        self.doc = normalize(self.svd.fit_transform(x))
        return self

    def embed(self, queries):
        return normalize(self.svd.transform(self.vec.transform(queries)))

    def scores(self, queries):
        return self.embed(queries) @ self.doc.T


def rrf(score_mats, k=60):
    """Reciprocal rank fusion of several score matrices (queries x docs)."""
    fused = np.zeros_like(score_mats[0], dtype=float)
    for s in score_mats:
        ranks = np.argsort(np.argsort(-s, axis=1), axis=1)
        fused += 1.0 / (k + ranks + 1)
    return fused


def zscore(s):
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


class HybridRetriever:
    """Fuse several retrievers. fusion='rrf' uses ranks only; fusion='weighted'
    adds z-scored similarity scores with the given weights."""

    def __init__(self, retrievers, k=60, fusion="rrf", weights=None, name=None):
        self.retrievers, self.k, self.fusion = retrievers, k, fusion
        self.weights = weights or [1.0] * len(retrievers)
        self.name = name or f"Hybrid {fusion} (" + " + ".join(r.name for r in retrievers) + ")"

    def fit(self, texts):
        for r in self.retrievers:
            if not hasattr(r, "weights") and not hasattr(r, "doc"):
                r.fit(texts)
        return self

    def scores(self, queries):
        mats = [r.scores(queries) for r in self.retrievers]
        if self.fusion == "weighted":
            return sum(w * zscore(m) for w, m in zip(self.weights, mats))
        return rrf(mats, self.k)


def top_k(score_mat, k):
    idx = np.argpartition(-score_mat, kth=min(k, score_mat.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(score_mat, idx, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)
