"""Tahap representasi teks (Skenario 2).

  F1 BoW unigram           F2 TF-IDF unigram        F3 TF-IDF unigram + bigram
  F4 F3 + SVD (LSA)        F5 word embedding (PPMI-SVD) dirata-rata berbobot IDF
  F6 semantic embedding (MiniLM), masukannya teks ulasan asli
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, normalize

RANDOM_STATE = 42
FEATURES = {
    "F1": "BoW (unigram)",
    "F2": "TF-IDF (unigram)",
    "F3": "TF-IDF (unigram + bigram)",
    "F4": "TF-IDF (uni+bigram) + SVD",
    "F5": "Word embedding (PPMI-SVD)",
    "F6": "Semantic embedding (MiniLM)",
}
_VEC = dict(min_df=5, max_df=0.5, token_pattern=r"(?u)\b\w\w+\b")


class WordEmbeddingVectorizer(BaseEstimator, TransformerMixin):
    """Vektor kata dari faktorisasi SVD matriks PPMI, dirata-rata per dokumen (bobot IDF).

    Dilatih pada korpus ulasan sendiri sehingga tidak memerlukan model eksternal.
    """

    def __init__(self, dim=100, min_df=5, random_state=RANDOM_STATE):
        self.dim = dim
        self.min_df = min_df
        self.random_state = random_state

    def fit(self, texts, y=None):
        self.tfidf_ = TfidfVectorizer(min_df=self.min_df, max_df=0.5,
                                      token_pattern=_VEC["token_pattern"])
        self.tfidf_.fit(texts)
        counts = CountVectorizer(vocabulary=self.tfidf_.vocabulary_, binary=True,
                                 token_pattern=_VEC["token_pattern"]).transform(texts)
        cooc = (counts.T @ counts).astype(float).tocoo()
        keep = cooc.row != cooc.col                      # konteks = ulasan yang sama
        row, col, val = cooc.row[keep], cooc.col[keep], cooc.data[keep]
        marg = np.bincount(row, weights=val, minlength=counts.shape[1])
        pmi = np.log(val * val.sum() / (marg[row] * marg[col]))
        pos = pmi > 0
        ppmi = sparse.csr_matrix((pmi[pos], (row[pos], col[pos])), shape=cooc.shape)
        svd = TruncatedSVD(min(self.dim, ppmi.shape[0] - 1), random_state=self.random_state)
        self.word_vectors_ = normalize(svd.fit_transform(ppmi) / np.sqrt(svd.singular_values_))
        return self

    def transform(self, texts):
        return normalize(self.tfidf_.transform(texts) @ self.word_vectors_)


class SemanticVectorizer(BaseEstimator, TransformerMixin):
    """Vektor kalimat all-MiniLM-L6-v2. Perlu paket onnxruntime dan tokenizers."""

    def fit(self, texts, y=None):
        return self

    def transform(self, texts):
        from .semantic import semantic_encode            # dimuat hanya bila F6 dipakai
        return semantic_encode(texts)


def build_vectorizer(feature, dim=100):
    if feature == "F1":
        return Pipeline([("bow", CountVectorizer(**_VEC)), ("norm", Normalizer())])
    if feature == "F2":
        return TfidfVectorizer(sublinear_tf=True, **_VEC)
    tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), **_VEC)
    if feature == "F3":
        return tfidf
    if feature == "F4":
        return Pipeline([("tfidf", tfidf),
                         ("svd", TruncatedSVD(dim, random_state=RANDOM_STATE)),
                         ("norm", Normalizer())])
    if feature == "F5":
        return WordEmbeddingVectorizer(dim=dim)
    if feature == "F6":
        return SemanticVectorizer()
    raise ValueError(f"Representasi tidak dikenal: {feature}")
