"""Tahap pemodelan clustering (Skenario 3)."""
import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.mixture import GaussianMixture

from .features import _VEC, RANDOM_STATE

ALGORITHMS = {
    "A1": "K-Means",
    "A2": "Agglomerative (Ward)",
    "A3": "Gaussian Mixture (diagonal)",
    "A4": "NMF (topic dominan)",
    "A5": "LDA (topic dominan)",
}


def fit_labels(algorithm, k, X, texts, seed=RANDOM_STATE, n_init=10):
    """Label cluster tiap dokumen. A1-A3 memakai X; A4/A5 memakai matriks kata dari texts."""
    texts = list(texts)
    if algorithm == "A1":
        return KMeans(k, n_init=n_init, random_state=seed).fit_predict(X)
    if algorithm in ("A2", "A3"):
        dense = X.toarray() if sparse.issparse(X) else np.asarray(X)
        if algorithm == "A2":
            return AgglomerativeClustering(k, linkage="ward").fit_predict(dense)
        return GaussianMixture(k, covariance_type="diag", reg_covar=1e-4,
                               n_init=2, random_state=seed).fit_predict(dense)
    if algorithm == "A4":
        M = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), **_VEC).fit_transform(texts)
        return NMF(k, init="nndsvda", random_state=seed, max_iter=500).fit_transform(M).argmax(1)
    if algorithm == "A5":
        M = CountVectorizer(**_VEC).fit_transform(texts)
        return LatentDirichletAllocation(k, max_iter=20, random_state=seed,
                                         n_jobs=-1).fit_transform(M).argmax(1)
    raise ValueError(f"Algoritma tidak dikenal: {algorithm}")
