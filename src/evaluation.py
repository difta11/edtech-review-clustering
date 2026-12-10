"""Tahap evaluasi: metrik internal, koherensi kata, dan stabilitas cluster."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from .features import _VEC, RANDOM_STATE


class TermScorer:
    """Kata kunci cluster (c-TF-IDF) dan koherensi NPMI pada satu korpus acuan."""

    def __init__(self, texts):
        self.vec = CountVectorizer(binary=True, **_VEC)
        self.B = self.vec.fit_transform(texts).astype(float).tocsc()
        self.terms = self.vec.get_feature_names_out()
        self.df = np.asarray(self.B.sum(0)).ravel()
        self.n = self.B.shape[0]

    def top_terms(self, labels, top_n=10):
        labels = np.asarray(labels)
        ids = np.unique(labels)
        rate = np.vstack([np.asarray(self.B[labels == c].mean(0)).ravel() for c in ids])
        score = rate * np.log(1 + self.n / self.df)
        return {c: self.terms[row.argsort()[::-1][:top_n]].tolist() for c, row in zip(ids, score)}

    def npmi(self, words):
        idx = [self.vec.vocabulary_[w] for w in words]
        S = self.B[:, idx]
        co = (S.T @ S).toarray() / self.n
        p = self.df[idx] / self.n
        vals = []
        for i, j in combinations(range(len(idx)), 2):
            if co[i, j] == 0:
                vals.append(-1.0)
            else:
                vals.append(np.log(co[i, j] / (p[i] * p[j])) / -np.log(co[i, j]))
        return float(np.mean(vals))

    def summary(self, labels):
        tops = list(self.top_terms(labels).values())
        return {"NPMI": np.mean([self.npmi(t) for t in tops]),
                "Diversity": len({w for t in tops for w in t}) / sum(map(len, tops))}


def stability(fit, n, n_runs=5, frac=0.8, seed=RANDOM_STATE):
    """Rata-rata ARI antarpasangan model yang dilatih pada subsampel 80% berbeda.

    fit(index_array, seed) harus mengembalikan label untuk index tersebut.
    """
    rng = np.random.default_rng(seed)
    runs = []
    for r in range(n_runs):
        idx = np.sort(rng.choice(n, int(frac * n), replace=False))
        runs.append(pd.Series(fit(idx, r), index=idx))
    scores = []
    for a, b in combinations(runs, 2):
        both = a.index.intersection(b.index)
        scores.append(adjusted_rand_score(a[both], b[both]))
    return float(np.mean(scores))


def evaluate(X, labels, scorer, fit=None):
    labels = np.asarray(labels)
    out = {"Silhouette": silhouette_score(X, labels, metric="cosine")}
    out.update(scorer.summary(labels))
    if fit is not None:
        out["Stabilitas ARI"] = stability(fit, len(labels))
    out["Cluster terbesar (%)"] = np.bincount(labels).max() / len(labels) * 100
    return out


def dense_indices(X, labels):
    """Davies-Bouldin (kecil lebih baik) dan Calinski-Harabasz (besar lebih baik)."""
    return {"Davies-Bouldin": davies_bouldin_score(X, labels),
            "Calinski-Harabasz": calinski_harabasz_score(X, labels)}


def rank_select(table, criteria, max_share=50):
    """Peringkat rata-rata atas `criteria` (besar lebih baik).

    Konfigurasi yang cluster terbesarnya > max_share% dianggap gagal memisahkan data.
    """
    t = table.copy()
    t["Peringkat rata-rata"] = t[criteria].rank(ascending=False).mean(axis=1)
    valid = t["Cluster terbesar (%)"] <= max_share
    pool = t[valid] if valid.any() else t
    best = pool["Peringkat rata-rata"].idxmin()
    t["Terpilih"] = ["✔" if i == best else "" for i in t.index]
    return t, best
