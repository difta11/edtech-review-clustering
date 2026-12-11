"""Strategi tambahan: clustering bertingkat menurut sentimen.

Tingkat 1 memisahkan ulasan menurut rating (negatif 1-2, netral 3, positif 4-5).
Tingkat 2 menjalankan K-Means di tiap kelompok dengan tiga representasi: TF-IDF + SVD,
word embedding PPMI-SVD, dan semantic embedding (all-MiniLM-L6-v2).
Jalankan: python -m src.rating_strategy (perlu paket onnxruntime dan tokenizers)
"""
import numpy as np
import pandas as pd

from .evaluation import TermScorer, dense_indices, evaluate
from .features import build_vectorizer
from .modeling import fit_labels
from .pipeline import FINAL, ROOT, name_clusters
from .preprocessing import ensure_nltk, preprocess
from .semantic import semantic_encode

GROUPS = {"Negatif": (1, 2), "Netral": (3, 3), "Positif": (4, 5)}
REPRESENTATIONS = ["TF-IDF + SVD", "Word embedding", "Semantic embedding"]
CHOSEN = "Semantic embedding"
K_RANGE = range(2, 9)


def select_k(table):
    """Peringkat rata-rata Silhouette, DBI, dan Calinski-Harabasz di antara k yang cluster
    terbesarnya tidak lebih dari 50%. Bila seri, dipilih Silhouette tertinggi."""
    t = table[table["Cluster terbesar (%)"] <= 50].set_index("k")
    rank = (t["Silhouette"].rank(ascending=False) + t["Davies-Bouldin"].rank()
            + t["Calinski-Harabasz"].rank(ascending=False))
    return int(t.loc[rank == rank.min(), "Silhouette"].idxmax())


def main():
    ensure_nltk()
    reviews = pd.read_csv(ROOT / "outputs" / "hasil_clustering.csv")
    texts = np.array([preprocess(t, FINAL["variant"]) for t in reviews["content"]], dtype=object)
    reference = np.array([preprocess(t, "P5") for t in reviews["content"]], dtype=object)
    vectors = dict(zip(REPRESENTATIONS, (
        np.asarray(build_vectorizer("F4").fit_transform(texts)),
        np.asarray(build_vectorizer("F5").fit_transform(texts)),
        semantic_encode(reviews["content"]))))

    rows, result = [], reviews[["reviewId"]].assign(kelompok="", nama_cluster="")
    for group, (low, high) in GROUPS.items():
        mask = reviews["score"].between(low, high).to_numpy()
        scorer, labels = TermScorer(reference[mask]), {}
        for name, X in vectors.items():
            for k in K_RANGE:
                labels[name, k] = y = fit_labels("A1", k, X[mask], texts[mask])
                rows.append({"Kelompok": group, "Representasi": name, "k": k,
                             **evaluate(X[mask], y, scorer), **dense_indices(X[mask], y)})
        table = pd.DataFrame(rows).query("Kelompok == @group and Representasi == @CHOSEN")
        k = select_k(table)
        for row in rows:
            if row["Kelompok"] == group:
                row["k terpilih"] = row["k"] == k
        y = labels[CHOSEN, k]
        names = name_clusters(y, scorer.top_terms(y, top_n=15))
        result.loc[mask, "kelompok"] = group
        result.loc[mask, "nama_cluster"] = [names[c] for c in y]
        print(group, mask.sum(), "ulasan, k =", k, list(names.values()))
    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "strategi_rating_metrik.csv", index=False)
    result.to_csv(ROOT / "outputs" / "strategi_rating_cluster.csv", index=False)


if __name__ == "__main__":
    main()
