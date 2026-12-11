"""Metrik internal keempat skenario untuk halaman evaluasi Streamlit.

Menghitung ulang cluster dengan konfigurasi yang sama seperti notebook, lalu menyimpan
Silhouette, Davies-Bouldin, Calinski-Harabasz, porsi cluster terbesar, dan skor berbobot.
Jalankan: python -m src.internal_metrics (perlu paket onnxruntime dan tokenizers untuk F6)
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import silhouette_score

from .data import build_corpus, load_reviews
from .evaluation import dense_indices, score_select
from .features import FEATURES, build_vectorizer
from .modeling import ALGORITHMS, fit_labels
from .pipeline import DATA_PATH, FINAL, ROOT
from .preprocessing import VARIANTS, ensure_nltk, preprocess


def main():
    ensure_nltk()
    corpus, _ = build_corpus(load_reviews(DATA_PATH))
    texts = {v: np.array(corpus["content"].map(lambda t: preprocess(t, v)), dtype=object) for v in VARIANTS}
    v, f, a = FINAL["variant"], FINAL["feature"], FINAL["algorithm"]
    runs = [(1, code, name, code, "F3", "A1", 8) for code, name in VARIANTS.items()]
    runs += [(2, code, name, v, code, "A1", 8) for code, name in FEATURES.items()]
    runs += [(3, code, name, v, f, code, 8) for code, name in ALGORITHMS.items()]
    runs += [(4, k, f"k = {k}", v, f, a, k) for k in range(2, 16)]

    rows, vectors = [], {}
    for scenario, code, name, variant, feature, algorithm, k in runs:
        if (variant, feature) not in vectors:
            vectors[variant, feature] = build_vectorizer(feature).fit_transform(
                corpus["content"] if feature == "F6" else texts[variant])   # F6 membaca teks asli
        X = vectors[variant, feature]
        labels = fit_labels(algorithm, k, X, texts[variant])
        dense = X.toarray() if sparse.issparse(X) else np.asarray(X)
        rows.append({"Skenario": scenario, "Kode": code, "Konfigurasi": name,
                     "Silhouette": silhouette_score(X, labels, metric="cosine"), **dense_indices(dense, labels),
                     "Cluster terbesar (%)": np.bincount(labels).max() / len(labels) * 100})
        print(rows[-1])
    table = pd.concat(score_select(g)[0] for _, g in pd.DataFrame(rows).groupby("Skenario", sort=False))
    table.drop(columns="Terpilih").to_csv(ROOT / "outputs" / "metrik_internal.csv", index=False)


if __name__ == "__main__":
    main()
