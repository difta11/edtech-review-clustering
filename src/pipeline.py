"""Model akhir: latih, simpan, muat, dan prediksi (dipakai notebook dan Streamlit)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .data import build_corpus, load_reviews
from .evaluation import TermScorer
from .features import RANDOM_STATE, build_vectorizer
from .preprocessing import ensure_nltk, preprocess

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "educational_app_reviews.csv"
MODEL_PATH = ROOT / "models" / "cluster_model.joblib"

FINAL = {"variant": "P2", "feature": "F5", "algorithm": "A1", "k": 6}
UNASSIGNED = "Tidak dapat dikelompokkan"

# Nama cluster diberikan manual setelah membaca kata kunci dan contoh ulasan.
# Dikaitkan ke kata penanda, bukan nomor, karena nomor cluster K-Means bersifat arbitrer.
CLUSTER_NAMES = {
    "game": "Permainan & kuis seru",
    "language": "Belajar bahasa",
    "math": "Bantuan belajar mata pelajaran",
    "pay": "Keluhan langganan, energi & iklan",
    "load": "Kendala teknis aplikasi",
    "education": "Apresiasi edukasi gratis",
}


def name_clusters(top_terms):
    names = {}
    for anchor, name in CLUSTER_NAMES.items():
        ranked = [(terms.index(anchor), c) for c, terms in top_terms.items() if anchor in terms]
        if not ranked:
            raise ValueError(f"Kata penanda '{anchor}' tidak ditemukan; periksa ulang nama cluster.")
        names[min(ranked)[1]] = name
    if len(names) != len(top_terms):
        raise ValueError("Nama cluster tidak satu-satu; baca ulang kata kunci lalu beri nama baru.")
    return names


def train(corpus):
    """Latih model akhir. Mengembalikan bundle model dan label korpus."""
    ensure_nltk()
    texts = corpus["content"].map(lambda t: preprocess(t, FINAL["variant"]))
    reference = corpus["content"].map(lambda t: preprocess(t, "P5"))
    vectorizer = build_vectorizer(FINAL["feature"])
    X = vectorizer.fit_transform(texts)
    kmeans = KMeans(FINAL["k"], n_init=10, random_state=RANDOM_STATE).fit(X)
    top_terms = TermScorer(reference).top_terms(kmeans.labels_, top_n=15)
    bundle = {"config": FINAL, "vectorizer": vectorizer, "kmeans": kmeans,
              "top_terms": top_terms, "names": name_clusters(top_terms)}
    return bundle, kmeans.labels_, X


def load_model():
    """Muat model tersimpan; latih ulang bila file tidak ada atau versi library berbeda."""
    ensure_nltk()
    try:
        bundle = joblib.load(MODEL_PATH)
        predict(bundle, ["great app to learn a new language"])
        return bundle
    except Exception:
        bundle, _, _ = train(build_corpus(load_reviews(DATA_PATH))[0])
        return bundle


def with_k(bundle, X, scorer, k):
    """Model dengan jumlah cluster lain; preprocessing dan embedding tetap memakai `bundle`.

    X dan scorer berasal dari korpus latih. Cluster diberi nama otomatis dari tiga kata
    kunci teratas dan diurutkan dari yang terbesar. k model akhir dikembalikan apa adanya.
    """
    if k == bundle["config"]["k"]:
        return bundle
    kmeans = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit(X)
    top_terms = scorer.top_terms(kmeans.labels_, top_n=15)
    by_size = np.bincount(kmeans.labels_, minlength=k).argsort()[::-1]
    names = {c: f"C{i}: " + ", ".join(top_terms[c][:3]) for i, c in enumerate(by_size, 1)}
    return {**bundle, "config": {**bundle["config"], "k": k}, "kmeans": kmeans,
            "top_terms": top_terms, "names": names}


def encode(bundle, texts):
    """Teks hasil preprocessing dan vektornya (tidak bergantung pada k)."""
    cleaned = [preprocess(t, bundle["config"]["variant"]) for t in texts]
    return cleaned, np.asarray(bundle["vectorizer"].transform(cleaned))


def predict(bundle, texts):
    """Cluster dan cosine similarity ke tiap centroid untuk daftar teks."""
    return assign(bundle, *encode(bundle, texts))


def assign(bundle, cleaned, X):
    """Seperti predict, untuk teks yang sudah melalui encode."""
    centers = bundle["kmeans"].cluster_centers_
    known = np.linalg.norm(X, axis=1) > 0            # minimal satu kata dikenal model
    labels = np.full(len(cleaned), -1)
    if known.any():
        labels[known] = bundle["kmeans"].predict(X[known])
    sims = X @ (centers / np.linalg.norm(centers, axis=1, keepdims=True)).T
    names = bundle["names"]
    result = pd.DataFrame({
        "cluster": labels,
        "nama_cluster": [names.get(c, UNASSIGNED) for c in labels],
        "kemiripan": [s[c] if c >= 0 else np.nan for c, s in zip(labels, sims)],
        "teks_bersih": cleaned,
    })
    return result, sims
