"""Tahap pengumpulan data: pemuatan, validasi, dan pemilihan korpus."""
import pandas as pd

from .preprocessing import basic_clean, is_mostly_english, preprocess

MIN_TOKENS = 3
REQUIRED = ["app", "reviewId", "content", "score", "thumbsUpCount", "date", "appVersion"]


def load_reviews(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom tidak ditemukan: {sorted(missing)}")
    df["content"] = df["content"].fillna("").astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def build_corpus(df):
    """Korpus pemodelan tetap untuk semua skenario, beserta jumlah baris tiap saringan."""
    steps = [("Data mentah", len(df))]
    d = df.drop_duplicates("reviewId").copy()
    steps.append(("Hapus reviewId duplikat", len(d)))
    d["basic"] = d["content"].map(basic_clean)
    d = d[d["basic"] != ""]
    steps.append(("Hapus teks tanpa huruf Latin", len(d)))
    d = d.drop_duplicates("basic")
    steps.append(("Hapus teks duplikat", len(d)))
    d = d[d["content"].map(is_mostly_english)]
    steps.append(("Hapus ulasan non-Inggris", len(d)))
    d = d[d["content"].map(lambda t: len(preprocess(t, "P5").split()) >= MIN_TOKENS)]
    steps.append((f"Hapus ulasan < {MIN_TOKENS} kata bermakna", len(d)))
    return d.reset_index(drop=True), pd.DataFrame(steps, columns=["Tahap", "Jumlah ulasan"])
