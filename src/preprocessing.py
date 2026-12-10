"""Tahap text preprocessing ulasan aplikasi EdTech.

Lima varian disediakan untuk Skenario 1:
  P1  case folding + cleaning
  P2  P1 + stopword removal
  P3  P2 + stemming (Snowball)
  P4  P2 + lemmatization (WordNet)
  P5  P4 + penghapusan kata pujian generik (domain stopword)
"""
import re
from functools import lru_cache

import nltk
from nltk.corpus import wordnet
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

VARIANTS = {
    "P1": "Case folding + cleaning",
    "P2": "P1 + stopword removal",
    "P3": "P2 + stemming (Snowball)",
    "P4": "P2 + lemmatization (WordNet)",
    "P5": "P4 + domain stopword (pujian generik)",
}

INDONESIAN_STOPWORDS = set(
    "dan yang di ke dari ini itu untuk dengan pada saya aku kami kita anda kamu dia "
    "mereka nya adalah jadi karena agar atau juga sangat lebih tidak bukan bisa dapat "
    "sudah belum masih akan ada dalam sebagai saat ketika kalau jika dong deh aja sih "
    "lah".split()
)
BRAND_STOPWORDS = set(
    "app apps application applications aap duolingo duo khan academy kahoot kahoots".split()
)
# Sisa kontraksi setelah apostrof dihapus (don't -> dont) dan singkatan percakapan.
CONTRACTION_STOPWORDS = set(
    "dont doesnt didnt isnt arent wasnt werent cant couldnt wont wouldnt shouldnt havent "
    "hasnt hadnt im ive id ill its thats theres youre youve youll theyre weve lets u ur "
    "r pls plz ok okay just really very so also even".split()
)
STOPWORDS = (
    set(ENGLISH_STOP_WORDS) | INDONESIAN_STOPWORDS | BRAND_STOPWORDS | CONTRACTION_STOPWORDS
)

# Kata pujian generik: muncul di hampir semua tema sehingga tidak membedakan isi ulasan.
DOMAIN_STOPWORDS = set(
    "good great nice best love amazing awesome excellent cool perfect super wow wonderful "
    "fantastic superb brilliant incredible lovely like thank thanks bad well".split()
)

_stemmer = SnowballStemmer("english")
_lemmatizer = WordNetLemmatizer()


def ensure_nltk():
    """Unduh WordNet bila belum ada (mis. saat pertama dijalankan di server)."""
    try:
        _lemmatizer.lemmatize("apps")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


@lru_cache(maxsize=100_000)
def _stem(token):
    return _stemmer.stem(token)


@lru_cache(maxsize=100_000)
def _lemma(token):
    # Verba dahulu (learning -> learn), lalu nomina (languages -> language).
    if len(token) <= 3:
        return token
    return _lemmatizer.lemmatize(_lemmatizer.lemmatize(token, "v"), "n")


def basic_clean(text):
    """Case folding dan cleaning: URL, HTML, angka, simbol, huruf berulang."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>|&\w+;", " ", text)
    text = re.sub(r"['’`]", "", text)               # don't -> dont
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)      # soooo -> soo
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=100_000)
def _known_english(token):
    return token in STOPWORDS or bool(wordnet.synsets(token))


def is_mostly_english(text, threshold=0.6):
    """True bila sebagian besar token dikenal kamus Inggris (WordNet/stopword).

    Menyaring ulasan berbahasa lain yang ditulis dengan huruf Latin.
    """
    tokens = [t for t in basic_clean(text).split() if len(t) > 1 and t not in INDONESIAN_STOPWORDS]
    if not tokens:
        return False
    return sum(map(_known_english, tokens)) / len(tokens) >= threshold


def preprocess(text, variant="P5"):
    """Kembalikan teks bersih (token dipisah spasi) sesuai varian."""
    tokens = [t for t in basic_clean(text).split() if len(t) > 1]
    if variant == "P1":
        return " ".join(tokens)
    tokens = [t for t in tokens if t not in STOPWORDS]
    if variant == "P3":
        tokens = [_stem(t) for t in tokens]
    elif variant in ("P4", "P5"):
        tokens = [_lemma(t) for t in tokens]
        tokens = [t for t in tokens if t not in STOPWORDS]
        if variant == "P5":
            tokens = [t for t in tokens if t not in DOMAIN_STOPWORDS]
    return " ".join(tokens)
