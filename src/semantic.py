"""Semantic embedding kalimat dengan all-MiniLM-L6-v2 (Sentence-BERT), dijalankan lewat ONNX.

Model sudah dilatih sebelumnya sehingga kalimat bermakna mirip berdekatan walaupun katanya
berbeda. Masukannya teks ulasan asli, bukan teks hasil stopword removal.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "minilm"
MAX_TOKENS = 128


@lru_cache(maxsize=1)
def _load():
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    return tokenizer, ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"])


def semantic_encode(texts, batch=64):
    """Vektor 384 dimensi per teks (rata-rata token, panjang 1)."""
    tokenizer, session = _load()
    texts = [str(t) for t in texts]
    inputs = {i.name for i in session.get_inputs()}
    out = np.zeros((len(texts), 384), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])          # teks sepanjang sama dikelompokkan
    for start in range(0, len(texts), batch):
        idx = order[start:start + batch]
        enc = tokenizer.encode_batch([texts[i] for i in idx])
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64), "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask)}
        hidden = session.run(None, {n: v for n, v in feed.items() if n in inputs})[0]
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        out[idx] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return out
