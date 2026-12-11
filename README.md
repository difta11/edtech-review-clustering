# Clustering Ulasan Aplikasi EdTech

Final Project Text Mining. Mengelompokkan ulasan Google Play untuk Duolingo, Khan Academy, dan Kahoot menurut temanya, lengkap dengan prototipe Streamlit.

**Model akhir:** stopword removal → word embedding PPMI-SVD (100 dimensi) → K-Means (k = 3)

## Menjalankan prototipe

Gunakan Python 3.11 atau lebih baru.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Di macOS/Linux, ganti `.venv\Scripts\python` dengan `.venv/bin/python`.

Fitur: slider jumlah cluster (k = 2 sampai 12) yang langsung memperbarui hasil, uji ulasan, jelajah cluster beserta word cloud, peta ulasan 3D dengan sumbu rating, dan hasil evaluasi. Teks masukan sebaiknya berbahasa Inggris.

## Menjalankan ulang eksperimen

Buka `Skenario_Pengujian.ipynb` dan jalankan semua sel (sekitar 5 menit). Model di `models/` dan seluruh tabel serta gambar di `outputs/` akan dibuat ulang. Metrik pada halaman evaluasi (`outputs/metrik_internal.csv`) dibuat dengan `python -m src.internal_metrics`.

Strategi tambahan (tab Per sentimen di halaman Hasil evaluasi) memisahkan ulasan menurut rating, lalu membandingkan TF-IDF + SVD, word embedding, dan semantic embedding [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (lisensi Apache-2.0, disimpan di `models/minilm/`) di tiap kelompok. Untuk menjalankannya ulang:

```powershell
.venv\Scripts\python -m pip install onnxruntime==1.32.0 tokenizers==0.23.3
.venv\Scripts\python -m src.rating_strategy
```

## Struktur dan pembagian tugas

| Penanggung jawab | Tahapan | Kode | Skenario |
|---|---|---|---|
| [Nama Anggota 1] | Data dan preprocessing | `src/data.py`, `src/preprocessing.py` | S1: variasi preprocessing |
| [Nama Anggota 2] | Representasi teks dan Streamlit | `src/features.py`, `app.py` | S2: metode ekstraksi fitur |
| [Nama Anggota 3] | Pemodelan | `src/modeling.py`, `src/pipeline.py` | S3: perbandingan algoritma |
| [Nama Anggota 4] | Evaluasi dan analisis | `src/evaluation.py` | S4: jumlah cluster (k) |

`EdTech_Text_Clustering_Topic_Modeling.ipynb` adalah eksplorasi awal yang dipakai sebagai konfigurasi pembanding.

## Dataset

[Education Review Duolingo, Khan Academy Kahoot](https://www.kaggle.com/datasets/araraltawil/educationreview-games) (Kaggle, lisensi MIT), 15.000 ulasan.
