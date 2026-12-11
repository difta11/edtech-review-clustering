# Clustering Ulasan Aplikasi EdTech

Final Project Text Mining. Mengelompokkan ulasan Google Play untuk Duolingo, Khan Academy, dan Kahoot menurut temanya, lengkap dengan prototipe Streamlit.

**Model akhir:** lemmatization + penghapusan stopword umum dan domain → word embedding PPMI-SVD (100 dimensi) → K-Means (k = 4)

Konfigurasi dipilih dengan skor berbobot: Silhouette 40%, Davies-Bouldin 40%, dan Calinski-Harabasz 20%. Porsi cluster terbesar hanya dipakai sebagai diagnostik.

## Menjalankan prototipe

Gunakan Python 3.11 atau lebih baru.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Di macOS/Linux, ganti `.venv\Scripts\python` dengan `.venv/bin/python`.

Fitur: slider jumlah cluster (k = 2 sampai 12) yang langsung memperbarui hasil, uji ulasan, jelajah cluster beserta word cloud, peta ulasan 3D dengan sumbu Z rating atau t-SNE, dan hasil evaluasi. Teks masukan sebaiknya berbahasa Inggris.

## Menjalankan ulang eksperimen

Eksperimen memakai semantic embedding [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (lisensi Apache-2.0, disimpan di `models/minilm/`), yang memerlukan dua paket tambahan. Aplikasi Streamlit tidak memerlukannya.

```powershell
.venv\Scripts\python -m pip install onnxruntime==1.32.0 tokenizers==0.23.3
```

Buka `Skenario_Pengujian.ipynb` dan jalankan semua sel (sekitar 10 menit). Model di `models/` dan seluruh tabel serta gambar di `outputs/` akan dibuat ulang. Metrik pada halaman evaluasi (`outputs/metrik_internal.csv`) dibuat dengan `python -m src.internal_metrics`.

Percobaan tambahan `python -m src.rating_strategy` memisahkan ulasan menurut rating, lalu membandingkan ketiga representasi di tiap kelompok. Hasilnya disimpan di `outputs/strategi_rating_*.csv` dan tidak ditampilkan di aplikasi.

## Struktur dan pembagian tugas

| Penanggung jawab | Tahapan | Kode | Skenario |
|---|---|---|---|
| Moch. Dafy Irwansyah | Data dan preprocessing | `src/data.py`, `src/preprocessing.py` | S1: variasi preprocessing |
| Difta Raditya Pratama | Representasi teks dan Streamlit | `src/features.py`, `app.py` | S2: metode ekstraksi fitur |
| Constantine Calvin G. | Pemodelan | `src/modeling.py`, `src/pipeline.py` | S3: perbandingan algoritma |
| Yafi Muhamad Faldin | Evaluasi dan analisis | `src/evaluation.py` | S4: jumlah cluster (k) |

`EdTech_Text_Clustering_Topic_Modeling.ipynb` adalah eksplorasi awal yang dipakai sebagai konfigurasi pembanding.

## Dataset

[Education Review Duolingo, Khan Academy Kahoot](https://www.kaggle.com/datasets/araraltawil/educationreview-games) (Kaggle, lisensi MIT), 15.000 ulasan.
