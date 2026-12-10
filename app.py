"""Prototipe Streamlit: clustering ulasan aplikasi EdTech. Jalankan: streamlit run app.py"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import ROOT, UNASSIGNED, load_model, predict

OUT = ROOT / "outputs"
BLUE = "#257de0"
# Warna mengikuti nama cluster sehingga tetap sama di semua grafik.
COLORS = {
    "Permainan & kuis seru": "#eda100",
    "Belajar bahasa": "#2a78d6",
    "Bantuan belajar mata pelajaran": "#1baf7a",
    "Keluhan langganan, energi & iklan": "#e34948",
    "Kendala teknis aplikasi": "#4a3aa7",
    "Apresiasi edukasi gratis": "#008300",
    UNASSIGNED: "#999999",
}
EXAMPLES = {
    "Belajar bahasa": "This app helps me learn Japanese and Spanish every day, the lessons are short and easy",
    "Langganan": "The new energy system ruined it, I can't finish one lesson without paying for a subscription",
    "Kendala teknis": "The app won't load, I get a blank screen every time I try to open a video on my phone",
    "Kuis": "We play this quiz game with friends and family, so much fun in class!",
}

st.set_page_config(page_title="Clustering Ulasan EdTech", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def get_model():
    return load_model()


@st.cache_data
def read(name, **kwargs):
    return pd.read_csv(OUT / name, **kwargs)


def bar(values, labels, title, fmt=".1f", height=300):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=BLUE, width=0.6,
                           text=[f"{v:{fmt}}" for v in values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=40, t=40, b=0),
                      xaxis=dict(visible=False), yaxis=dict(autorange="reversed", automargin=True))
    return fig


def read_upload(file):
    if file.name.lower().endswith(".txt"):
        lines = file.getvalue().decode("utf-8-sig", errors="replace").splitlines()
        return pd.DataFrame({"content": [x for x in lines if x.strip()]})
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(file)
    try:
        return pd.read_csv(file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")


model = get_model()
names = model["names"]
terms = {names[c]: t for c, t in model["top_terms"].items()}

st.title("Clustering Ulasan Aplikasi EdTech")
st.caption("Mengelompokkan ulasan Duolingo, Khan Academy, dan Kahoot ke enam tema. "
           "Model: word embedding PPMI-SVD + K-Means (k = 6). Masukkan ulasan berbahasa Inggris.")

tab_text, tab_file, tab_cluster, tab_eval = st.tabs(
    ["Uji satu ulasan", "Unggah file", "Jelajahi cluster", "Hasil evaluasi"])

with tab_text:
    st.session_state.setdefault("review", EXAMPLES["Langganan"])
    st.write("Contoh:")
    for col, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state["review"] = text
    review = st.text_area("Teks ulasan", key="review", height=110)
    if st.button("Kelompokkan", type="primary") or review.strip():
        result, sims = predict(model, [review])
        row = result.iloc[0]
        if row["cluster"] < 0:
            st.warning("Ulasan ini tidak dapat dikelompokkan karena tidak memuat kata yang dikenal model. "
                       "Gunakan ulasan berbahasa Inggris yang lebih panjang.")
        else:
            left, right = st.columns([1, 1.3])
            with left:
                st.subheader(row["nama_cluster"])
                st.write("**Kata kunci cluster:** " + ", ".join(terms[row["nama_cluster"]][:8]))
                st.write("**Hasil preprocessing:** " + row["teks_bersih"])
                top2 = sorted(sims[0])[-2:]
                if top2[1] - top2[0] < 0.05:
                    st.info("Dua tema teratas hampir sama dekat, jadi ulasan ini mungkin membahas keduanya.")
            with right:
                order = sims[0].argsort()[::-1]
                st.plotly_chart(bar(sims[0][order], [names[c] for c in order],
                                    "Kemiripan terhadap pusat tiap cluster (cosine)", ".2f"), width="stretch")

with tab_file:
    st.write("Unggah CSV atau XLSX yang memiliki kolom teks, atau TXT dengan satu ulasan per baris.")
    upload = st.file_uploader("File ulasan", type=["csv", "xlsx", "txt"])
    if upload:
        try:
            data = read_upload(upload)
        except Exception as error:
            st.error(f"File tidak dapat dibaca: {error}")
            data = pd.DataFrame()
        if not data.empty:
            columns = list(data.columns)
            column = st.selectbox("Kolom teks", columns,
                                  index=columns.index("content") if "content" in columns else 0)
            result, _ = predict(model, data[column].fillna("").astype(str))
            output = data.reset_index(drop=True).assign(
                nama_cluster=result["nama_cluster"], kemiripan=result["kemiripan"].round(3))
            counts = output["nama_cluster"].value_counts()
            a, b = st.columns(2)
            a.metric("Jumlah ulasan", f"{len(output):,}".replace(",", "."))
            b.metric("Tidak dapat dikelompokkan", int(counts.get(UNASSIGNED, 0)))
            st.plotly_chart(bar(counts.values, counts.index, "Jumlah ulasan per cluster", ".0f"), width="stretch")
            st.dataframe(output, width="stretch", hide_index=True)
            st.download_button("Unduh hasil (CSV)", output.to_csv(index=False).encode("utf-8-sig"),
                               "hasil_clustering.csv", "text/csv")

with tab_cluster:
    reviews = read("hasil_clustering.csv")
    apps = sorted(reviews["app"].unique())
    chosen = st.multiselect("Aplikasi", apps, default=apps)
    view = reviews[reviews["app"].isin(chosen)]
    if view.empty:
        st.info("Pilih minimal satu aplikasi.")
    else:
        fig = px.scatter(view.assign(ulasan=view["content"].str.slice(0, 90)), x="x", y="y",
                         color="nama_cluster", color_discrete_map=COLORS, render_mode="webgl",
                         category_orders={"nama_cluster": list(COLORS)},
                         hover_data={"x": False, "y": False, "ulasan": True, "app": True, "score": True})
        fig.update_traces(marker=dict(size=5, opacity=0.75))
        fig.update_layout(title="Peta ulasan (t-SNE)", height=520, margin=dict(l=0, r=0, t=40, b=0),
                          legend=dict(title="", itemsizing="constant"),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(fig, width="stretch")
        st.caption("Jarak pada peta hanya pendekatan dua dimensi. Klik nama di legenda untuk menyembunyikan cluster.")

        name = st.selectbox("Cluster", list(terms))
        part = view[view["nama_cluster"] == name]
        a, b, c = st.columns(3)
        a.metric("Jumlah ulasan", f"{len(part):,}".replace(",", "."))
        b.metric("Rata-rata rating", f"{part['score'].mean():.2f}" if len(part) else "-")
        c.metric("Rating 1-2", f"{(part['score'] <= 2).mean() * 100:.1f}%" if len(part) else "-")
        st.write("**Kata kunci:** " + ", ".join(terms[name]))
        st.dataframe(part[["app", "score", "date", "content"]].head(200), width="stretch", hide_index=True)
    with st.expander("Word cloud semua cluster", expanded=False):
        st.image(str(OUT / "figures" / "wordcloud.png"))

with tab_eval:
    st.write("NPMI, Diversity, Stabilitas ARI, dan Silhouette: makin besar makin baik. "
             "Cluster terbesar di atas 50% berarti data gagal dipisahkan.")
    scenarios = {
        "Skenario 1: preprocessing": ("s1_preprocessing.csv", "Perbedaan antarvarian kecil. P3 dan P5 gugur karena cluster terbesarnya di atas 50%. P2 dan P4 seri, lalu P2 dipilih karena NPMI-nya lebih tinggi."),
        "Skenario 2: ekstraksi fitur": ("s2_fitur.csv", "Word embedding unggul pada koherensi dan keragaman kata kunci. Silhouette di sini tidak sebanding antarbaris karena ruang fiturnya berbeda."),
        "Skenario 3: algoritma": ("s3_algoritma.csv", "K-Means mendapat rata-rata peringkat terbaik."),
        "Skenario 4: jumlah cluster": ("s4_jumlah_cluster.csv", "Aturan peringkat memilih k = 3. Model akhir memakai k = 6 agar keluhan teknis dan keluhan langganan terpisah."),
    }
    scenario = st.selectbox("Skenario", list(scenarios))
    filename, note = scenarios[scenario]
    table = read(filename).fillna("")
    st.info(note)
    metric = st.radio("Metrik", ["NPMI", "Diversity", "Stabilitas ARI", "Silhouette", "Cluster terbesar (%)"], horizontal=True)
    if "jumlah" in filename:
        fig = px.line(table, x="Kode", y=metric, markers=True, color_discrete_sequence=[BLUE])
        fig.update_layout(height=320, xaxis=dict(title="Jumlah cluster (k)", dtick=1), margin=dict(l=0, r=0, t=20, b=0))
        fig.add_vline(x=6, line_dash="dot", line_color="#999999", annotation_text="model akhir")
    else:
        fig = bar(table[metric], table["Konfigurasi"], metric, ".1f" if "%" in metric else ".3f", 280)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(table.round(3), width="stretch", hide_index=True)
