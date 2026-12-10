"""Prototipe Streamlit: clustering ulasan aplikasi EdTech. Jalankan: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linear_sum_assignment

from src.evaluation import TermScorer
from src.pipeline import FINAL, ROOT, UNASSIGNED, assign, encode, load_model, with_k
from src.preprocessing import preprocess

OUT = ROOT / "outputs"
ACCENT = "#5b5bd6"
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
EXTRA_COLORS = ["#e87ba4", "#17b3c4", "#8a5a2b", "#b0488f", "#9bbf30", "#1f3a5f"]
ALL = "Semua cluster"
K_FINAL, K_MIN, K_MAX = FINAL["k"], 2, 12
K_BEST = 3      # peringkat terbaik Skenario 4; pembanding di kartu metrik
EXAMPLES = {
    "Belajar bahasa": "This app helps me learn Japanese and Spanish every day, the lessons are short and easy",
    "Langganan": "The new energy system ruined it, I can't finish one lesson without paying for a subscription",
    "Kendala teknis": "The app won't load, I get a blank screen every time I try to open a video on my phone",
    "Kuis": "We play this quiz game with friends and family, so much fun in class!",
}

st.set_page_config(page_title="Clustering Ulasan EdTech", page_icon="📚", layout="wide")
st.html("""<style>
.stMainBlockContainer {padding-top: 5rem}
/* Kartu metrik ringkas: angka di kiri, grafik kecil di kanan. */
[data-testid="stMetric"]:has([data-testid="stMetricChart"]) {display: flex; align-items: center}
[data-testid="stMetric"]:has([data-testid="stMetricChart"]) > div:first-child {flex: none; padding: .7rem .9rem}
[data-testid="stMetric"]:has([data-testid="stMetricChart"]) > div:last-child {flex: 1; min-width: 0; padding-right: .9rem}
[data-testid="stMetricChart"] {margin: 0 !important; width: 100%}
/* Batang ukuran cluster dapat diklik. */
.st-key-size_card .nsewdrag {cursor: pointer !important}
</style>""")


@st.cache_resource(show_spinner="Memuat model...")
def get_model():
    return load_model()


@st.cache_resource(show_spinner="Menyiapkan data ulasan...")
def get_corpus():
    """Vektor korpus latih dan penilai kata kunci, dipakai ulang untuk semua nilai k."""
    texts = read("hasil_clustering.csv")["content"]
    return encode(get_model(), texts)[1], TermScorer([preprocess(t, "P5") for t in texts])


@st.cache_resource(show_spinner="Mengelompokkan ulang...")
def get_model_k(k):
    return with_k(get_model(), *get_corpus(), k)


@st.cache_data(show_spinner="Memproses teks...", max_entries=10)
def encode_cached(texts):
    return encode(get_model(), texts)


def cluster_colors(model):
    """Warna per nama cluster. Tiap cluster mewarisi warna tema k = 6 yang paling mirip,
    sehingga peta tetap mudah dibandingkan saat k diubah."""
    base = get_model()
    unit = lambda m: m["kmeans"].cluster_centers_ / np.linalg.norm(
        m["kmeans"].cluster_centers_, axis=1, keepdims=True)
    rows, cols = linear_sum_assignment(-unit(model) @ unit(base).T)
    matched = {r: COLORS[base["names"][c]] for r, c in zip(rows, cols)}
    extra = iter(EXTRA_COLORS)
    colors = {name: matched.get(c) or next(extra) for c, name in model["names"].items()}
    return {**colors, UNASSIGNED: COLORS[UNASSIGNED]}


@st.cache_data
def read(name, **kwargs):
    return pd.read_csv(OUT / name, **kwargs)


def bar(values, labels, fmt=".1f", height=300, color=ACCENT):
    values = list(values)
    fig = go.Figure(go.Bar(x=values, y=list(labels), orientation="h", marker_color=color, width=0.62,
                           text=[f"{v:{fmt}}" for v in values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=0, r=44, t=4, b=0), barcornerradius=6,
                      xaxis=dict(visible=False), yaxis=dict(autorange="reversed", automargin=True, ticksuffix="  "))
    return fig


def card(title, caption=None, key=None):
    """Kartu bento: kotak membulat dengan judul dan keterangan singkat."""
    box = st.container(border=True, height="stretch", key=key)
    box.subheader(title, anchor=False)
    if caption:
        box.caption(caption)
    return box


def number(value):
    return f"{value:,}".replace(",", ".")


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


def k_slider():
    """Slider k. Nilainya disalin ke state tersendiri agar bertahan saat pindah halaman."""
    st.session_state["k_widget"] = st.session_state["k"]
    st.slider("**Jumlah cluster (k)**", K_MIN, K_MAX, key="k_widget",
              on_change=lambda: st.session_state.update(k=st.session_state["k_widget"]),
              help="Semua halaman langsung dihitung ulang dengan K-Means memakai nilai ini.")


def kpi_cards():
    """Metrik Skenario 4 pada k terpilih; grafik kecil menunjukkan nilainya untuk semua k."""
    table = read("s4_jumlah_cluster.csv").set_index("Kode").loc[K_MIN:K_MAX]
    cards = [
        ("Koherensi (NPMI)", "NPMI", "{:.3f}", "area", "normal",
         "Seberapa sering kata kunci satu cluster muncul bersama. Makin besar makin baik."),
        ("Stabilitas (ARI)", "Stabilitas ARI", "{:.3f}", "line", "normal",
         "Kemiripan hasil bila model dilatih pada sampel 80% yang berbeda. Makin besar makin baik."),
        ("Silhouette", "Silhouette", "{:.3f}", "bar", "normal",
         "Seberapa terpisah antarcluster. Makin besar makin baik."),
        ("Cluster terbesar", "Cluster terbesar (%)", "{:.1f}%", "bar", "off",
         "Porsi ulasan di cluster terbesar. Di atas 50% berarti data gagal dipisahkan."),
    ]
    for col, (label, name, fmt, kind, better, info) in zip(st.columns(4), cards):
        value, best = table.loc[k, name], table.loc[K_BEST, name]
        diff = round(value - best, 1 if "%" in name else 3)
        delta = "pembanding" if k == K_BEST else f"{diff:+.1f}" if "%" in name else f"{diff:+.3f}"
        col.metric(label, fmt.format(value), delta, delta_color=better if diff else "off",
                   delta_arrow="auto" if diff else "off", help=info, border=True, height="stretch",
                   chart_data=table[name].round(3).tolist(), chart_type=kind,
                   delta_description=None if k == K_BEST else f"vs k = {K_BEST}")


def page_overview():
    kpi_cards()
    reviews = read("hasil_clustering.csv").assign(
        nama_cluster=[names[c] for c in model["kmeans"].labels_])
    apps = sorted(reviews["app"].unique())
    left, right = st.columns([1.45, 1])
    map_card = left.container(border=True, height="stretch")
    head, controls = map_card.columns([1, 1.15], gap="medium")
    head.subheader("Peta ulasan", anchor=False)
    head.caption("Satu titik adalah satu ulasan. Posisi titik tetap, warnanya mengikuti cluster.")
    with controls:
        chosen = st.pills("Aplikasi", apps, selection_mode="multi", default=apps, label_visibility="collapsed")
        k_slider()
    view = reviews[reviews["app"].isin(chosen)]
    if view.empty:
        map_card.info("Pilih minimal satu aplikasi.")
        return
    counts = view["nama_cluster"].value_counts()
    # Cluster yang batangnya diklik; dibaca dari state karena peta digambar sebelum grafik batang.
    size_key = f"size_{k}"
    picked = st.session_state.get(size_key, {}).get("selection", {}).get("points", [])
    focus = picked[0]["y"] if picked and picked[0]["y"] in counts.index else ALL
    shown = {n: c if focus in (ALL, n) else "#dcdce4" for n, c in colors.items()}

    with map_card:
        fig = px.scatter(view.assign(ulasan=view["content"].str.slice(0, 90)), x="x", y="y",
                         color="nama_cluster", color_discrete_map=shown, render_mode="webgl",
                         # cluster yang disorot digambar terakhir agar tidak tertutup
                         category_orders={"nama_cluster": sorted(names.values(), key=lambda n: n == focus)},
                         hover_data={"x": False, "y": False, "ulasan": True, "app": True, "score": True})
        fig.update_traces(marker=dict(size=5, opacity=0.75))
        fig.update_layout(height=460, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(fig, width="stretch")
    with right, card("Ukuran cluster", "Klik batang untuk menyorot cluster itu, klik lagi untuk membatalkan.", "size_card"):
        # Warna batang tidak diubah saat disorot; Plotly sendiri yang meredupkan batang lain.
        fig = bar(counts.values, counts.index, ".0f", 460, [colors[n] for n in counts.index])
        fig.update_layout(hovermode="y")      # satu baris penuh dapat diklik, bukan hanya batangnya
        st.plotly_chart(fig, width="stretch", key=size_key, on_select="rerun", selection_mode="points",
                        config={"displayModeBar": False})

    with card("Daftar cluster", "Isi tiap cluster untuk aplikasi yang dipilih"):
        rows = []
        for name in counts.index:
            score = view.loc[view["nama_cluster"] == name, "score"]
            rows.append({"nama_cluster": name, "ulasan": len(score), "porsi": len(score) / len(view) * 100,
                         "rating": score.mean(), "sebaran": [int((score == s).sum()) for s in range(1, 6)],
                         "rendah": (score <= 2).mean() * 100, "kata": terms[name][:6]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height="content", column_config={
            "nama_cluster": st.column_config.TextColumn("Cluster", width=260),
            "ulasan": "Ulasan",
            "porsi": st.column_config.ProgressColumn("Porsi", format="%.1f%%", min_value=0, max_value=100),
            "rating": st.column_config.NumberColumn("Rating", format="%.2f"),
            "sebaran": st.column_config.BarChartColumn("Rating 1 sampai 5", color=ACCENT),
            "rendah": st.column_config.NumberColumn("Rating 1-2", format="%.1f%%"),
            "kata": st.column_config.ListColumn("Kata kunci", width="large")})

    part = view if focus == ALL else view[view["nama_cluster"] == focus]
    with card("Contoh ulasan", f"{focus}, {number(len(part))} ulasan" + (" (200 pertama)" if len(part) > 200 else "")):
        st.dataframe(part[["nama_cluster", "app", "score", "date", "content"]].head(200), width="stretch",
                     hide_index=True, height=320, column_config={
                         "nama_cluster": "Cluster", "app": "Aplikasi", "score": "Rating", "date": "Tanggal",
                         "content": st.column_config.TextColumn("Ulasan", width="large")})
    if k == K_FINAL:
        with card("Word cloud", "Kata yang paling menonjol di tiap tema"):
            st.image(str(OUT / "figures" / "wordcloud.png"))


def page_text():
    left, right = st.columns(2)
    with left, card("Ulasan", "Tulis ulasan berbahasa Inggris atau pilih contoh"):
        st.session_state.setdefault("review", EXAMPLES["Langganan"])
        with st.container(horizontal=True):
            for label, text in EXAMPLES.items():
                st.button(label, on_click=lambda t=text: st.session_state.update(review=t))
        review = st.text_area("Teks ulasan", key="review", height=150)
        st.button("Kelompokkan", type="primary")
    result, sims = assign(model, *encode_cached([review]))
    row = result.iloc[0]
    with right, card("Hasil"):
        if row["cluster"] < 0:
            st.warning("Ulasan ini tidak dapat dikelompokkan karena tidak memuat kata yang dikenal model. "
                       "Gunakan ulasan berbahasa Inggris yang lebih panjang.")
            return
        name = row["nama_cluster"]
        st.header(name, anchor=False)
        st.write("**Kata kunci cluster**")
        st.markdown(" ".join(f":violet-badge[{t}]" for t in terms[name][:8]))
        st.write("**Hasil preprocessing**")
        st.write(row["teks_bersih"])
        top2 = sorted(sims[0])[-2:]
        if top2[1] - top2[0] < 0.05:
            st.info("Dua cluster teratas hampir sama dekat, jadi ulasan ini mungkin membahas keduanya.")
    with card("Kedekatan dengan tiap cluster", "Cosine similarity ke pusat cluster. Makin besar makin mirip."):
        order = sims[0].argsort()[::-1]
        st.plotly_chart(bar(sims[0][order], [names[c] for c in order], ".2f", bar_height,
                            [colors[names[c]] for c in order]), width="stretch")


def page_file():
    with card("Unggah file", "CSV atau XLSX yang memiliki kolom teks, atau TXT dengan satu ulasan per baris"):
        upload = st.file_uploader("File ulasan", type=["csv", "xlsx", "txt"], label_visibility="collapsed")
        if not upload:
            return
        try:
            data = read_upload(upload)
        except Exception as error:
            st.error(f"File tidak dapat dibaca: {error}")
            return
        if data.empty:
            st.warning("File ini tidak berisi ulasan.")
            return
        columns = list(data.columns)
        column = st.selectbox("Kolom teks", columns, index=columns.index("content") if "content" in columns else 0)
    result, _ = assign(model, *encode_cached(data[column].fillna("").astype(str).tolist()))
    output = data.reset_index(drop=True).assign(
        nama_cluster=result["nama_cluster"], kemiripan=result["kemiripan"].round(3))
    counts = output["nama_cluster"].value_counts()
    left, right = st.columns([1, 2.6])
    with left:
        st.metric("Jumlah ulasan", number(len(output)), border=True)
        st.metric("Cluster terisi", f"{len(counts.drop(UNASSIGNED, errors='ignore'))} dari {k}", border=True)
        st.metric("Tidak dapat dikelompokkan", int(counts.get(UNASSIGNED, 0)), border=True)
    with right, card("Jumlah ulasan per cluster"):
        st.plotly_chart(bar(counts.values, counts.index, ".0f", bar_height, [colors[n] for n in counts.index]),
                        width="stretch")
    with card("Hasil per ulasan"):
        st.dataframe(output, width="stretch", hide_index=True)
        st.download_button("Unduh hasil (CSV)", output.to_csv(index=False).encode("utf-8-sig"),
                           "hasil_clustering.csv", "text/csv", type="primary")


def page_eval():
    kpi_cards()
    scenarios = {
        "Skenario 1: preprocessing": ("s1_preprocessing.csv", "Perbedaan antarvarian kecil. P3 dan P5 gugur karena cluster terbesarnya di atas 50%. P2 dan P4 seri, lalu P2 dipilih karena NPMI-nya lebih tinggi."),
        "Skenario 2: ekstraksi fitur": ("s2_fitur.csv", "Word embedding unggul pada koherensi dan keragaman kata kunci. Silhouette di sini tidak sebanding antarbaris karena ruang fiturnya berbeda."),
        "Skenario 3: algoritma": ("s3_algoritma.csv", "K-Means mendapat rata-rata peringkat terbaik."),
        "Skenario 4: jumlah cluster": ("s4_jumlah_cluster.csv", "Aturan peringkat memilih k = 3. Model akhir memakai k = 6 agar keluhan teknis dan keluhan langganan terpisah."),
    }
    with st.container(border=True):
        a, b = st.columns([1, 1.6])
        scenario = a.selectbox("Skenario", list(scenarios), index=3)
        metric = b.segmented_control("Metrik", ["NPMI", "Diversity", "Stabilitas ARI", "Silhouette", "Cluster terbesar (%)"],
                                     default="NPMI", required=True)
    filename, note = scenarios[scenario]
    table = read(filename).fillna("")
    with card(f"{metric} per konfigurasi", note):
        if "jumlah" in filename:
            fig = px.area(table, x="Kode", y=metric, markers=True, color_discrete_sequence=[ACCENT])
            fig.update_traces(fillcolor="rgba(91, 91, 214, 0.15)")
            fig.update_layout(height=340, xaxis=dict(title="Jumlah cluster (k)", dtick=1, showgrid=False,
                                                     range=[1.7, table["Kode"].max() + 0.3]),
                              yaxis=dict(title="", gridcolor="#ececf2"), margin=dict(l=0, r=0, t=24, b=0))
            fig.add_vline(x=K_FINAL, line_dash="dot", line_color="#8a8a99", annotation_text="model akhir")
            if k != K_FINAL:
                fig.add_vline(x=k, line_color="#e5560d", annotation_text="k dipilih",
                              annotation_position="bottom right")
        else:
            fig = bar(table[metric], table["Konfigurasi"], ".1f" if "%" in metric else ".3f", 280)
        st.plotly_chart(fig, width="stretch")
    with card("Tabel lengkap", "Makin besar makin baik untuk semua metrik, kecuali cluster terbesar (maksimal 50%)"):
        st.dataframe(table.round(3), width="stretch", hide_index=True, height="content")


page = st.navigation([
    st.Page(page_overview, title="Jelajahi cluster", icon=":material/bubble_chart:", default=True),
    st.Page(page_text, title="Uji satu ulasan", icon=":material/edit_note:", url_path="uji"),
    st.Page(page_file, title="Unggah file", icon=":material/upload_file:", url_path="unggah"),
    st.Page(page_eval, title="Hasil evaluasi", icon=":material/monitoring:", url_path="evaluasi"),
], position="top")

st.session_state.setdefault("k", K_FINAL)
k = st.session_state["k"]
# Di halaman jelajah, slider berada di kartu peta; di halaman lain berada di samping judul.
if page.url_path:
    title_col, k_col = st.columns([1.3, 1])
    with k_col.container(border=True):
        k_slider()
else:
    title_col = st.container()
with title_col:
    st.title("Clustering Ulasan Aplikasi EdTech", anchor=False)
    st.write("Mengelompokkan ulasan Duolingo, Khan Academy, dan Kahoot menurut temanya "
             "dengan word embedding PPMI-SVD dan K-Means.")

model = get_model_k(k)
names = model["names"]
terms = {names[c]: t for c, t in model["top_terms"].items()}
colors = cluster_colors(model)
bar_height = max(240, 40 * k)
page.run()
