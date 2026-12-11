"""Prototipe Streamlit: clustering ulasan aplikasi EdTech. Jalankan: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linear_sum_assignment
from wordcloud import WordCloud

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
/* Judul tab setara judul kartu lain. */
.st-key-size_card [data-testid="stTab"] p {font-size: 1.1rem; font-weight: 600}
.cloud-name {font-size: .75rem; font-weight: 600; line-height: 1.2; height: 1.8rem; overflow: hidden}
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


@st.cache_data(show_spinner="Membuat word cloud...", max_entries=40)
def word_clouds(k, apps, width, height):
    """Word cloud tiap cluster dari kata kuncinya (bobot c-TF-IDF) untuk aplikasi yang dipilih."""
    model, scorer = get_model_k(k), get_corpus()[1]
    palette = cluster_colors(model)
    labels, app = model["kmeans"].labels_, read("hasil_clustering.csv")["app"].isin(apps).to_numpy()
    idf = np.log(1 + scorer.n / scorer.df)
    images = {}
    for c, name in model["names"].items():
        rows = np.flatnonzero((labels == c) & app)
        weight = np.asarray(scorer.B[rows].mean(0)).ravel() * idf if len(rows) else np.zeros(len(idf))
        top = [i for i in weight.argsort()[::-1][:40] if weight[i] > 0]
        if top:
            cloud = WordCloud(width=width, height=height, scale=3, min_font_size=5, background_color="white", prefer_horizontal=0.9,
                              random_state=42, color_func=lambda *a, color=palette[name], **kw: color)
            images[name] = cloud.generate_from_frequencies({scorer.terms[i]: weight[i] for i in top}).to_array()
    return images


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
                           cliponaxis=False, hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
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
    with right.container(border=True, height="stretch", key="size_card"):
        size_tab, cloud_tab = st.tabs(["Ukuran cluster", "Word cloud"], key="size_tabs", on_change="rerun")
        with size_tab:
            st.caption("Klik batang untuk menyorot cluster itu, klik lagi untuk membatalkan.")
            # Warna batang tidak diubah saat disorot; Plotly sendiri yang meredupkan batang lain.
            fig = bar(counts.values, counts.index, ".0f", 460, [colors[n] for n in counts.index])
            fig.update_traces(hovertemplate="%{x:.0f} ulasan<extra></extra>")
            fig.update_layout(hovermode="y")      # satu baris penuh dapat diklik, bukan hanya batangnya
            st.plotly_chart(fig, width="stretch", key=size_key, on_select="rerun", selection_mode="points",
                            config={"displayModeBar": False})
        if cloud_tab.open:
            with cloud_tab:
                st.caption("Makin besar katanya, makin khas kata itu bagi clusternya.")
                shown_names = [n for n in counts.index if focus in (ALL, n)]
                # Kisi menyesuaikan jumlah cluster; 12 cluster menjadi 4 kolom x 3 baris.
                n_cols = next(c for limit, c in ((1, 1), (6, 2), (9, 3), (K_MAX, 4)) if len(shown_names) <= limit)
                n_rows = -(-len(shown_names) // n_cols)
                width, height = 440 // n_cols, (450 - 46 * n_rows) // n_rows
                clouds = word_clouds(k, tuple(sorted(chosen)), width, height)
                for i in range(0, len(shown_names), n_cols):
                    for col, name in zip(st.columns(n_cols), shown_names[i:i + n_cols]):
                        with col.container(gap=None):
                            st.html(f'<div class="cloud-name" title="{name}">{name}</div>')
                            if name in clouds:
                                st.image(clouds[name], width="stretch")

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


def flow_arrow():
    st.markdown(":material/arrow_downward:", text_alignment="center")


def page_text():
    with card("1. Input ulasan", "Tulis ulasan berbahasa Inggris atau pilih contoh"):
        st.session_state.setdefault("review", EXAMPLES["Langganan"])
        with st.container(horizontal=True):
            for label, text in EXAMPLES.items():
                st.button(label, on_click=lambda t=text: st.session_state.update(review=t))
        review = st.text_area("Teks ulasan", key="review", height=100)
        st.button("Kelompokkan", type="primary")
    result, sims = assign(model, *encode_cached([review]))
    row = result.iloc[0]

    flow_arrow()
    with card("2. Hasil preprocessing", "Huruf kecil, tanpa tanda baca, dan tanpa stopword"):
        words = row["teks_bersih"].split()
        st.markdown(" ".join(f":gray-badge[{w}]" for w in words) if words else "Tidak ada kata yang tersisa.")

    flow_arrow()
    if row["cluster"] < 0:
        st.warning("Ulasan ini tidak dapat dikelompokkan karena tidak memuat kata yang dikenal model. "
                   "Gunakan ulasan berbahasa Inggris yang lebih panjang.")
        return
    with card("3. Kedekatan dengan tiap cluster", f"Cosine similarity ke pusat tiap cluster (k = {k}). Makin besar makin mirip."):
        order = sims[0].argsort()[::-1]
        st.plotly_chart(bar(sims[0][order], [names[c] for c in order], ".2f", bar_height,
                            [colors[names[c]] for c in order]), width="stretch")

    flow_arrow()
    with card("4. Hasil cluster", "Cluster dengan pusat terdekat"):
        name = row["nama_cluster"]
        st.header(name, anchor=False)
        st.markdown("Kata kunci: " + " ".join(f":violet-badge[{t}]" for t in terms[name][:8]))
        top2 = sorted(sims[0])[-2:]
        if top2[1] - top2[0] < 0.05:
            st.info("Dua cluster teratas hampir sama dekat, jadi ulasan ini mungkin membahas keduanya.")


def metric_line(table, metric, chosen):
    """Diagram garis satu metrik; titik besar menandai konfigurasi pada model akhir."""
    codes = table["Kode"].astype(str)
    fmt = ".1f" if metric in ("Cluster terbesar (%)", "Calinski-Harabasz") else ".3f"
    last = table[codes == chosen]
    # Label diletakkan di sisi yang tidak dilalui garis menuju titik berikutnya.
    after = table[metric].shift(-1)[codes == chosen].iloc[0]
    rising, below = after > last[metric].iloc[0], "%" in metric
    position = ("bottom " if below else "top ") + ("right" if rising == below else "left")
    fig = go.Figure([
        go.Scatter(x=codes, y=table[metric], mode="lines+markers", line=dict(color=ACCENT, width=2),
                   marker=dict(size=8), customdata=table["Konfigurasi"],
                   hovertemplate="%{customdata}: %{y:" + fmt + "}<extra></extra>"),
        go.Scatter(x=[chosen], y=last[metric], mode="markers+text", hoverinfo="skip",
                   marker=dict(size=15, color=ACCENT, line=dict(color="white", width=3)),
                   text=[f"<b>{last[metric].iloc[0]:{fmt}}</b>"], textposition=position, cliponaxis=False)])
    if "%" in metric:
        fig.add_hline(y=50, line_dash="dot", line_color="#8a8a99", annotation_text="batas 50%",
                      annotation_position="bottom right")
    low, high = table[metric].min(), max(table[metric].max(), 50 if "%" in metric else -1)
    pad = (high - low) * 0.18
    fig.update_layout(height=250, showlegend=False, margin=dict(l=0, r=8, t=8, b=0),
                      xaxis=dict(type="category", showgrid=False),
                      yaxis=dict(gridcolor="#ececf2", range=[low - pad, high + pad]))
    return fig


def page_eval():
    metrics = {
        "Silhouette": ("Silhouette", "Makin besar makin baik"),
        "Davies-Bouldin": ("Davies–Bouldin Index (DBI)", "Makin kecil makin baik"),
        "Calinski-Harabasz": ("Calinski–Harabasz Index", "Makin besar makin baik"),
        "Cluster terbesar (%)": ("Cluster terbesar (%)", "Di atas 50% berarti data gagal dipisahkan"),
    }
    scenarios = {
        "Preprocessing": (1, FINAL["variant"], "P4 unggul di Silhouette, DBI, dan Calinski–Harabasz di antara varian yang lolos batas 50%. Model akhir memakai P2, yang dipilih berdasarkan koherensi kata kunci (NPMI)."),
        "Ekstraksi fitur": (2, FINAL["feature"], "Word embedding (F5) paling merata dan Calinski–Harabasz-nya tertinggi. Ruang fitur tiap metode berbeda, jadi hanya porsi cluster terbesar yang dapat dibandingkan langsung."),
        "Algoritma": (3, FINAL["algorithm"], "K-Means (A1) terbaik pada keempat metrik."),
        "Jumlah cluster": (4, str(K_FINAL), "Di antara k yang lolos batas 50%, k = 3 unggul di Silhouette dan Calinski–Harabasz, sedangkan k = 4 unggul di DBI. Model akhir memakai k = 6 agar keluhan teknis dan keluhan langganan terpisah."),
    }
    data = read("metrik_internal.csv")
    # on_change membuat hanya tab yang terbuka yang digambar.
    for tab, (number_, chosen, note) in zip(st.tabs(list(scenarios), on_change="rerun"), scenarios.values()):
        if not tab.open:
            continue
        table = data[data["Skenario"] == number_].drop(columns="Skenario")
        with tab:
            st.write(note)
            st.caption("Titik besar menandai konfigurasi yang dipakai model akhir.")
            items = list(metrics.items())
            for pair in (items[:2], items[2:]):
                for col, (metric, (title, info)) in zip(st.columns(2), pair):
                    with col, card(title, info):
                        st.plotly_chart(metric_line(table, metric, chosen), width="stretch",
                                        key=f"{number_}_{metric}", config={"displayModeBar": False})
            with card("Tabel lengkap"):
                codes = table["Kode"].astype(str)
                st.dataframe(table.assign(Kode=codes, dipakai=codes == chosen), width="stretch", hide_index=True,
                             height="content", column_config={
                                 "Silhouette": st.column_config.NumberColumn(format="%.3f"),
                                 "Davies-Bouldin": st.column_config.NumberColumn("DBI", format="%.3f"),
                                 "Calinski-Harabasz": st.column_config.NumberColumn("Calinski–Harabasz", format="%.1f"),
                                 "Cluster terbesar (%)": st.column_config.NumberColumn(format="%.1f"),
                                 "dipakai": st.column_config.CheckboxColumn("Model akhir")})


page = st.navigation([
    st.Page(page_overview, title="Jelajahi cluster", icon=":material/bubble_chart:", default=True),
    st.Page(page_text, title="Uji ulasan", icon=":material/edit_note:", url_path="uji"),
    st.Page(page_eval, title="Hasil evaluasi", icon=":material/monitoring:", url_path="evaluasi"),
], position="top")

st.session_state.setdefault("k", K_FINAL)
k = st.session_state["k"]
st.title("Clustering Ulasan Aplikasi EdTech", anchor=False)

model = get_model_k(k)
names = model["names"]
terms = {names[c]: t for c, t in model["top_terms"].items()}
colors = cluster_colors(model)
bar_height = max(240, 40 * k)
page.run()
