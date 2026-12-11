"""Prototipe Streamlit: clustering ulasan aplikasi EdTech. Jalankan: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linear_sum_assignment
from wordcloud import WordCloud

from src.evaluation import TermScorer
from src.pipeline import FINAL, ROOT, UNASSIGNED, assign, encode, load_model, with_k
from src.preprocessing import preprocess

OUT = ROOT / "outputs"
ACCENT = "#5b5bd6"
# Tiga warna pertama untuk cluster model akhir (C1 sampai C3), sisanya untuk cluster tambahan.
COLORS = ["#e34948", "#1baf7a", "#2a78d6", "#eda100", "#4a3aa7", "#008300",
          "#e87ba4", "#17b3c4", "#8a5a2b", "#b0488f", "#9bbf30", "#1f3a5f"]
ALL = "Semua cluster"
REPRESENTATION_COLORS = {"TF-IDF + SVD": "#8a8a99", "Word embedding": "#eda100", "Semantic embedding": ACCENT}
K_FINAL, K_MIN, K_MAX = FINAL["k"], 2, 12
METRICS = {
    "Silhouette": ("Silhouette", "Makin besar makin baik"),
    "Davies-Bouldin": ("Davies–Bouldin Index (DBI)", "Makin kecil makin baik"),
    "Calinski-Harabasz": ("Calinski–Harabasz Index", "Makin besar makin baik"),
    "Cluster terbesar (%)": ("Cluster terbesar (%)", "Di atas 50% berarti data gagal dipisahkan"),
}
METRIC_COLUMNS = {
    "Silhouette": st.column_config.NumberColumn(format="%.3f"),
    "Davies-Bouldin": st.column_config.NumberColumn("DBI", format="%.3f"),
    "Calinski-Harabasz": st.column_config.NumberColumn("Calinski–Harabasz", format="%.1f"),
    "Cluster terbesar (%)": st.column_config.NumberColumn(format="%.1f"),
}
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


def draw_clouds(scorer, members, palette, width, height):
    """Gambar word cloud per cluster; `members` memetakan nama cluster ke nomor baris ulasan."""
    idf = np.log(1 + scorer.n / scorer.df)
    images = {}
    for name, rows in members.items():
        weight = np.asarray(scorer.B[rows].mean(0)).ravel() * idf if len(rows) else np.zeros(len(idf))
        top = [i for i in weight.argsort()[::-1][:40] if weight[i] > 0]
        if top:
            cloud = WordCloud(width=width, height=height, scale=3, min_font_size=5, background_color="white",
                              prefer_horizontal=0.9, random_state=42,
                              color_func=lambda *a, color=palette[name], **kw: color)
            images[name] = cloud.generate_from_frequencies({scorer.terms[i]: weight[i] for i in top}).to_array()
    return images


@st.cache_data(show_spinner="Membuat word cloud...", max_entries=40)
def word_clouds(k, apps, width, height):
    """Word cloud tiap cluster dari kata kuncinya (bobot c-TF-IDF) untuk aplikasi yang dipilih."""
    model, scorer = get_model_k(k), get_corpus()[1]
    palette = cluster_colors(model)
    labels, app = model["kmeans"].labels_, read("hasil_clustering.csv")["app"].isin(apps).to_numpy()
    members = {name: np.flatnonzero((labels == c) & app) for c, name in model["names"].items()}
    return draw_clouds(scorer, members, palette, width, height)


def cluster_colors(model):
    """Warna per nama cluster. Cluster yang paling mirip dengan cluster model akhir mewarisi
    warnanya, sehingga peta tetap mudah dibandingkan saat k diubah."""
    base = get_model()
    unit = lambda m: m["kmeans"].cluster_centers_ / np.linalg.norm(
        m["kmeans"].cluster_centers_, axis=1, keepdims=True)
    rows, cols = linear_sum_assignment(-unit(model) @ unit(base).T)
    base_colors = dict(zip(base["names"], COLORS))
    matched = {r: base_colors[c] for r, c in zip(rows, cols)}
    extra = iter(COLORS[K_FINAL:])
    colors = {name: matched.get(c) or next(extra) for c, name in model["names"].items()}
    return {**colors, UNASSIGNED: "#999999"}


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
        value, best = table.loc[k, name], table.loc[K_FINAL, name]
        diff = round(value - best, 1 if "%" in name else 3)
        delta = "model akhir" if k == K_FINAL else f"{diff:+.1f}" if "%" in name else f"{diff:+.3f}"
        col.metric(label, fmt.format(value), delta, delta_color=better if diff else "off",
                   delta_arrow="auto" if diff else "off", help=info, border=True, height="stretch",
                   chart_data=table[name].round(3).tolist(), chart_type=kind,
                   delta_description=None if k == K_FINAL else f"vs k = {K_FINAL}")


def bubble(points, ratings, share=0.6):
    """Permukaan elipsoid satu cluster. Mendatar melingkupi `share` titik terdekat dari pusatnya,
    tegak mengikuti rata-rata dan simpangan baku rating."""
    spread = lambda c, cov: np.einsum("ij,jk,ik->i", points - c, np.linalg.inv(cov), points - c)
    center, cov = np.median(points, axis=0), np.cov(points.T)
    for _ in range(3):      # titik pencilan disisihkan agar gelembung tidak melebar
        dist = spread(center, cov)
        core = points[dist <= np.quantile(dist, share)]
        center, cov = core.mean(0), np.cov(core.T)
    axes = np.linalg.cholesky(cov) * np.sqrt(np.quantile(spread(center, cov), share))
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 33), np.linspace(0, np.pi, 17))
    flat = axes @ np.vstack([(np.cos(u) * np.sin(v)).ravel(), (np.sin(u) * np.sin(v)).ravel()])
    top = ratings.mean() + max(ratings.std(), 0.35) * np.cos(v)
    return flat[0].reshape(u.shape) + center[0], flat[1].reshape(u.shape) + center[1], top, center


def map_3d(view, colors, focus):
    """Peta 3D: posisi mendatar = kemiripan isi, tinggi = rating, gelembung = cluster."""
    fig = go.Figure()
    jitter = np.random.default_rng(0).uniform(-0.22, 0.22, len(view))      # agar titik satu rating tidak bertumpuk
    for name, part in view.assign(z=view["score"] + jitter).groupby("nama_cluster"):
        dim = focus not in (ALL, name)
        fig.add_scatter3d(x=part["x"], y=part["y"], z=part["z"], mode="markers",
                          marker=dict(size=2.4, color="#dcdce4" if dim else colors[name], opacity=0.25 if dim else 0.65),
                          customdata=np.column_stack([part["app"], part["score"], part["content"].str.slice(0, 90)]),
                          hovertemplate=f"<b>{name}</b><br>%{{customdata[0]}}, rating %{{customdata[1]}}"
                                        "<br>%{customdata[2]}<extra></extra>")
        if dim or len(part) < 20:       # terlalu sedikit titik untuk membentuk gelembung
            continue
        x, y, z, center = bubble(part[["x", "y"]].to_numpy(), part["score"])
        fig.add_surface(x=x, y=y, z=z, opacity=0.25, showscale=False, hoverinfo="skip",
                        colorscale=[[0, colors[name]], [1, colors[name]]],
                        lighting=dict(ambient=0.8, diffuse=0.4, specular=0.1),
                        contours=dict(x_highlight=False, y_highlight=False, z_highlight=False))
        fig.add_scatter3d(x=[center[0]], y=[center[1]], z=[z.max() + 0.12], mode="text", hoverinfo="skip",
                          text=[f"<b>{name.split(':')[0]}</b>"], textfont=dict(size=14, color="#23232f"))
    # Skala rating ikut berputar bersama titik; label sumbu bawaan sering keluar dari bingkai.
    reviews = read("hasil_clustering.csv")
    x, y = reviews["x"].quantile(0.93), reviews["y"].quantile(0.03)
    fig.add_scatter3d(x=[x] * 5, y=[y] * 5, z=[1, 2, 3, 4, 5], mode="lines+markers+text", hoverinfo="skip",
                      text=["★ 1", "★ 2", "★ 3", "★ 4", "★ 5"], textposition="middle left",
                      textfont=dict(size=13, color="#55556a"), line=dict(color="#8a8a99", width=3),
                      marker=dict(size=3, color="#8a8a99"))
    flat = dict(title="", showticklabels=False, showbackground=False, gridcolor="#e6e6ee", zeroline=False,
                showspikes=False)
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      scene=dict(xaxis=flat, yaxis=flat, aspectmode="manual", aspectratio=dict(x=1.5, y=1.5, z=0.95),
                                 zaxis={**flat, "range": [0.5, 5.8]},
                                 camera=dict(eye=dict(x=1.22, y=1.1, z=0.45), center=dict(x=0, y=0, z=-0.05))))
    return fig


# Streamlit membuat ulang grafik setiap datanya berubah, sehingga sudut putar peta 3D hilang.
# Skrip ini mengingat sudut terakhir dan memasangnya lagi pada grafik yang baru.
KEEP_CAMERA = """<script>
if (!window.keepCamera) {
  window.keepCamera = setInterval(() => {
    const plot = [...document.querySelectorAll(".js-plotly-plot")].find(p => p._fullLayout?.scene?._scene);
    if (!plot) return;
    const scene = plot._fullLayout.scene;
    if (plot.cameraReady) {
      window.lastCamera = scene._scene.getCamera();
    } else {
      if (window.lastCamera) {
        plot.layout.scene.camera = window.lastCamera;
        scene._scene.setViewport({...scene, camera: window.lastCamera});
      }
      plot.cameraReady = true;
    }
  }, 150);
}
</script>"""


def page_overview():
    kpi_cards()
    reviews = read("hasil_clustering.csv").assign(
        nama_cluster=[names[c] for c in model["kmeans"].labels_])
    apps = sorted(reviews["app"].unique())
    left, right = st.columns([1.45, 1])
    map_card = left.container(border=True, height="stretch")
    head, controls = map_card.columns([1, 1.15], gap="medium")
    head.subheader("Peta ulasan", anchor=False)
    head.caption("Seret untuk memutar, gulir untuk memperbesar. Tinggi titik menunjukkan rating, gelembung menandai cluster.")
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

    map_card.plotly_chart(map_3d(view, colors, focus), width="stretch", key="map_3d", config={"displayModeBar": False})
    st.html(KEEP_CAMERA, unsafe_allow_javascript=True)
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


def compare_line(table, metric, k_chosen):
    """Satu metrik untuk tiga representasi; titik besar menandai k terpilih."""
    fmt = ".1f" if metric in ("Cluster terbesar (%)", "Calinski-Harabasz") else ".3f"
    fig = go.Figure()
    for name, color in REPRESENTATION_COLORS.items():
        part = table[table["Representasi"] == name]
        fig.add_scatter(x=part["k"], y=part[metric], name=name, mode="lines+markers", line=dict(color=color, width=2),
                        marker=dict(size=[14 if v == k_chosen else 7 for v in part["k"]], color=color, opacity=1,
                                    line=dict(color="white", width=1)),
                        hovertemplate=name + ", k = %{x}: %{y:" + fmt + "}<extra></extra>")
    if "%" in metric:
        fig.add_hline(y=50, line_dash="dot", line_color="#8a8a99", annotation_text="batas 50%",
                      annotation_position="top right")
    fig.update_layout(height=270, margin=dict(l=0, r=8, t=8, b=0), yaxis=dict(gridcolor="#ececf2"),
                      xaxis=dict(showgrid=False, dtick=1, title="Jumlah cluster (k)"),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    return fig


def sentiment_comparison():
    """Strategi bertingkat: ulasan dipisah menurut rating, lalu tiap kelompok dikelompokkan lagi."""
    st.write("Ulasan dipisah dulu menurut rating, lalu tiap kelompok dikelompokkan lagi dengan K-Means. Di sini semantic "
             "embedding (all-MiniLM-L6-v2) dibandingkan dengan TF-IDF + SVD dan word embedding.")
    groups = {"Negatif": "Negatif (rating 1–2)", "Netral": "Netral (rating 3)", "Positif": "Positif (rating 4–5)"}
    group = st.segmented_control("Kelompok", list(groups), format_func=groups.get, default="Negatif", required=True,
                                 label_visibility="collapsed")
    table = read("strategi_rating_metrik.csv").query("Kelompok == @group")
    k_chosen = int(table.loc[table["k terpilih"], "k"].iloc[0])
    st.caption(f"Titik besar menandai k = {k_chosen}, yaitu k dengan peringkat terbaik untuk semantic embedding. Ruang fitur "
               "tiap representasi berbeda, jadi hanya porsi cluster terbesar yang dapat dibandingkan langsung.")
    items = list(METRICS.items())
    for pair in (items[:2], items[2:]):
        for col, (metric, (title, info)) in zip(st.columns(2), pair):
            with col, card(title, info):
                st.plotly_chart(compare_line(table, metric, k_chosen), width="stretch", key=f"{group}_{metric}",
                                config={"displayModeBar": False})
    with card(f"Nilai pada k = {k_chosen}"):
        st.dataframe(table.loc[table["k"] == k_chosen, ["Representasi", *METRICS]], width="stretch", hide_index=True,
                     height="content", column_config=METRIC_COLUMNS)
    with card(f"Cluster semantic embedding pada kelompok {group.lower()}"):
        names = read("strategi_rating_cluster.csv").query("kelompok == @group")["nama_cluster"].value_counts()
        st.plotly_chart(bar(names.values, names.index, ".0f", 200), width="stretch", key=f"size_{group}",
                        config={"displayModeBar": False})


def page_eval():
    scenarios = {
        "Preprocessing": (1, FINAL["variant"], "P4 unggul di Silhouette, DBI, dan Calinski–Harabasz di antara varian yang lolos batas 50%. Model akhir memakai P2, yang dipilih berdasarkan koherensi kata kunci (NPMI)."),
        "Ekstraksi fitur": (2, FINAL["feature"], "Word embedding (F5) paling merata dan Calinski–Harabasz-nya tertinggi. Ruang fitur tiap metode berbeda, jadi hanya porsi cluster terbesar yang dapat dibandingkan langsung."),
        "Algoritma": (3, FINAL["algorithm"], "K-Means (A1) terbaik pada keempat metrik."),
        "Jumlah cluster": (4, str(K_FINAL), "Di antara k yang lolos batas 50%, k = 3 unggul di Silhouette dan Calinski–Harabasz, dan berada di urutan kedua pada DBI setelah k = 4. Rata-rata peringkatnya terbaik (1,33, sedangkan k = 4 2,33), jadi model akhir memakai k = 3."),
    }
    data = read("metrik_internal.csv")
    # on_change membuat hanya tab yang terbuka yang digambar.
    *tabs, sentiment_tab = st.tabs([*scenarios, "Per sentimen"], on_change="rerun")
    if sentiment_tab.open:
        with sentiment_tab:
            sentiment_comparison()
    for tab, (number_, chosen, note) in zip(tabs, scenarios.values()):
        if not tab.open:
            continue
        table = data[data["Skenario"] == number_].drop(columns="Skenario")
        with tab:
            st.write(note)
            st.caption("Titik besar menandai konfigurasi yang dipakai model akhir.")
            items = list(METRICS.items())
            for pair in (items[:2], items[2:]):
                for col, (metric, (title, info)) in zip(st.columns(2), pair):
                    with col, card(title, info):
                        st.plotly_chart(metric_line(table, metric, chosen), width="stretch",
                                        key=f"{number_}_{metric}", config={"displayModeBar": False})
            with card("Tabel lengkap"):
                codes = table["Kode"].astype(str)
                st.dataframe(table.assign(Kode=codes, dipakai=codes == chosen), width="stretch", hide_index=True,
                             height="content", column_config={
                                 **METRIC_COLUMNS,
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
