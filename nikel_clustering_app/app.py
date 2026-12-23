import json
import re

import numpy as np

# Kompatibilitas: xarray lama (tertaris plotly.express) masih pakai np.unicode_ (dihapus di NumPy 2)
if not hasattr(np, "unicode_"):
    np.unicode_ = np.str_

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import *
from llm import (
    SYSTEM_PROMPT_BASE,
    apply_filters,
    build_cluster_context,
    build_eval_context,
    build_filter_schema,
    build_mine_context,
    generate,
    how_to_enable_message,
    llm_available,
    render_ai_output,
    validate_filter_spec,
)
from ui import (
    BASEMAPS,
    FACILITY_COLORS,
    FACILITY_MARKERS,
    cluster_badge,
    cluster_color_map,
    inject_css,
    kpi_card,
    page_header,
    register_plotly_template,
    render_cluster_badges,
)

from overview_map import render_overview_map

st.set_page_config(page_title="Klasterisasi Tambang Nikel Sulawesi–Maluku", page_icon="⛏️", layout="wide")
register_plotly_template()
inject_css()

# Kompatibilitas: API baru (width="stretch") vs streamlit lama (use_container_width).
_orig_dataframe = st.dataframe
_orig_plotly = st.plotly_chart
_orig_button = st.button

def _dataframe_compat(*args, **kwargs):
    if kwargs.get("width") == "stretch":
        try:
            return _orig_dataframe(*args, **kwargs)
        except TypeError:
            kwargs.pop("width", None)
            kwargs.setdefault("use_container_width", True)
            return _orig_dataframe(*args, **kwargs)
    return _orig_dataframe(*args, **kwargs)

def _plotly_compat(*args, **kwargs):
    if kwargs.get("width") == "stretch":
        try:
            return _orig_plotly(*args, **kwargs)
        except TypeError:
            kwargs.pop("width", None)
            kwargs.setdefault("use_container_width", True)
            return _orig_plotly(*args, **kwargs)
    return _orig_plotly(*args, **kwargs)

def _button_compat(*args, **kwargs):
    if kwargs.get("width") == "stretch":
        try:
            return _orig_button(*args, **kwargs)
        except TypeError:
            kwargs.pop("width", None)
            kwargs.setdefault("use_container_width", True)
            return _orig_button(*args, **kwargs)
    return _orig_button(*args, **kwargs)

st.dataframe = _dataframe_compat
st.plotly_chart = _plotly_compat
st.button = _button_compat


# ------------------------------------------------------------------ data & cache
@st.cache_data
def get_data():
    return load_data()


@st.cache_data
def get_features(only_reserve):
    m, *_ = get_data()
    return build_features(m, only_reserve)


@st.cache_data(show_spinner="Menjalankan K-Prototypes…")
def run_kproto(only_reserve, k, gamma, n_init, seed):
    _, _, Xz, cat = get_features(only_reserve)
    return fit_kproto(Xz, cat, k, gamma, n_init, seed)


@st.cache_data(show_spinner="Menghitung K-Means (numerik & one-hot)…")
def run_kmeans_pair(only_reserve, k):
    _, _, Xz, cat = get_features(only_reserve)
    return fit_kmeans(Xz, cat, k), fit_kmeans(Xz, cat, k, onehot=True)


@st.cache_data(show_spinner="Menghitung evaluasi k = 2…8 (± 20–60 detik)…")
def run_eval(only_reserve, gamma, n_init):
    _, _, Xz, cat = get_features(only_reserve)
    return evaluate_k(Xz, cat, range(2, 9), gamma, n_init)


@st.cache_data
def get_gower(only_reserve):
    _, _, Xz, cat = get_features(only_reserve)
    return gower(Xz, cat)


m_all, ports, smelters, ferries = get_data()

# ------------------------------------------------------------------ sidebar / navigasi
with st.sidebar:
    st.markdown("### ⛏️ Nikel Clustering")
    st.caption("Dashboard analitik tambang nikel Sulawesi–Maluku")
    st.divider()
    page = st.radio(
        "Navigasi",
        ["Beranda", "Data & Preprocessing", "Eksplorasi Data (EDA)", "Pemilihan k & Perbandingan Metode",
         "Peta Hasil Klaster", "Profil Klaster", "Cek Tambang", "Narasi Klaster (AI)", "Tanya Data (AI)",
         "Draf Laporan (AI)", "Catatan & Keterbatasan"],
    )
    st.divider()
    st.markdown("#### Parameter model")
    if "only_reserve_val" not in st.session_state:
        st.session_state["only_reserve_val"] = False
    only_reserve = st.toggle("Hanya tambang dengan data cadangan", key="only_reserve_val",
                             help="Aktif: 151 tambang ber-cadangan. Nonaktif: semua 264 tambang + fitur data_cadangan.")
    d, raw, Xz, cat = get_features(only_reserve)
    g0 = round(default_gamma(Xz), 2)

    def _reset_defaults():
        st.session_state["k_val"] = 4
        _, _, _Xz0, _ = get_features(False)
        st.session_state["gamma_val"] = round(default_gamma(_Xz0), 2)
        st.session_state["n_init_val"] = 10
        st.session_state["seed_val"] = 0
        st.session_state["only_reserve_val"] = False

    st.button("Reset ke default", width="stretch", on_click=_reset_defaults)
    k = st.slider("Jumlah klaster (k)", 2, 8, 4, key="k_val")
    mode_key = "gamma_val_reserve" if only_reserve else "gamma_val_all"
    if mode_key not in st.session_state:
        st.session_state[mode_key] = float(g0)
    if st.session_state.get("_gamma_mode") != only_reserve:
        st.session_state["gamma_val"] = float(st.session_state[mode_key])
        st.session_state["_gamma_mode"] = only_reserve
    if "gamma_val" not in st.session_state:
        st.session_state["gamma_val"] = float(g0)
    gamma = st.slider("Gamma (bobot kategorikal)", 0.1, 3.0, step=0.05,
                      help="Bobot fitur kategorikal. Default ≈ 0,5 × rata-rata SD numerik.", key="gamma_val")
    st.session_state[mode_key] = float(gamma)
    n_init = st.slider("n_init", 1, 20, 10, key="n_init_val")
    seed = st.number_input("Random seed", 0, 999, 0, key="seed_val")
    st.caption(f"Aktif: **{len(d)}** tambang · k={k} · γ={gamma} · seed={int(seed)}")

labels, cost = run_kproto(only_reserve, k, gamma, n_init, int(seed))
names = name_clusters(Xz, raw, labels)
d = d.assign(klaster=pd.Series(labels).map(names).to_numpy(), kid=labels)
cname_order = [names[i] for i in sorted(names)]
cmap = cluster_color_map(cname_order)

fmt = lambda c: f"{LABEL[c]} ({UNIT[c]})"


def _map_trace_cls():
    # Scattermapbox lebih kompatibel dengan frontend Streamlit lama.
    return getattr(go, "Scattermapbox", None) or go.Scattermap


def cluster_map(frame, color_col=None, show_ports=True, show_smelters=True, show_ferry=False, size_by_reserve=True, height=620,
                basemap="Gelap", selected_name=None):
    f = frame.copy()
    f["bijih_juta_ton"] = (f["Bijih Terbukti (Ton)"] / 1e6).round(2)
    base = np.sqrt(f["Bijih Terbukti (Ton)"].clip(lower=0) / 1e6)
    f["ukuran"] = (2.5 + base * 1.2).clip(2.5, 16) if size_by_reserve else 6
    no_data = f["Bijih Terbukti (Ton)"] <= 0
    style = BASEMAPS.get(basemap, BASEMAPS["Gelap"])
    # Satelit Esri pakai style spec maplibre; untuk Scattermapbox fallback ke OSM
    Trace = _map_trace_cls()
    use_mapbox = Trace.__name__ == "Scattermapbox"
    if use_mapbox and isinstance(style, dict):
        style = "open-street-map"
    fig = go.Figure()
    if color_col and color_col in f.columns:
        for cname in cname_order:
            sub = f[f[color_col] == cname]
            if sub.empty:
                continue
            sub_nd = sub[sub["Bijih Terbukti (Ton)"] <= 0]
            sub_d = sub[sub["Bijih Terbukti (Ton)"] > 0]
            for part, sym, lbl in [(sub_d, "circle", cname), (sub_nd, "circle-open", f"{cname} (tanpa data cadangan)")]:
                if part.empty:
                    continue
                custom = np.stack([
                    part["Nama objek"], part["Kabupaten"], part["Status"],
                    part["bijih_juta_ton"], part["jarak_pelabuhan"], part["jarak_smelter"], part[color_col]
                ], axis=-1)
                fig.add_trace(Trace(
                    lat=part["latitude"], lon=part["longitude"], mode="markers", name=lbl,
                    marker=dict(size=part["ukuran"], color=cmap.get(cname, "#888"), opacity=0.85,
                                symbol=sym),
                    customdata=custom,
                    hovertemplate="<b>%{customdata[0]}</b><br>Kabupaten: %{customdata[1]}<br>Status: %{customdata[2]}"
                                  "<br>Bijih: %{customdata[3]:.2f} juta ton<br>Jarak pelabuhan: %{customdata[4]:.1f} km"
                                  "<br>Jarak smelter: %{customdata[5]:.1f} km<br>Klaster: %{customdata[6]}<extra></extra>",
                    showlegend=(sym == "circle"),
                ))
    else:
        custom = np.stack([
            f["Nama objek"], f["Kabupaten"], f["Status"],
            f["bijih_juta_ton"], f["jarak_pelabuhan"], f["jarak_smelter"]
        ], axis=-1)
        fig.add_trace(Trace(
            lat=f["latitude"], lon=f["longitude"], mode="markers", name="Tambang",
            marker=dict(size=f["ukuran"], color="#E9C46A", opacity=0.85),
            customdata=custom,
            hovertemplate="<b>%{customdata[0]}</b><br>Kabupaten: %{customdata[1]}<br>Status: %{customdata[2]}"
                          "<br>Bijih: %{customdata[3]:.2f} juta ton<br>Jarak pelabuhan: %{customdata[4]:.1f} km"
                          "<br>Jarak smelter: %{customdata[5]:.1f} km<extra></extra>",
        ))
    if show_ports:
        fig.add_trace(Trace(lat=ports.Latitude, lon=ports.Longitude, mode="markers", name="Pelabuhan",
                                    marker=dict(size=FACILITY_MARKERS["pelabuhan"]["size"], color=FACILITY_COLORS["pelabuhan"],
                                                symbol=FACILITY_MARKERS["pelabuhan"]["symbol"], opacity=0.95),
                                    text=ports.Name, hovertemplate="<b>%{text}</b><br>Pelabuhan<extra></extra>"))
    if show_smelters:
        fig.add_trace(Trace(lat=smelters.latitude, lon=smelters.longitude, mode="markers", name="Smelter",
                                    marker=dict(size=FACILITY_MARKERS["smelter"]["size"], color=FACILITY_COLORS["smelter"],
                                                symbol=FACILITY_MARKERS["smelter"]["symbol"], opacity=0.95),
                                    text=smelters.perusahaan, hovertemplate="<b>%{text}</b><br>Smelter<extra></extra>"))
    if show_ferry:
        fig.add_trace(Trace(lat=ferries.latitude, lon=ferries.longitude, mode="markers", name="Terminal feri",
                                    marker=dict(size=FACILITY_MARKERS["feri"]["size"], color=FACILITY_COLORS["feri"],
                                                symbol=FACILITY_MARKERS["feri"]["symbol"], opacity=0.9),
                                    text=ferries.name, hovertemplate="<b>%{text}</b><br>Terminal feri<extra></extra>"))
    # highlight selected mine
    if selected_name and "Nama objek" in f.columns:
        sel = f[f["Nama objek"] == selected_name]
        if not sel.empty:
            fig.add_trace(Trace(lat=sel["latitude"], lon=sel["longitude"], mode="markers+text", name="Tambang dipilih",
                                        marker=dict(size=18, color="rgba(0,0,0,0)", opacity=1),
                                        text=["Dipilih"], textposition="top right",
                                        hoverinfo="skip", showlegend=False))
            fig.add_trace(Trace(lat=sel["latitude"], lon=sel["longitude"], mode="markers", name="Dipilih",
                                        marker=dict(size=14, color="#FFFFFF", opacity=0.95, symbol="circle"),
                                        hoverinfo="skip", showlegend=False))
            # garis ke pelabuhan/smelter terdekat
            rsel = sel.iloc[0]
            p = ports[ports["Name"] == rsel.get("pelabuhan_terdekat")]
            s = smelters[smelters["perusahaan"] == rsel.get("smelter_terdekat")]
            if not p.empty:
                plat, plon = float(p.iloc[0]["Latitude"]), float(p.iloc[0]["Longitude"])
                fig.add_trace(Trace(lat=[rsel["latitude"], plat], lon=[rsel["longitude"], plon], mode="lines",
                                            line=dict(width=2, color=FACILITY_COLORS["pelabuhan"]), name="Garis ke pelabuhan",
                                            hoverinfo="skip", showlegend=True))
            if not s.empty:
                slat, slon = float(s.iloc[0]["latitude"]), float(s.iloc[0]["longitude"])
                fig.add_trace(Trace(lat=[rsel["latitude"], slat], lon=[rsel["longitude"], slon], mode="lines",
                                            line=dict(width=2, color=FACILITY_COLORS["smelter"]), name="Garis ke smelter",
                                            hoverinfo="skip", showlegend=True))
    center_lat = float(f["latitude"].mean()) if len(f) else -2.6
    center_lon = float(f["longitude"].mean()) if len(f) else 124.0
    zoom = 4.6
    if selected_name and "Nama objek" in f.columns:
        selc = f[f["Nama objek"] == selected_name]
        if not selc.empty:
            center_lat = float(selc.iloc[0]["latitude"])
            center_lon = float(selc.iloc[0]["longitude"])
            zoom = 7.2
    map_cfg = dict(style=style, center=dict(lat=center_lat, lon=center_lon), zoom=zoom)
    if use_mapbox:
        fig.update_layout(mapbox=map_cfg)
    else:
        fig.update_layout(map=map_cfg)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0))
    return fig




def _current_eval_row():
    """Ambil baris evaluasi untuk k terpilih (default config) bila tersedia."""
    try:
        edf = pd.read_csv(DATA / "eval_k.csv")
        row = edf[edf["k"] == k]
        return row if not row.empty else None
    except Exception:
        return None


# ================================================================== PAGES
if page == "Beranda":
    st.markdown(
        """
<div class="hero">
  <h1>Klasterisasi Karakteristik Lokasi Pertambangan Nikel</h1>
  <p>Potensi sumber daya & aksesibilitas infrastruktur di Sulawesi dan Maluku — K-Prototypes</p>
</div>
""",
        unsafe_allow_html=True,
    )
    c = st.columns(4)
    with c[0]: kpi_card("Lokasi tambang nikel", f"{len(m_all):,}".replace(",","."))
    with c[1]: kpi_card("Smelter", str(len(smelters)))
    with c[2]: kpi_card("Pelabuhan", str(len(ports)))
    with c[3]: kpi_card("Terminal feri", str(len(ferries)))
    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Ringkasan")
            st.markdown("""**Tujuan.** Mengelompokkan lokasi tambang nikel berdasarkan potensi sumber daya (bijih, luas, status, izin) dan aksesibilitas infrastruktur (jarak ke pelabuhan, jalan, smelter, terminal feri).
            
**Metode.** K-Prototypes untuk data campuran numerik + kategorikal (parameter **γ**). Hasil dibandingkan dengan K-Means pada halaman *Pemilihan k & Perbandingan Metode*.""")
    with right:
        with st.container(border=True):
            st.markdown("#### Alur analisis")
            st.markdown("1. Data mentah  \n2. Cleaning & fitur jarak  \n3. Transformasi log + z-score  \n4. Pemilihan k  \n5. K-Prototypes  \n6. Profil & interpretasi")

    st.markdown("#### Peta sebaran lokasi")
    render_overview_map(height=560)

elif page == "Data & Preprocessing":
    page_header("Data & Preprocessing", "Sumber data, masalah kualitas, dan penanganan sebelum pemodelan.")
    st.markdown("Lima sumber data digabung. Masalah kualitas data yang ditemukan dan penanganannya:")
    st.table(pd.DataFrame([
        ["`Logam Terbukti (Ton)`", "71 baris bernilai > bijih (format titik ribuan ambigu, mis. 2.854.271.728)", "**Tidak dipakai** sebagai fitur"],
        ["`Status Penyelidikan`", "Label tidak konsisten: Eksplorasi / Explorasi / Explorasi Rinci", "Disatukan jadi Eksplorasi & Eksplorasi Rinci"],
        ["`Jenis Izin`", "'IUP' dengan spasi di belakang", "`strip()`"],
        ["`Bijih Terbukti`", "113 dari 264 tambang bernilai 0 (kemungkinan belum ada data)", "Fitur penanda `data_cadangan`; opsi analisis tanpa baris nol"],
        ["`Mine_port`, `Mine_Smelter`", "29 nilai kosong; sebagian tidak cocok dengan dataset pelabuhan", "Kolom asli dipakai; kosong diisi jarak haversine"],
        ["`Mine_road`", "29 nilai kosong, data jaringan jalan tidak tersedia", "Imputasi median per provinsi"],
        ["`Luas Wilayah`", "Bertipe teks, 2 kosong", "Konversi numerik, imputasi median"],
        ["Pelabuhan Maluku", "LETI: latitude −0,1685 (tidak masuk akal)", "Diasumsikan −8,1685 (**perlu verifikasi**)"],
        ["Pelabuhan", "CSV bertitik koma; ada anchorage", "Hanya PORT & OFFSHORE_TERMINAL"],
        ["Terminal feri (gpkg)", "Mencakup seluruh area OSM", "Disaring ke Sulawesi–Maluku (96 titik)"],
        ["Provinsi", "Maluku hanya 1 tambang", "Digabung dengan Maluku Utara"],
    ], columns=["Variabel", "Masalah", "Penanganan"]))
    st.subheader("Transformasi untuk model")
    st.markdown("Bijih, luas, dan semua jarak sangat miring ke kanan → `log1p`, lalu **standardisasi z-score** agar skala sebanding.")
    col = st.selectbox("Lihat efek transformasi pada fitur", NUM_COLS, format_func=lambda c: LABEL[c])
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(raw, x=col, nbins=40, title="Sebelum (satuan asli)"), width="stretch")
    b.plotly_chart(px.histogram(Xz, x=col, nbins=40, title="Sesudah (log + z-score)"), width="stretch")
    st.subheader("Data tambang hasil pembersihan")
    st.dataframe(m_all, width="stretch", height=300)

elif page == "Eksplorasi Data (EDA)":
    page_header("Eksplorasi Data (EDA)", "Distribusi fitur, korelasi, dan komposisi kategorikal.")
    t1, t2, t3 = st.tabs(["Distribusi", "Korelasi", "Kategorikal"])
    with t1:
        col = st.selectbox("Fitur", NUM_COLS, format_func=fmt)
        by = st.selectbox("Pisahkan menurut", ["(tidak)", "provinsi", "status", "izin"])
        tmp = raw.assign(**cat)
        st.plotly_chart(px.box(tmp, x=None if by == "(tidak)" else by, y=col, points="all", log_y=col in ("bijih", "luas"),
                               labels={col: fmt(col)}), width="stretch")
        st.dataframe(raw.describe().T.rename(index=LABEL).round(2), width="stretch")
    with t2:
        corr = Xz.corr().rename(index=LABEL, columns=LABEL)
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Korelasi Pearson (fitur ter-log)"), width="stretch")
        st.caption("Korelasi tinggi antar-jarak berarti fitur-fitur akses saling tumpang tindih (mis. smelter dekat pelabuhan).")
    with t3:
        for i, c in enumerate(cat.columns):
            vc = cat[c].value_counts().reset_index()
            vc.columns = [c, "jumlah"]
            st.plotly_chart(px.bar(vc, x=c, y="jumlah", text="jumlah", title=c), width="stretch")

elif page == "Pemilihan k & Perbandingan Metode":
    page_header("Pemilihan k & Perbandingan Metode", "Evaluasi jumlah klaster dan perbandingan K-Prototypes vs K-Means.")
    default_cfg = (not only_reserve) and abs(gamma - g0) < 1e-9 and n_init == 10
    if default_cfg:
        R = pd.read_csv(DATA / "eval_k.csv")
        st.caption("Memakai hasil terhitung untuk konfigurasi default (semua tambang, γ default, n_init=10).")
    else:
        st.info("Konfigurasi bukan default. Tekan tombol untuk menghitung ulang evaluasi (±20–60 detik).")
        R = run_eval(only_reserve, gamma, n_init) if st.button("Hitung evaluasi k = 2…8") else None
    if R is not None:
        a, b = st.columns(2)
        a.plotly_chart(px.line(R, x="k", y="cost", markers=True, title="Elbow: biaya K-Prototypes"), width="stretch")
        s = R.melt(id_vars="k", value_vars=["sil_kproto", "sil_kmeans_num", "sil_kmeans_onehot"], var_name="metode", value_name="silhouette")
        s["metode"] = s.metode.map({"sil_kproto": "K-Prototypes", "sil_kmeans_num": "K-Means (numerik)", "sil_kmeans_onehot": "K-Means (one-hot)"})
        b.plotly_chart(px.line(s, x="k", y="silhouette", color="metode", markers=True, title="Silhouette (jarak Gower)"), width="stretch")
        st_ = R.melt(id_vars="k", value_vars=["stab_kproto", "stab_kmeans_num", "stab_kmeans_onehot"], var_name="metode", value_name="ARI antar-seed")
        st_["metode"] = st_.metode.map({"stab_kproto": "K-Prototypes", "stab_kmeans_num": "K-Means (numerik)", "stab_kmeans_onehot": "K-Means (one-hot)"})
        st.plotly_chart(px.line(st_, x="k", y="ARI antar-seed", color="metode", markers=True, title="Stabilitas (ARI rata-rata antar 3 seed)"), width="stretch")
        st.dataframe(R.round(3), width="stretch", hide_index=True)
        st.markdown("""
**Cara membaca (jujur):**
- Silhouette dihitung dengan jarak **Gower** (menggabungkan numerik & kategorikal) supaya ketiga metode dinilai pada ruang yang sama. Ini sedikit menguntungkan metode yang memakai kategorikal.
- **k = 2** biasanya silhouette tertinggi, tetapi umumnya hanya memisahkan tambang ber-data-cadangan vs tidak: cek di halaman *Profil Klaster*.
- `ari_kproto_vs_kmeans_num` mendekati 1 berarti fitur kategorikal hampir tidak mengubah hasil dibanding K-Means numerik.
- `ari_kproto_vs_provinsi` rendah berarti klaster **bukan** sekadar pembagian provinsi.
""")
    st.divider()
    st.subheader(f"Perbandingan langsung pada k = {k}")
    l_num, l_oh = run_kmeans_pair(only_reserve, k)
    G = get_gower(only_reserve)
    from sklearn.metrics import silhouette_score as sil
    comp = pd.DataFrame({
        "Metode": ["K-Prototypes", "K-Means (numerik)", "K-Means (one-hot)"],
        "Silhouette (Gower)": [sil(G, x, metric="precomputed") for x in (labels, l_num, l_oh)],
        "ARI vs K-Prototypes": [1.0, ARI(labels, l_num), ARI(labels, l_oh)],
        "Ukuran klaster": [", ".join(map(str, np.bincount(x))) for x in (labels, l_num, l_oh)]})
    st.dataframe(comp.round(3), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Penjelasan AI (opsional)")
    if not llm_available():
        st.info(how_to_enable_message())
    else:
        mode = st.radio("Mode penjelasan", ["Mode presentasi (5 poin singkat)", "Mode laporan (paragraf)"], horizontal=True, key="mode_eval_ai")
        if st.button("Jelaskan hasil ini dalam bahasa sederhana", key="btn_eval_ai"):
            eval_df = R if R is not None else pd.read_csv(DATA / "eval_k.csv")
            ctx = build_eval_context(eval_df, k, only_reserve, gamma)
            if "Mode presentasi" in mode:
                instr = "Jelaskan dalam tepat 5 poin singkat (bullet)."
            else:
                instr = "Jelaskan dalam 2-4 paragraf singkat bergaya laporan."
            prompt = f"""{instr}
Wajib bahas: mengapa k tertentu dipilih/ditolak (berdasarkan cost/silhouette/stabilitas), makna silhouette Gower, stabilitas (ARI antar-seed), ARI terhadap K-Means numerik dan terhadap provinsi, serta perbandingan K-Prototypes vs K-Means numerik vs K-Means one-hot.
WAJIB jujur: bila K-Means one-hot setara atau lebih baik pada suatu metrik, katakan demikian secara eksplisit.
Konteks:
{ctx}"""
            with st.spinner("Membuat penjelasan..."):
                out = generate(SYSTEM_PROMPT_BASE, prompt, max_tokens=900)
            render_ai_output(out, ctx, "penjelasan_evaluasi_ai.md", key_prefix="eval")

elif page == "Peta Hasil Klaster":
    page_header("Peta Hasil Klaster", f"K-Prototypes · k={k} · gamma={gamma} · n_init={n_init} · seed={seed}")
    c = st.columns(4)
    with c[0]: kpi_card("Jumlah tambang", str(len(d)))
    with c[1]: kpi_card("Biaya (cost)", f"{cost:,.0f}")
    with c[2]: kpi_card("Silhouette (Gower)", f"{silhouette_score(get_gower(only_reserve), labels, metric='precomputed'):.3f}")
    with c[3]: kpi_card("Gamma (γ)", str(gamma))
    o = st.columns([1,1,1,1,2])
    basemap = o[0].selectbox("Basemap", list(BASEMAPS.keys()), index=0, key="basemap_cluster")
    sp = o[1].checkbox("Pelabuhan", True)
    ss = o[2].checkbox("Smelter", True)
    sf = o[3].checkbox("Terminal feri", False)
    sel = o[4].multiselect("Tampilkan klaster", cname_order, default=cname_order)
    render_cluster_badges(cname_order, cmap)
    st.plotly_chart(cluster_map(d[d.klaster.isin(sel)], "klaster", sp, ss, sf, basemap=basemap, height=640), width="stretch")
    sz = d.klaster.value_counts().reindex(cname_order).rename("jumlah").reset_index()
    st.dataframe(sz, hide_index=True, width="stretch")
    out = d[["Nama objek", "Kabupaten", "Provinsi", "klaster"]].assign(**raw.round(2))
    st.download_button("⬇️ Unduh hasil (CSV)", out.to_csv(index=False).encode(), "hasil_klaster.csv", "text/csv")

elif page == "Profil Klaster":
    page_header("Profil Klaster", "Ringkasan median fitur dan komposisi tiap klaster.")
    st.caption("Nama klaster dibuat otomatis (heuristik): tingkat cadangan relatif antar-klaster + rata-rata z-score jarak (akses baik < −0,3 < sedang < +0,3 < terbatas).")
    prof = raw.groupby(d.klaster).agg(**{LABEL[c]: (c, "median") for c in NUM_COLS})
    prof.insert(0, "Jumlah", d.klaster.value_counts())
    prof = prof.reindex(cname_order)
    prof.columns = ["Jumlah"] + [fmt(c) + " — median" for c in NUM_COLS]
    st.subheader("Median fitur numerik (satuan asli)")
    st.dataframe(prof.round(2), width="stretch")

    st.subheader("Radar: posisi relatif klaster (z-score median)")
    med = Xz.groupby(d.klaster).median().reindex(cname_order)
    fig = go.Figure()
    for n in cname_order:
        v = med.loc[n].tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=[LABEL[c] for c in NUM_COLS] + [LABEL[NUM_COLS[0]]], name=n,
                                      line=dict(color=cmap[n]), fill="toself", opacity=0.35))
    fig.update_layout(height=520, polar=dict(radialaxis=dict(visible=True)))
    st.plotly_chart(fig, width="stretch")
    st.caption("Untuk jarak, nilai tinggi = lebih jauh (akses lebih buruk).")

    st.subheader("Komposisi kategorikal per klaster")
    cc = st.selectbox("Variabel", list(cat.columns))
    ct = pd.crosstab(d.klaster, cat[cc], normalize="index").reindex(cname_order).mul(100).round(1)
    st.plotly_chart(px.bar(ct, barmode="stack", labels={"value": "%", "klaster": ""}), width="stretch")
    st.dataframe(pd.crosstab(d.klaster, cat[cc]).reindex(cname_order), width="stretch")

elif page == "Cek Tambang":
    page_header("Cek Tambang", "Lihat posisi satu tambang terhadap median klasternya.")
    nm = st.selectbox("Pilih tambang", d["Nama objek"].tolist())
    r = d[d["Nama objek"] == nm].iloc[0]
    i = r.name
    st.markdown(f"### {nm}\n{r.Kecamatan}, {r.Kabupaten}, {r.Provinsi}")
    c = st.columns(3)
    c[0].metric("Klaster", r.klaster.split(":")[0])
    c[1].metric("Status · Izin", f"{r.Status} · {r['Jenis Izin']}")
    c[2].metric("Bijih terbukti", f"{r['Bijih Terbukti (Ton)'] / 1e6:,.2f} juta ton" if r["Bijih Terbukti (Ton)"] > 0 else "tidak ada data")
    st.write(f"Karakter klaster: **{r.klaster.split(': ', 1)[1]}**")
    cm = raw.groupby(d.klaster).median().loc[r.klaster]
    cmp_ = pd.DataFrame({"Tambang ini": raw.loc[i], "Median klaster": cm}).rename(index=lambda c: fmt(c)).round(2)
    st.dataframe(cmp_, width="stretch")
    st.info(f"Pelabuhan terdekat (dari daftar pelabuhan): **{r.pelabuhan_terdekat}** · Smelter terdekat: **{r.smelter_terdekat}**. "
            "Jarak yang dipakai model berasal dari kolom asli dataset bila tersedia, sehingga bisa sedikit berbeda dari nama terdekat ini.")
    if r.jarak_jalan_imputed:
        st.warning("Jarak ke jalan untuk tambang ini kosong pada data asli dan diimputasi (median provinsi).")
    b1,b2,b3,b4 = st.columns(4)
    basemap_m = b1.selectbox("Basemap", list(BASEMAPS.keys()), index=0, key="basemap_mine")
    show_p = b2.checkbox("Pelabuhan", True, key="mine_p")
    show_s = b3.checkbox("Smelter", True, key="mine_s")
    show_f = b4.checkbox("Terminal feri", False, key="mine_f")
    figm = cluster_map(d, "klaster", show_p, show_s, show_f, height=520, basemap=basemap_m, selected_name=nm)
    st.plotly_chart(figm, width="stretch")
    st.caption(f"Garis menunjukkan jarak lurus (haversine/kolom dataset) ke pelabuhan terdekat ({r.pelabuhan_terdekat}) dan smelter terdekat ({r.smelter_terdekat}).")

    st.divider()
    st.subheader("Ringkasan AI (opsional)")
    if not llm_available():
        st.info(how_to_enable_message())
    else:
        if st.button("Ringkasan AI untuk tambang ini", key="btn_mine_ai"):
            ctx = build_mine_context(r, cm, r.klaster, r.pelabuhan_terdekat, r.smelter_terdekat)
            prompt = f"""Buat ringkasan maksimal sekitar 150 kata untuk tambang ini.
Wajib mencakup: posisi tambang terhadap median klasternya (lebih besar/kecil bijih & luas, lebih dekat/jauh untuk tiap jarak relevan), kekuatan, hambatan logistik, dan peringatan bila jarak jalan diimputasi atau data cadangan kosong.
Gunakan hanya konteks. Jangan mengarang.
Konteks:
{ctx}"""
            with st.spinner("Membuat ringkasan..."):
                out = generate(SYSTEM_PROMPT_BASE, prompt, max_tokens=450)
            render_ai_output(out, ctx, f"ringkasan_{str(nm)[:40].replace(' ','_')}.md", key_prefix="mine")

elif page == "Narasi Klaster (AI)":
    st.header("Narasi Klaster (AI)")
    st.caption("LLM hanya menjelaskan angka yang sudah dihitung Python. Hasil klaster tidak diubah.")
    if not llm_available():
        st.info(how_to_enable_message())
    else:
        include_names = st.checkbox("Minta usulan nama klaster deskriptif (opsional)", value=False)
        if st.button("Buat narasi", key="btn_narasi"):
            eval_row = _current_eval_row()
            ctx = build_cluster_context(raw, cat, d, names, k, gamma, only_reserve, cost, eval_row)
            extra = ""
            if include_names:
                extra = "\n(6) Usulan nama klaster deskriptif singkat per klaster (1 nama per klaster). Tegaskan ini hanya usulan; tidak mengubah nama heuristik di aplikasi."
            prompt = f"""Buat narasi klasterisasi berdasarkan konteks.
Susun output terstruktur:
(1) Ringkasan umum.
(2) Satu paragraf per klaster (ciri sumber daya, ciri akses, komposisi provinsi/status, interpretasi dengan kata 'diduga/kemungkinan' bila perlu).
(3) Perbandingan antar-klaster.
(4) Keterbatasan data/model yang relevan.{extra}

Gunakan hanya angka dari konteks.
Konteks:
{ctx}"""
            with st.spinner("Membuat narasi..."):
                out = generate(SYSTEM_PROMPT_BASE, prompt, max_tokens=1400)
            render_ai_output(out, ctx, "narasi_klaster_ai.md", key_prefix="narasi")

elif page == "Tanya Data (AI)":
    st.header("Tanya Data (AI)")
    st.caption("Pertanyaan diterjemahkan LLM menjadi filter JSON, lalu dijalankan dengan pandas (tanpa eksekusi kode).")
    if not llm_available():
        st.info(how_to_enable_message())
    else:
        examples = [
            "tambang di Konawe Utara dengan bijih di atas 5 juta ton dan jarak smelter di bawah 30 km",
            "tambang operasi produksi di Sulawesi Tengah dengan jarak pelabuhan di bawah 20 km",
            "tambang tanpa data cadangan yang jarak jalannya di bawah 1 km",
            "5 tambang dengan bijih terbesar di Sulawesi Tenggara",
            "tambang dengan jarak smelter di atas 100 km dan jarak feri di bawah 50 km",
        ]
        st.markdown("**Contoh pertanyaan (klik untuk pakai):**")
        ex_cols = st.columns(1)
        if "tanya_q" not in st.session_state:
            st.session_state["tanya_q"] = ""
        for ex in examples:
            if st.button(ex, key=f"ex_{hash(ex)}"):
                st.session_state["tanya_q"] = ex
        q = st.text_area("Pertanyaan Anda", key="tanya_q", height=90)
        if st.button("Jalankan pertanyaan", key="btn_tanya"):
            if not q.strip():
                st.warning("Masukkan pertanyaan terlebih dahulu.")
            else:
                schema = build_filter_schema(d)
                prompt = f"""Tugas: ubah pertanyaan pengguna menjadi spesifikasi filter JSON untuk dataframe tambang nikel.
Kembalikan HANYA JSON valid (tanpa markdown, tanpa penjelasan di luar JSON) dengan skema:
{{"filters":[{{"column":"...","op":"==|!=|>|>=|<|<=|in|contains","value":...}}],"sort_by":"...atau null","ascending":true,"limit":50,"explanation":"..."}}

Aturan:
- Gunakan hanya kolom yang diizinkan.
- Operator hanya dari daftar yang diberikan.
- Untuk 'bijih di atas 5 juta ton' gunakan kolom "Bijih Terbukti (Ton)" dengan nilai 5000000 (konversi juta ton -> ton).
- Untuk jarak, satuan km (kolom jarak_* sudah km).
- Jika pengguna minta 'terbesar/terkecil/top N', gunakan sort_by + ascending + limit.
- Jika pertanyaan tidak bisa dipetakan aman, kembalikan filters kosong dan jelaskan di explanation.
- Jangan menghasilkan kode Python/SQL.

{schema}

Pertanyaan pengguna: {q}"""
                with st.spinner("Menerjemahkan pertanyaan..."):
                    raw_out = generate(SYSTEM_PROMPT_BASE, prompt, max_tokens=700, temperature=0)
                # parse JSON
                spec = None
                err = None
                try:
                    txt = raw_out.strip()
                    # ambil blok JSON jika ada teks sekitar
                    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
                    if m:
                        txt = m.group(0)
                    spec = json.loads(txt)
                    spec = validate_filter_spec(spec)
                except Exception as e:
                    err = e
                if err or spec is None:
                    st.error("Gagal memahami/validasi filter dari AI. Coba ulangi dengan pertanyaan lebih spesifik.")
                    with st.expander("Detail teknis (untuk debug)"):
                        st.text(str(err))
                        st.text(raw_out)
                else:
                    st.subheader("Filter yang diterapkan (dapat diperiksa)")
                    st.json(spec)
                    result, details = apply_filters(d, spec)
                    st.write(f"Jumlah baris hasil: **{len(result)}** (limit {spec['limit']})")
                    if details:
                        det_df = pd.DataFrame([
                            {"kolom": x["filter"]["column"], "op": x["filter"]["op"], "value": str(x["filter"]["value"]),
                             "baris_sebelum": x["rows_before"], "baris_sesudah": x["rows_after"]} for x in details
                        ])
                        st.dataframe(det_df, width="stretch", hide_index=True)
                    if result.empty:
                        # jelaskan filter paling membatasi (python)
                        if details:
                            worst = min(details, key=lambda x: x["rows_after"])
                            f = worst["filter"]
                            st.warning(f"Hasil kosong. Filter paling membatasi: {f['column']} {f['op']} {f['value']} (tersisa {worst['rows_after']} baris setelah filter ini).")
                        else:
                            st.warning("Hasil kosong.")
                    else:
                        show_cols = [c for c in ["Nama objek", "Kabupaten", "Provinsi", "Status", "Jenis Izin", "Bijih Terbukti (Ton)", "Luas Wilayah", "jarak_pelabuhan", "jarak_jalan", "jarak_smelter", "jarak_feri", "klaster"] if c in result.columns]
                        st.dataframe(result[show_cols], width="stretch")
                        st.plotly_chart(cluster_map(result, "klaster" if "klaster" in result.columns else None, True, True, False, height=480), width="stretch")

elif page == "Draf Laporan (AI)":
    st.header("Draf Laporan (AI)")
    st.caption("Draf untuk diedit peneliti. LLM hanya memakai angka dari konteks yang dihitung Python.")
    if not llm_available():
        st.info(how_to_enable_message())
    else:
        sections = st.multiselect(
            "Pilih bagian laporan",
            ["Data & Preprocessing", "Metodologi", "Hasil Klasterisasi", "Pembahasan", "Keterbatasan & Saran"],
            default=["Data & Preprocessing", "Metodologi", "Hasil Klasterisasi", "Keterbatasan & Saran"],
        )
        if st.button("Buat draf", key="btn_draf"):
            if not sections:
                st.warning("Pilih minimal satu bagian.")
            else:
                eval_row = _current_eval_row()
                cluster_ctx = build_cluster_context(raw, cat, d, names, k, gamma, only_reserve, cost, eval_row)
                try:
                    eval_df = pd.read_csv(DATA / "eval_k.csv")
                except Exception:
                    eval_df = pd.DataFrame()
                eval_ctx = build_eval_context(eval_df, k, only_reserve, gamma) if not eval_df.empty else "Evaluasi tidak tersedia."
                data_notes = """RINGKASAN MASALAH DATA (PREPROCESSING):
- Logam Terbukti (Ton): 71 baris bernilai > bijih (format titik ribuan ambigu) -> TIDAK dipakai sebagai fitur.
- Status Penyelidikan: label tidak konsisten (Eksplorasi/Explorasi/Explorasi Rinci) -> disatukan.
- Jenis Izin: spasi di belakang 'IUP' -> strip().
- Bijih Terbukti: 113 dari 264 tambang bernilai 0 (kemungkinan belum ada data) -> fitur penanda data_cadangan; opsi analisis tanpa baris nol.
- Mine_port, Mine_Smelter: 29 nilai kosong; sebagian tidak cocok dengan dataset pelabuhan -> kolom asli dipakai; kosong diisi jarak haversine.
- Mine_road: 29 nilai kosong, data jaringan jalan tidak tersedia -> imputasi median per provinsi.
- Luas Wilayah: bertipe teks, 2 kosong -> konversi numerik, imputasi median.
- Pelabuhan Maluku LETI: latitude -0,1685 (tidak masuk akal) -> diasumsikan -8,1685 (perlu verifikasi).
- Pelabuhan: CSV bertitik koma; ada anchorage -> hanya PORT & OFFSHORE_TERMINAL.
- Terminal feri (gpkg): mencakup seluruh area OSM -> disaring ke Sulawesi–Maluku (96 titik).
- Provinsi: Maluku hanya 1 tambang -> digabung dengan Maluku Utara.
- Transformasi: log1p lalu z-score untuk fitur numerik."""
                full_ctx = cluster_ctx + "\n\n" + eval_ctx + "\n\n" + data_notes
                parts_out = ["# DRAF LAPORAN — perlu diedit dan diverifikasi", "", f"_Dihasilkan AI berdasarkan konteks data terhitung. Model: {k} klaster, gamma={gamma}, only_reserve={only_reserve}._", ""]
                section_prompts = {
                    "Data & Preprocessing": "Tulis bagian Data & Preprocessing (akademik, orang ketiga). Jelaskan sumber data, masalah kualitas data dan penanganannya, serta transformasi. Gunakan hanya konteks.",
                    "Metodologi": "Tulis bagian Metodologi. Jelaskan K-Prototypes (campuran numerik+kategorikal, jarak Euclidean+matching, gamma), fitur yang dipakai, alasan pemilihan k berdasarkan metrik pada konteks, dan perbandingan dengan K-Means (numerik/one-hot) secara jujur. Gunakan hanya konteks.",
                    "Hasil Klasterisasi": "Tulis bagian Hasil Klasterisasi. Deskripsikan tiap klaster berdasarkan profil (sumber daya, akses, komposisi). Bedakan fakta vs interpretasi (diduga/kemungkinan). Gunakan hanya konteks.",
                    "Pembahasan": "Tulis bagian Pembahasan. Bandingkan klaster, implikasi aksesibilitas/infrastruktur terhadap potensi pengembangan (sebagai hipotesis, gunakan kata 'diduga/kemungkinan'), dan kaitkan dengan perbandingan metode. Jangan mengarang angka/sumber.",
                    "Keterbatasan & Saran": "Tulis bagian Keterbatasan & Saran. Sebutkan keterbatasan data (cadangan belum tercatat, imputasi jalan, feri OSM mungkin tidak lengkap, jarak garis lurus/bukan tempuh, koreksi koordinat LETI asumsi, logam terbukti tidak dipakai, silhouette Gower) dan saran hati-hati. Gunakan hanya konteks.",
                }
                for sec in sections:
                    with st.spinner(f"Menulis bagian: {sec}..."):
                        p = section_prompts[sec] + "\n\nKonteks:\n" + full_ctx
                        out = generate(SYSTEM_PROMPT_BASE, p, max_tokens=900)
                    parts_out.append(f"## {sec}")
                    parts_out.append(out)
                    parts_out.append("")
                final = "\n".join(parts_out)
                st.session_state["draft_report"] = final
                st.session_state["draft_context"] = full_ctx
            if "draft_report" in st.session_state:
                render_ai_output(st.session_state["draft_report"], st.session_state.get("draft_context", ""), "draf_laporan_klaster_ai.md", key_prefix="draft")

elif page == "Catatan & Keterbatasan":
    page_header("Catatan & Keterbatasan", "Batasan data dan interpretasi hasil.")
    st.markdown("""
- **Tambang tanpa data cadangan (113)** kemungkinan berarti *belum tercatat*, bukan *tidak ada bijih*. Gunakan sakelar di sidebar untuk membandingkan dengan analisis 151 tambang ber-cadangan.
- **`Logam Terbukti` tidak dipakai** karena data rusak (71 baris logam > bijih).
- **Jarak ke jalan** memiliki variasi kecil (median < 1 km) dan 29 nilai diimputasi; kontribusinya ke pemisahan klaster rendah.
- **Jarak pelabuhan/smelter** memakai kolom asli dataset bila ada; nilai kosong diisi jarak garis lurus (haversine), bukan jarak tempuh.
- **Terminal feri** berasal dari OpenStreetMap dan kemungkinan tidak lengkap (terutama Maluku Utara), sehingga jarak feri yang besar tidak selalu berarti tidak ada akses laut.
- **Koordinat pelabuhan LETI** dikoreksi dengan asumsi; verifikasi ke sumber asli.
- **Silhouette berbasis Gower** bukan ukuran objektif tunggal; gunakan bersama stabilitas dan interpretabilitas.
- Hasil K-Prototypes sensitif terhadap γ, k, dan inisialisasi. Dokumentasikan pengaturan yang dipakai pada laporan.
- Nama klaster bersifat heuristik; interpretasi akhir harus dibuat peneliti berdasarkan tabel profil.
""")
