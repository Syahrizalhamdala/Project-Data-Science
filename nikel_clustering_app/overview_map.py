"""Peta ringkasan: tambang nikel + pelabuhan + smelter (+ terminal feri opsional).
Mandiri: membaca langsung dari folder data/, tidak bergantung variabel lain di app.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
BASEMAPS = {
    "Gelap": "carto-darkmatter",
    "Terang": "carto-positron",
    "Jalan (OSM)": "open-street-map",
    "Mapbox Streets": "mapbox://styles/mapbox/streets-v12",
    "Mapbox Satelit": "mapbox://styles/mapbox/satellite-streets-v12",
}


def _mapbox_token():
    try:
        return st.secrets.get("MAPBOX_TOKEN", "")
    except Exception:
        import os
        return os.environ.get("MAPBOX_TOKEN", "")


@st.cache_data
def _load():
    m = pd.read_csv(DATA / "tambang_clean.csv")
    p = pd.read_csv(DATA / "pelabuhan.csv")
    s = pd.read_csv(DATA / "smelter.csv")
    f = pd.read_csv(DATA / "feri.csv")
    return m, p, s, f


def _scattermap(**kwargs):
    # Kompatibel dengan Plotly lama/baru (Streamlit 1.37 membundel Plotly.js lama).
    trace_cls = getattr(go, "Scattermapbox", None) or go.Scattermap
    # Scattermapbox pakai 'lon'/'lat' juga di plotly.py modern; aman.
    return trace_cls(**kwargs)


def _apply_map_layout(fig, basemap, height, token=""):
    Trace = getattr(go, "Scattermapbox", None)
    use_mapbox = Trace is not None
    style = basemap
    if use_mapbox and isinstance(style, dict):
        style = "open-street-map"
    map_cfg = dict(style=style, center=dict(lat=-2.6, lon=124.0), zoom=4.8)
    if str(basemap).startswith("mapbox://") and token:
        map_cfg["accesstoken"] = token
    if use_mapbox:
        fig.update_layout(mapbox=map_cfg)
    else:
        # plotly >=7 uses `map` and does not support mapbox accesstoken/style URL the same way
        if not str(style).startswith("mapbox://"):
            fig.update_layout(map=map_cfg)
        else:
            fig.update_layout(map=dict(style="open-street-map", center=dict(lat=-2.6, lon=124.0), zoom=4.8))
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)")
    return fig


def build_overview_figure(basemap="carto-darkmatter", show_ports=True, show_smelters=True,
                          show_ferry=False, show_mines=True, height=560):
    m, p, s, f = _load()
    m = m.dropna(subset=["latitude", "longitude"])
    fig = go.Figure()

    if show_mines:
        ada = m[m["Bijih Terbukti (Ton)"] > 0]
        tidak = m[m["Bijih Terbukti (Ton)"] <= 0]
        fig.add_trace(_scattermap(
            lat=tidak.latitude, lon=tidak.longitude, mode="markers", name="Tambang (tanpa data cadangan)",
            marker=dict(size=6, color="#9aa5b1", opacity=0.75),
            text=tidak["Nama objek"] + "<br>" + tidak["Kabupaten"] + " · " + tidak["Status"], hoverinfo="text"))
        size = 6 + np.sqrt(ada["Bijih Terbukti (Ton)"] / 1e6).clip(upper=14) * 1.6
        fig.add_trace(_scattermap(
            lat=ada.latitude, lon=ada.longitude, mode="markers", name="Tambang (ada cadangan)",
            marker=dict(size=size, color="#f2a65a", opacity=0.85),
            text=ada["Nama objek"] + "<br>" + ada["Kabupaten"] + " · " + ada["Status"]
                 + "<br>Bijih: " + (ada["Bijih Terbukti (Ton)"] / 1e6).round(2).astype(str) + " juta ton", hoverinfo="text"))
    if show_ferry:
        fig.add_trace(_scattermap(lat=f.latitude, lon=f.longitude, mode="markers", name="Terminal feri",
                                  marker=dict(size=6, color="#3ddc97", opacity=0.8),
                                  text=f.name.fillna("Terminal feri"), hoverinfo="text"))
    if show_ports:
        fig.add_trace(_scattermap(lat=p.Latitude, lon=p.Longitude, mode="markers", name="Pelabuhan",
                                  marker=dict(size=10, color="#4ea8ff", opacity=0.95),
                                  text="Pelabuhan " + p.Name.astype(str), hoverinfo="text"))
    if show_smelters:
        fig.add_trace(_scattermap(lat=s.latitude, lon=s.longitude, mode="markers", name="Smelter",
                                  marker=dict(size=14, color="#ff4d4f", opacity=0.95),
                                  text="Smelter " + s.perusahaan.astype(str) + "<br>" + s.status.astype(str), hoverinfo="text"))

    token = _mapbox_token()
    _apply_map_layout(fig, basemap, height, token=token)
    return fig


def render_overview_map(height=560):
    """Panggil fungsi ini di halaman Beranda."""
    c = st.columns([1.2, 1, 1, 1, 1])
    options = list(BASEMAPS)
    token = _mapbox_token()
    default_idx = options.index("Mapbox Streets") if token and "Mapbox Streets" in options else 0
    basemap = BASEMAPS[c[0].selectbox("Basemap", options, index=default_idx, key="beranda_basemap")]
    mines = c[1].checkbox("Tambang", True, key="beranda_mines")
    ports = c[2].checkbox("Pelabuhan", True, key="beranda_ports")
    smel = c[3].checkbox("Smelter", True, key="beranda_smelters")
    ferry = c[4].checkbox("Terminal feri", False, key="beranda_ferry")
    if str(basemap).startswith("mapbox://") and not token:
        st.warning("MAPBOX_TOKEN belum diisi di .streamlit/secrets.toml, jadi basemap Mapbox tidak bisa dimuat.")
    fig = build_overview_figure(basemap, ports, smel, ferry, mines, height)
    if not len(fig.data):
        st.warning("Tidak ada layer yang dipilih.")
        return
    st.plotly_chart(fig, width="stretch", key="beranda_map")
    st.caption("Ukuran titik tambang mengikuti akar cadangan bijih; abu-abu = tanpa data cadangan. "
               "Biru = pelabuhan, merah = smelter, hijau = terminal feri.")
