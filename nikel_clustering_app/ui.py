"""Komponen tampilan (tanpa logika model)."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Palet klaster colorblind-safe (Okabe-Ito) - didefinisikan sekali.
CLUSTER_COLORS = [
    "#0072B2",  # biru
    "#E69F00",  # oranye
    "#009E73",  # hijau kebiruan
    "#D55E00",  # vermillion
    "#CC79A7",  # ungu muda
    "#56B4E9",  # biru muda
    "#F0E442",  # kuning
    "#7A5195",  # ungu tua
]

FACILITY_COLORS = {
    "pelabuhan": "#4CC9F0",
    "smelter": "#F77F00",
    "feri": "#80ED99",
}
FACILITY_MARKERS = {
    "pelabuhan": dict(symbol="triangle-up", size=10),
    "smelter": dict(symbol="diamond", size=12),
    "feri": dict(symbol="square", size=8),
}

BASEMAPS = {
    "Gelap": "carto-darkmatter",
    "Terang": "carto-positron",
    "Jalan (OSM)": "open-street-map",
    "Satelit (Esri)": {
        "version": 8,
        "sources": {
            "esri-satellite": {
                "type": "raster",
                "tiles": [
                    "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                ],
                "tileSize": 256,
                "attribution": "Esri World Imagery",
            }
        },
        "layers": [{"id": "esri-satellite", "type": "raster", "source": "esri-satellite"}],
    },
}


def cluster_color_map(names_in_order: list[str]) -> dict[str, str]:
    return {name: CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i, name in enumerate(names_in_order)}


def register_plotly_template() -> None:
    font = "Inter, 'Plus Jakarta Sans', 'Segoe UI', sans-serif"
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        font=dict(family=font, size=13),  # warna mengikuti tema Streamlit/Plotly default
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CLUSTER_COLORS,
        title=dict(x=0, xanchor="left", font=dict(size=16, family=font)),
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_size=12, font_family=font),
        xaxis=dict(gridcolor="rgba(148,163,184,0.18)", zerolinecolor="rgba(148,163,184,0.2)", automargin=True),
        yaxis=dict(gridcolor="rgba(148,163,184,0.18)", zerolinecolor="rgba(148,163,184,0.2)", automargin=True),
    )
    pio.templates["nikel"] = tpl
    pio.templates.default = "nikel"


def inject_css() -> None:
    """CSS kustom ringan. Selector Streamlit bisa berubah; diberi komentar dan aman bila gagal."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {
    font-family: 'Inter', 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-variant-numeric: tabular-nums;
}
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.02em; }
/* metric cards (selector Streamlit; aman bila berubah) */
[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148,163,184,0.25);
    border-radius: 14px; padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.06);
}
[data-testid="stMetricLabel"] { font-weight: 500; opacity: 0.85; }
[data-testid="stMetricValue"] { font-weight: 700; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
div.stButton > button { border-radius: 10px; font-weight: 600; }
div.stDownloadButton > button { border-radius: 10px; font-weight: 600; }
div[data-testid="stDataFrame"] { border: 1px solid rgba(148,163,184,0.2); border-radius: 12px; overflow: hidden; }
.hero {
    background: linear-gradient(135deg, #13283D 0%, #1F6F78 100%);
    color: #F8FAFC; padding: 28px 30px; border-radius: 18px; margin-bottom: 1rem;
    border: 1px solid rgba(255,255,255,0.08);
}
.hero h1 { color: #F8FAFC; margin: 0 0 6px 0; font-size: 2rem; line-height: 1.2; }
.hero p { margin: 0; color: rgba(248,250,252,0.86); font-size: 1rem; }
.cluster-pill {
    display: inline-block; padding: 4px 10px; border-radius: 999px; color: white;
    font-size: 0.8rem; font-weight: 600; margin-right: 6px; margin-bottom: 4px;
    letter-spacing: 0.01em;
}
.small-muted { opacity: 0.78; font-size: 0.9rem; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { padding: 10px 14px; border-radius: 10px 10px 0 0; }
/* hide default footer/menu clutter (selector may change; safe no-op if not matched) */
footer { visibility: hidden; height: 0; }
</style>
""",
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def cluster_badge(name: str, color: str) -> str:
    safe = html.escape(str(name))
    return f"<span class='cluster-pill' style='background:{color}'>{safe}</span>"


def render_cluster_badges(names: list[str], cmap: dict[str, str]) -> None:
    pills = "".join(cluster_badge(n, cmap.get(n, "#64748B")) for n in names)
    st.markdown(f"<div style='margin:0.25rem 0 0.75rem 0'>{pills}</div>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)
