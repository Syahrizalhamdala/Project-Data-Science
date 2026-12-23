import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import build_features, default_gamma, fit_kproto, gower, load_data, name_clusters  # noqa: E402

APP = str(ROOT / "app.py")

PAGES = [
    "Beranda",
    "Data & Preprocessing",
    "Eksplorasi Data (EDA)",
    "Pemilihan k & Perbandingan Metode",
    "Peta Hasil Klaster",
    "Profil Klaster",
    "Cek Tambang",
    "Catatan & Keterbatasan",
]

# Baseline angka kunci (default: k=4, gamma=g0, n_init=10, seed=0)
BASELINE = {
    False: {
        "n": 264,
        "g0": 0.5,
        "cost": 1024.99914,
        "sil": 0.222685,
        "sizes": {
            "K0: Cadangan sedang, akses terbatas": 51,
            "K1: Cadangan besar, akses sedang": 60,
            "K2: Cadangan kecil, akses baik": 62,
            "K3: Tanpa data cadangan, akses terbatas": 91,
        },
        "med_bijih": {
            "K0: Cadangan sedang, akses terbatas": 1.816089,
            "K1: Cadangan besar, akses sedang": 4.832,
            "K2: Cadangan kecil, akses baik": 0.997534,
            "K3: Tanpa data cadangan, akses terbatas": 0.0,
        },
    },
    True: {
        "n": 151,
        "g0": 0.5,
        "cost": 516.960075,
        "sil": 0.233265,
        "sizes": {
            "K0: Cadangan sedang, akses terbatas": 26,
            "K1: Cadangan besar, akses sedang": 36,
            "K2: Cadangan sedang, akses terbatas": 45,
            "K3: Cadangan kecil, akses baik": 44,
        },
        "med_bijih": {
            "K0: Cadangan sedang, akses terbatas": 6.502719,
            "K1: Cadangan besar, akses sedang": 6.817336,
            "K2: Cadangan sedang, akses terbatas": 1.71,
            "K3: Cadangan kecil, akses baik": 1.128871,
        },
    },
}


def _compute(only_reserve: bool):
    m, *_ = load_data()
    d, raw, Xz, cat = build_features(m, only_reserve)
    g0 = round(default_gamma(Xz), 2)
    labels, cost = fit_kproto(Xz, cat, 4, g0, 10, 0)
    names = name_clusters(Xz, raw, labels)
    d2 = d.assign(klaster=pd.Series(labels).map(names).to_numpy(), kid=labels)
    G = gower(Xz, cat)
    sil = float(silhouette_score(G, labels, metric="precomputed"))
    sizes = {k: int(v) for k, v in sorted(d2.klaster.value_counts().to_dict().items())}
    med_bijih = {idx: float(round(v, 6)) for idx, v in raw.groupby(d2.klaster)["bijih"].median().to_dict().items()}
    return {"n": len(d2), "g0": g0, "cost": round(cost, 6), "sil": round(sil, 6), "sizes": sizes, "med_bijih": med_bijih}


@pytest.mark.parametrize("only_reserve", [False, True])
def test_baseline_numbers_identical(only_reserve):
    got = _compute(only_reserve)
    assert got == BASELINE[only_reserve]


def _run_page(page: str, only_reserve: bool = False):
    os.environ.pop("ANTHROPIC_API_KEY", None)
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    assert not at.exception
    # navigasi: support radio (lama) atau st.navigation
    if at.sidebar.radio:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    # toggle only_reserve bila ada
    if at.sidebar.toggle:
        at.sidebar.toggle[0].set_value(only_reserve).run()
        assert not at.exception
    # navigate again by radio if present
    if at.sidebar.radio:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    return at


@pytest.mark.parametrize("only_reserve", [False, True])
@pytest.mark.parametrize("page", PAGES)
def test_pages_no_exception(page, only_reserve):
    at = _run_page(page, only_reserve=only_reserve)
    assert not at.exception
