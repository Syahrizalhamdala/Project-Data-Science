import os
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


PAGES = ["Beranda", "Data & Preprocessing", "Eksplorasi Data (EDA)", "Pemilihan k & Perbandingan Metode",
         "Peta Hasil Klaster", "Profil Klaster", "Cek Tambang", "Narasi Klaster (AI)", "Tanya Data (AI)",
         "Draf Laporan (AI)", "Catatan & Keterbatasan"]


def _run_page(page: str, only_reserve: bool = False):
    os.environ.pop("ANTHROPIC_API_KEY", None)
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    assert not at.exception
    # navigasi: support st.navigation atau radio lama
    if at.sidebar.radio:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    # toggle only_reserve (cari toggle pertama)
    if at.sidebar.toggle:
        at.sidebar.toggle[0].set_value(only_reserve).run()
        assert not at.exception
    if at.sidebar.radio:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_pages_smoke_no_api_key(page):
    at = _run_page(page, only_reserve=False)
    # no unhandled exception
    assert not at.exception


@pytest.mark.parametrize("page", ["Profil Klaster", "Peta Hasil Klaster", "Cek Tambang", "Narasi Klaster (AI)"])
def test_pages_smoke_only_reserve_true(page):
    at = _run_page(page, only_reserve=True)
    assert not at.exception


def test_narasi_button_mocked(monkeypatch):
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)
    os.environ.pop("LLM_PROVIDER", None)
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["GEMINI_API_KEY"] = ""
    at.secrets["ANTHROPIC_API_KEY"] = ""
    at.run()
    at.sidebar.radio[0].set_value("Narasi Klaster (AI)").run()
    assert not at.exception
    # without key, info shown and no button crash; page renders
    assert any("belum aktif" in (i.value.lower()) for i in at.info)


def test_ai_pages_no_api_call_on_load(monkeypatch):
    # ensure no anthropic import/call by making generate raise if called
    import llm
    called = {"n": 0}
    real = llm.generate

    def spy(*a, **k):
        called["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(llm, "generate", spy)
    os.environ.pop("ANTHROPIC_API_KEY", None)
    for page in ["Narasi Klaster (AI)", "Tanya Data (AI)", "Draf Laporan (AI)"]:
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    assert called["n"] == 0
