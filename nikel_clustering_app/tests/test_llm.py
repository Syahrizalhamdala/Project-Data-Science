import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
from core import LABEL, UNIT, build_features, fit_kproto, load_data, name_clusters  # noqa: E402


@pytest.fixture()
def data_bundle():
    m, ports, smelters, ferries = load_data()
    d, raw, Xz, cat = build_features(m, only_reserve=False)
    labels, cost = fit_kproto(Xz, cat, k=4, gamma=0.78, n_init=2, seed=0)
    names = name_clusters(Xz, raw, labels)
    d = d.assign(klaster=pd.Series(labels).map(names).to_numpy(), kid=labels)
    return {
        "m": m, "d": d, "raw": raw, "Xz": Xz, "cat": cat,
        "labels": labels, "names": names, "cost": cost,
    }


# ---------------- filter validator ----------------

def test_validate_filter_accepts_valid_spec(data_bundle):
    spec = {
        "filters": [
            {"column": "Kabupaten", "op": "==", "value": "Konawe Utara"},
            {"column": "Bijih Terbukti (Ton)", "op": ">", "value": 5_000_000},
            {"column": "jarak_smelter", "op": "<", "value": 30},
        ],
        "sort_by": "Bijih Terbukti (Ton)",
        "ascending": False,
        "limit": 10,
        "explanation": "ok",
    }
    clean = llm.validate_filter_spec(spec)
    assert clean["limit"] == 10
    assert len(clean["filters"]) == 3


def test_validate_filter_rejects_bad_column():
    with pytest.raises(llm.FilterValidationError):
        llm.validate_filter_spec({"filters": [{"column": "__class__", "op": "==", "value": "x"}], "sort_by": None, "ascending": True, "limit": 10, "explanation": ""})


def test_validate_filter_rejects_bad_operator():
    with pytest.raises(llm.FilterValidationError):
        llm.validate_filter_spec({"filters": [{"column": "Kabupaten", "op": "DROP", "value": "x"}], "sort_by": None, "ascending": True, "limit": 10, "explanation": ""})


def test_validate_filter_rejects_bad_type():
    with pytest.raises(llm.FilterValidationError):
        llm.validate_filter_spec({"filters": [{"column": "Bijih Terbukti (Ton)", "op": ">", "value": "lima juta"}], "sort_by": None, "ascending": True, "limit": 10, "explanation": ""})


def test_validate_filter_rejects_injection_value():
    with pytest.raises(llm.FilterValidationError):
        llm.validate_filter_spec({"filters": [{"column": "Kabupaten", "op": "==", "value": "__import__('os').system('id')"}], "sort_by": None, "ascending": True, "limit": 10, "explanation": ""})
    # string injection payload should be rejected as unknown column, not executed
    with pytest.raises(llm.FilterValidationError):
        llm.validate_filter_spec({"filters": [{"column": "Nama objek; drop table", "op": "==", "value": "x"}], "sort_by": None, "ascending": True, "limit": 10, "explanation": ""})


def test_validate_filter_rejects_bad_json_shape():
    with pytest.raises(llm.FilterValidationError):
        llm.validate_filter_spec(["not", "a", "dict"])


def test_apply_filters_million_ton_conversion(data_bundle):
    d = data_bundle["d"]
    spec = llm.validate_filter_spec({
        "filters": [{"column": "Bijih Terbukti (Ton)", "op": ">", "value": 5_000_000}],
        "sort_by": None, "ascending": True, "limit": 500, "explanation": "x",
    })
    out, details = llm.apply_filters(d, spec)
    # manual
    expected = d[d["Bijih Terbukti (Ton)"] > 5_000_000]
    assert len(out) == len(expected)
    assert (out["Bijih Terbukti (Ton)"] > 5_000_000).all()


def test_apply_filters_contains_case_insensitive(data_bundle):
    d = data_bundle["d"]
    spec = llm.validate_filter_spec({
        "filters": [{"column": "Kabupaten", "op": "contains", "value": "konawe"}],
        "sort_by": None, "ascending": True, "limit": 500, "explanation": "x",
    })
    out, _ = llm.apply_filters(d, spec)
    assert len(out) > 0
    assert out["Kabupaten"].str.lower().str.contains("konawe").all()


# ---------------- context builder ----------------

def test_build_cluster_context_contains_all_clusters_and_medians(data_bundle):
    b = data_bundle
    ctx = llm.build_cluster_context(b["raw"], b["cat"], b["d"], b["names"], 4, 0.78, False, b["cost"], None)
    for name in b["names"].values():
        assert name in ctx
    # check a median is traceable
    cname = list(b["names"].values())[0]
    sub = b["raw"].loc[b["d"]["klaster"] == cname]
    med_bijih = float(sub["bijih"].median())
    # formatted number should appear
    # allow either rounded representation
    found = False
    for nd in (2, 1, 0):
        s = f"{med_bijih:.{nd}f}".rstrip("0").rstrip(".")
        if f"bijih={s} juta ton" in ctx:
            found = True
            break
    assert found, f"median bijih {med_bijih} not found in context"


def test_build_cluster_context_mentions_limitations(data_bundle):
    b = data_bundle
    ctx = llm.build_cluster_context(b["raw"], b["cat"], b["d"], b["names"], 4, 0.78, False, b["cost"], None)
    assert "belum tercatat" in ctx
    assert "haversine" in ctx.lower()
    assert "Gower" in ctx


# ---------------- number checker ----------------

def test_check_numbers_flags_hallucinated_number():
    ctx = "Klaster A n=10. median bijih=5.5 juta ton. jarak_pelabuhan=12.3 km."
    out = "Klaster A memiliki 10 tambang dengan bijih 5.5 juta ton dan jarak 999 km."
    missing = llm.check_numbers(out, ctx)
    assert "999" in missing


def test_check_numbers_allows_reasonable_rounding():
    ctx = "median bijih=5.52 juta ton. jarak_pelabuhan=12.34 km. n=10."
    out = "Median bijih 5.5 juta ton dan jarak pelabuhan 12.3 km (n=10)."
    missing = llm.check_numbers(out, ctx)
    assert missing == []


def test_check_numbers_ignores_small_ordinals():
    ctx = "Ada 3 klaster."
    out = "1. Pertama 2. Kedua 3. Ketiga"
    missing = llm.check_numbers(out, ctx)
    # 1,2,3 should be ignored
    assert missing == []


# ---------------- generate() graceful errors ----------------

def test_generate_no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(llm, "_get_secret", lambda name: None)
    msg = llm.generate("sys", "user")
    assert "tidak aktif" in msg.lower() or "api" in msg.lower()


def test_generate_handles_rate_limit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    class RateLimitError(Exception):
        status_code = 429

    class FakeMessages:
        def create(self, **kwargs):
            raise RateLimitError("rate limit")

    class FakeClient:
        def __init__(self, **kwargs):
            self.messages = FakeMessages()

    fake_anthropic = type("M", (), {"Anthropic": FakeClient})
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)
    try:
        import streamlit as st
        st.session_state["_llm_cache"] = {}
    except Exception:
        pass
    msg = llm.generate("sys", "user rate test " + os.urandom(4).hex())
    assert "rate" in msg.lower() or "batas" in msg.lower()


def test_generate_handles_timeout(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    class TimeoutErr(Exception):
        pass

    class FakeMessages:
        def create(self, **kwargs):
            raise TimeoutErr("request timed out")

    class FakeClient:
        def __init__(self, **kwargs):
            self.messages = FakeMessages()

    fake_anthropic = type("M", (), {"Anthropic": FakeClient})
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)
    msg = llm.generate("sys", "user timeout test " + os.urandom(4).hex())
    assert "waktu" in msg.lower() or "timeout" in msg.lower()


def test_generate_gemini_path(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    class FakeResp:
        text = "ok dari gemini"

    class FakeModels:
        def generate_content(self, **kwargs):
            return FakeResp()

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = FakeModels()

    fake_types = type("T", (), {"GenerateContentConfig": lambda **k: k})
    fake_genai = type("G", (), {"Client": FakeClient, "types": fake_types})
    # module google.genai
    import types as pytypes
    google_mod = pytypes.ModuleType("google")
    google_genai_mod = pytypes.ModuleType("google.genai")
    google_genai_mod.Client = FakeClient
    google_genai_types_mod = pytypes.ModuleType("google.genai.types")
    google_genai_types_mod.GenerateContentConfig = lambda **k: k
    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", google_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", google_genai_types_mod)
    try:
        import streamlit as st
        st.session_state["_llm_cache"] = {}
    except Exception:
        pass
    msg = llm.generate("sys", "user gemini test " + os.urandom(4).hex())
    assert "ok dari gemini" in msg
