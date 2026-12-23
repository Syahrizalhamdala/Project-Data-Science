"""Lapisan interpretasi LLM (Anthropic). LLM hanya menjelaskan angka yang sudah dihitung Python."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any

import numpy as np
import pandas as pd

# Model default mudah diganti; jangan hardcode di tempat lain.
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_TOKENS = 1200


def _get_secret(name: str) -> str | None:
    """Ambil dari st.secrets lalu env. Mengembalikan None bila tidak ada."""
    try:
        import streamlit as st  # noqa: WPS433 - hanya untuk secrets

        val = st.secrets.get(name)
        if val:
            return str(val)
    except Exception:
        pass
    val = os.environ.get(name)
    return str(val) if val else None


def get_provider() -> str:
    """Provider LLM: 'gemini' (default) atau 'anthropic'."""
    p = (_get_secret("LLM_PROVIDER") or "").strip().lower()
    if p in {"gemini", "anthropic"}:
        return p
    # auto-detect dari key yang tersedia
    if _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY"):
        return "gemini"
    if _get_secret("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "gemini"


def get_api_key() -> str | None:
    provider = get_provider()
    if provider == "gemini":
        return _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY")
    return _get_secret("ANTHROPIC_API_KEY")


def get_model_name() -> str:
    name = _get_secret("LLM_MODEL")
    if name:
        return name
    if get_provider() == "anthropic":
        return "claude-3-5-haiku-latest"
    return DEFAULT_LLM_MODEL


def llm_available() -> bool:
    return bool(get_api_key())


def how_to_enable_message() -> str:
    return (
        "Fitur AI belum aktif. Cara mengaktifkan: "
        "(1) salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, "
        "lalu isi `GEMINI_API_KEY` (atau `ANTHROPIC_API_KEY`); atau (2) set environment variable "
        "`GEMINI_API_KEY` / `ANTHROPIC_API_KEY`. "
        "Opsional: set `LLM_PROVIDER` (`gemini`/`anthropic`) dan `LLM_MODEL` untuk mengganti model "
        f"(default Gemini: `{DEFAULT_LLM_MODEL}`)."
    )


SYSTEM_PROMPT_BASE = """Anda adalah asisten penulisan akademik untuk analisis klasterisasi tambang nikel.
ATURAN WAJIB:
- Hanya gunakan angka yang tertulis di KONTEKS. Bila informasi tidak ada, tulis "tidak tersedia".
- Jangan mengarang nama tempat, perusahaan, sumber, atau angka.
- Gunakan bahasa Indonesia akademik yang ringkas.
- Bedakan fakta data vs interpretasi/hipotesis. Untuk interpretasi/hipotesis tulis kata "diduga" atau "kemungkinan".
- Sebutkan keterbatasan relevan bila berkaitan: tambang tanpa data cadangan kemungkinan "belum tercatat" bukan "tidak ada bijih"; jarak jalan sebagian diimputasi (median provinsi); data feri OSM mungkin tidak lengkap; jarak adalah garis lurus (haversine) atau nilai kolom asli dataset, bukan jarak tempuh; silhouette dihitung dengan jarak Gower.
- Jangan menyimpulkan sebab-akibat yang tidak didukung data. Jangan mengklaim hasil klaster sebagai kebenaran lapangan."""


def _cache_get(key: str):
    try:
        import streamlit as st

        return st.session_state.get("_llm_cache", {}).get(key)
    except Exception:
        return None


def _cache_set(key: str, value: str) -> None:
    try:
        import streamlit as st

        cache = st.session_state.setdefault("_llm_cache", {})
        cache[key] = value
    except Exception:
        pass


def _cache_key(system: str, user: str, model: str) -> str:
    raw = json.dumps({"s": system, "u": user, "m": model}, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _friendly_error(exc: Exception, provider: str) -> tuple[str, bool]:
    name = exc.__class__.__name__.lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    msg = str(exc).lower()
    is_rate = status == 429 or "rate" in name or "rate limit" in msg or "resource_exhausted" in msg
    is_timeout = "timeout" in name or "timed out" in msg or "deadline" in msg
    if is_timeout:
        return "[AI] Permintaan ke layanan AI melewati batas waktu. Coba lagi beberapa saat.", False
    if is_rate:
        return "[AI] Layanan AI sedang membatasi permintaan (rate limit). Coba lagi beberapa saat.", True
    if status in (401, 403) or "api key" in msg or "permission" in msg or "unauth" in msg or "invalid argument" in msg and "key" in msg:
        key_name = "GEMINI_API_KEY" if provider == "gemini" else "ANTHROPIC_API_KEY"
        return f"[AI] Kunci API tidak valid atau tidak memiliki akses. Periksa {key_name}.", False
    return f"[AI] Gagal memanggil layanan AI ({exc.__class__.__name__}). Coba lagi nanti.", False


def _generate_anthropic(api_key: str, model: str, system: str, user: str, max_tokens: int, temperature: float) -> str:
    try:
        import anthropic  # type: ignore
    except Exception:
        return "[AI tidak aktif] Paket `anthropic` belum terpasang. Jalankan: pip install anthropic"
    client = anthropic.Anthropic(api_key=api_key, timeout=30.0, max_retries=0)
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text").strip()


def _generate_gemini(api_key: str, model: str, system: str, user: str, max_tokens: int, temperature: float) -> str:
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except Exception:
        try:
            import google.generativeai as genai_old  # type: ignore
        except Exception:
            return "[AI tidak aktif] Paket Gemini belum terpasang. Jalankan: pip install google-genai"
        genai_old.configure(api_key=api_key)
        gmodel = genai_old.GenerativeModel(model_name=model, system_instruction=system)
        resp = gmodel.generate_content(
            user,
            generation_config={"max_output_tokens": max_tokens, "temperature": temperature},
        )
        return (getattr(resp, "text", "") or "").strip()

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=max_tokens,
        temperature=temperature,
    )
    resp = client.models.generate_content(model=model, contents=user, config=config)
    return (getattr(resp, "text", "") or "").strip()


def generate(system: str, user: str, max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.2) -> str:
    """Panggil LLM (Gemini default / Anthropic opsional). Mengembalikan teks atau pesan error ramah."""
    api_key = get_api_key()
    if not api_key:
        return "[AI tidak aktif] " + how_to_enable_message()

    provider = get_provider()
    model = get_model_name()
    key = _cache_key(system, user, f"{provider}:{model}")
    cached = _cache_get(key)
    if cached is not None:
        return cached

    last_err = None
    for attempt in range(3):
        try:
            if provider == "anthropic":
                text = _generate_anthropic(api_key, model, system, user, max_tokens, temperature)
            else:
                text = _generate_gemini(api_key, model, system, user, max_tokens, temperature)
            if isinstance(text, str) and text.startswith("[AI tidak aktif] Paket"):
                return text
            if not text:
                return "[AI] Respons kosong dari model. Coba lagi."
            _cache_set(key, text)
            return text
        except Exception as e:  # noqa: BLE001
            last_err = e
            friendly, retry = _friendly_error(e, provider)
            if retry and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return friendly
    return f"[AI] Gagal memanggil layanan AI. Coba lagi nanti. ({last_err.__class__.__name__ if last_err else 'error'})"


# --------------------------- context builders (pure) ---------------------------

def _fmt_num(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "tidak tersedia"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if abs(v - round(v)) < 1e-9 and abs(v) >= 100:
            return str(int(round(v)))
        return f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return str(v)


def build_cluster_context(raw, cat, d, names, k, gamma, only_reserve, cost, eval_row=None) -> str:
    """Bangun konteks teks dari data yang sudah dihitung (tanpa LLM)."""
    lines = []
    lines.append("KONTEKS ANALISIS KLASTER TAMBANG NIKEL (SULAWESI & MALUKU)")
    lines.append(f"Parameter model: metode=K-Prototypes (kmodes, init Cao), k={k}, gamma={gamma}, n_init=sesuai pengaturan, seed=sesuai pengaturan.")
    lines.append(f"Cakupan data: {len(d)} tambang. Hanya tambang ber-data-cadangan: {'ya' if only_reserve else 'tidak'}.")
    lines.append(f"Fitur numerik (log1p+z-score untuk model; satuan asli di bawah): bijih (juta ton), luas (ha), jarak pelabuhan (km), jarak jalan (km), jarak smelter (km), jarak terminal feri (km).")
    lines.append("Fitur kategorikal: status, izin, provinsi" + ("" if only_reserve else ", data_cadangan") + ".")
    lines.append(f"Biaya (cost) K-Prototypes: {_fmt_num(cost, 2)}.")
    if eval_row is not None and not getattr(eval_row, "empty", True):
        r = eval_row.iloc[0].to_dict() if hasattr(eval_row, "iloc") else dict(eval_row)
        parts = []
        for key in ["sil_kproto", "sil_kmeans_num", "sil_kmeans_onehot", "stab_kproto", "ari_kproto_vs_kmeans_num", "ari_kproto_vs_provinsi"]:
            if key in r and pd.notna(r[key]):
                parts.append(f"{key}={_fmt_num(float(r[key]), 4)}")
        if parts:
            lines.append("Metrik evaluasi (k terpilih): " + ", ".join(parts) + ".")
    lines.append("")
    lines.append("PROFIL PER KLASTER (median fitur numerik satuan asli; persentase kategorikal):")
    # urut berdasarkan urutan names
    order = [names[i] for i in sorted(names.keys())]
    for cname in order:
        mask = d["klaster"] == cname
        sub_raw = raw.loc[mask]
        sub_cat = cat.loc[mask]
        n = int(mask.sum())
        if n == 0:
            continue
        lines.append(f"- {cname} (n={n}, {n/len(d)*100:.1f}%):")
        meds = {col: float(sub_raw[col].median()) for col in raw.columns}
        lines.append(
            "  median: " + ", ".join([
                f"bijih={_fmt_num(meds['bijih'])} juta ton",
                f"luas={_fmt_num(meds['luas'])} ha",
                f"jarak_pelabuhan={_fmt_num(meds['pelabuhan'])} km",
                f"jarak_jalan={_fmt_num(meds['jalan'])} km",
                f"jarak_smelter={_fmt_num(meds['smelter'])} km",
                f"jarak_feri={_fmt_num(meds['feri'])} km",
            ])
        )
        for ccol in sub_cat.columns:
            vc = sub_cat[ccol].value_counts(normalize=True) * 100
            parts = [f"{idx}={_fmt_num(float(val), 1)}%" for idx, val in vc.items()]
            lines.append(f"  {ccol}: " + ", ".join(parts))
    lines.append("")
    lines.append("CATATAN DATA: tambang tanpa data cadangan kemungkinan 'belum tercatat' bukan 'tidak ada bijih'; jarak jalan sebagian diimputasi (median provinsi); data feri OSM mungkin tidak lengkap; jarak = garis lurus (haversine) atau kolom asli dataset, bukan jarak tempuh; silhouette dihitung dengan jarak Gower.")
    return "\n".join(lines)


def build_eval_context(eval_df: pd.DataFrame, k_terpilih: int, only_reserve: bool, gamma: float) -> str:
    lines = []
    lines.append("KONTEKS EVALUASI PEMILIHAN k & PERBANDINGAN METODE")
    lines.append(f"Konfigurasi: k terpilih={k_terpilih}, hanya_tambang_bercadangan={'ya' if only_reserve else 'tidak'}, gamma={gamma}.")
    lines.append("Metrik: cost (biaya K-Prototypes, lebih kecil lebih baik), sil_* = silhouette berbasis jarak Gower (lebih besar lebih baik), stab_* = ARI rata-rata antar 3 seed (stabilitas, mendekati 1 stabil), ari_kproto_vs_kmeans_num = kesamaan hasil K-Prototypes vs K-Means numerik, ari_kproto_vs_provinsi = kesamaan klaster dengan label provinsi.")
    lines.append("")
    lines.append("TABEL EVALUASI (per k):")
    cols = ["k", "cost", "sil_kproto", "sil_kmeans_num", "sil_kmeans_onehot", "stab_kproto", "stab_kmeans_num", "stab_kmeans_onehot", "ari_kproto_vs_kmeans_num", "ari_kproto_vs_provinsi"]
    use = [c for c in cols if c in eval_df.columns]
    for _, row in eval_df[use].iterrows():
        parts = []
        for c in use:
            v = row[c]
            if c == "k":
                parts.append(f"k={int(v)}")
            else:
                parts.append(f"{c}={_fmt_num(float(v), 4)}")
        lines.append("- " + ", ".join(parts))
    lines.append("")
    lines.append("CATATAN: silhouette dihitung dengan jarak Gower (ruang gabungan numerik+kategorikal). k=2 sering memisahkan tambang ber-data-cadangan vs tidak. ARI terhadap provinsi rendah berarti klaster bukan sekadar pembagian provinsi.")
    return "\n".join(lines)


def build_mine_context(row: pd.Series, cluster_median: pd.Series, cluster_name: str, nearest_port: str, nearest_smelter: str) -> str:
    def gv(r, key, default="tidak tersedia"):
        v = r.get(key, default)
        if pd.isna(v):
            return default
        return v

    bijih_ton = float(gv(row, "Bijih Terbukti (Ton)", 0) or 0)
    bijih_jt = bijih_ton / 1e6
    med_bijih_jt = float(cluster_median.get("bijih", np.nan))
    lines = []
    lines.append("KONTEKS SATU TAMBANG (bandingkan dengan median klasternya)")
    lines.append(f"Nama: {gv(row, 'Nama objek')}. Lokasi: {gv(row, 'Kecamatan')}, {gv(row, 'Kabupaten')}, {gv(row, 'Provinsi')}.")
    lines.append(f"Klaster: {cluster_name}. Status: {gv(row, 'Status')}. Izin: {gv(row, 'Jenis Izin')}.")
    lines.append(f"Bijih terbukti: {_fmt_num(bijih_jt)} juta ton (median klaster {_fmt_num(med_bijih_jt)} juta ton).")
    lines.append(f"Luas wilayah: {_fmt_num(float(gv(row, 'Luas Wilayah', 0)))} ha (median klaster {_fmt_num(float(cluster_median.get('luas', np.nan)))} ha).")
    lines.append(f"Jarak pelabuhan: {_fmt_num(float(gv(row, 'jarak_pelabuhan', 0)))} km (median klaster {_fmt_num(float(cluster_median.get('pelabuhan', np.nan)))} km). Pelabuhan terdekat (daftar): {nearest_port}.")
    lines.append(f"Jarak jalan: {_fmt_num(float(gv(row, 'jarak_jalan', 0)))} km (median klaster {_fmt_num(float(cluster_median.get('jalan', np.nan)))} km). Diimputasi median provinsi: {'ya' if bool(gv(row, 'jarak_jalan_imputed', False)) else 'tidak'}.")
    lines.append(f"Jarak smelter: {_fmt_num(float(gv(row, 'jarak_smelter', 0)))} km (median klaster {_fmt_num(float(cluster_median.get('smelter', np.nan)))} km). Smelter terdekat (daftar): {nearest_smelter}.")
    lines.append(f"Jarak terminal feri: {_fmt_num(float(gv(row, 'jarak_feri', 0)))} km (median klaster {_fmt_num(float(cluster_median.get('feri', np.nan)))} km).")
    lines.append(f"Data cadangan: {gv(row, 'data_cadangan', 'tidak tersedia')}.")
    lines.append("CATATAN: jarak = garis lurus (haversine) atau kolom asli dataset, bukan jarak tempuh; jarak jalan sebagian diimputasi (median provinsi); data feri OSM mungkin tidak lengkap; tanpa data cadangan berarti kemungkinan belum tercatat, bukan tidak ada bijih.")
    return "\n".join(lines)

# --------------------------- number checker ---------------------------

def _extract_numbers(text: str) -> list[float]:
    # tangkap angka desimal (titik/koma) termasuk negatif; hindari bagian dari kata
    tokens = re.findall(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)?", text)
    out = []
    for t in tokens:
        # normalisasi: koma desimal -> titik, tapi jaga ribuan sederhana (1.234.567)
        if t.count(",") == 1 and t.count(".") == 0:
            t = t.replace(",", ".")
        elif t.count(".") > 1 and "," not in t:
            t = t.replace(".", "")  # ribuan
        elif t.count(",") > 1 and "." not in t:
            t = t.replace(",", "")
        elif "," in t and "." in t:
            # asumsi format 1.234,56
            t = t.replace(".", "").replace(",", ".")
        try:
            out.append(float(t))
        except ValueError:
            pass
    return out


def _is_small_ordinalish(n: float) -> bool:
    # abaikan nomor urut kecil / k / hitungan langkah umum
    an = abs(n)
    return an.is_integer() and 0 <= an <= 20


def check_numbers(output_text: str, context_text: str) -> list[str]:
    """Kembalikan angka pada output yang TIDAK muncul di konteks (toleransi pembulatan)."""
    ctx_nums = _extract_numbers(context_text)
    ctx_set = set()
    for n in ctx_nums:
        # simpan beberapa representasi
        for nd in (0, 1, 2, 3, 4):
            ctx_set.add(round(n, nd))
        ctx_set.add(float(int(round(n))))

    missing = []
    seen = set()
    for tok in re.findall(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)?", output_text):
        norm = tok.replace(",", ".") if (tok.count(",") == 1 and tok.count(".") == 0) else tok
        if norm.count(".") > 1 and "," not in norm:
            norm_clean = norm.replace(".", "")
        elif "," in norm and "." in norm:
            norm_clean = norm.replace(".", "").replace(",", ".")
        else:
            norm_clean = norm.replace(",", "")
        try:
            n = float(norm_clean)
        except ValueError:
            continue
        if _is_small_ordinalish(n):
            continue
        # angka tahun 1900-2100 cenderung bukan hasil hitung; abaikan jika bukan di konteks tapi juga bukan metrik
        # (tetap ditandai hanya jika jelas bukan tahun? lebih konservatif: abaikan tahun 2000-2035)
        if n.is_integer() and 2000 <= int(n) <= 2035:
            continue
        ok = False
        for nd in (0, 1, 2, 3, 4):
            if round(n, nd) in ctx_set:
                ok = True
                break
        if not ok:
            # toleransi pembulatan 1% untuk angka >= 10
            for c in ctx_nums:
                if c == 0:
                    continue
                if abs(n - c) / max(abs(c), 1e-9) <= 0.01:
                    ok = True
                    break
        if not ok and tok not in seen:
            seen.add(tok)
            missing.append(tok)
    return missing


# --------------------------- UI helper ---------------------------

def render_ai_output(text: str, context: str, filename: str, key_prefix: str = "ai") -> None:
    """Render output AI + label + cek angka + konteks + unduh."""
    import streamlit as st

    st.caption("Dihasilkan AI — verifikasi terhadap tabel profil klaster.")
    missing = check_numbers(text, context)
    if missing:
        st.warning(
            "Angka berikut tidak ditemukan di konteks, periksa manual: " + ", ".join(missing)
        )
    st.markdown(text)
    with st.expander("Konteks yang dikirim ke AI"):
        st.text(context)
    st.download_button(
        "Unduh (.md)",
        data=text.encode("utf-8"),
        file_name=filename,
        mime="text/markdown",
        key=f"dl_{key_prefix}_{filename}",
    )

# --------------------------- filter validation (Tanya Data) ---------------------------

# Whitelist kolom yang boleh difilter + tipe + metadata untuk prompt
FILTER_COLUMNS: dict[str, dict[str, Any]] = {
    "Nama objek": {"type": "text", "label": "Nama objek tambang"},
    "Kabupaten": {"type": "text", "label": "Kabupaten"},
    "Kecamatan": {"type": "text", "label": "Kecamatan"},
    "Provinsi": {"type": "text", "label": "Provinsi"},
    "Provinsi_grup": {"type": "text", "label": "Provinsi (grup)"},
    "Status": {"type": "text", "label": "Status penyelidikan"},
    "Jenis Izin": {"type": "text", "label": "Jenis izin"},
    "data_cadangan": {"type": "text", "label": "Data cadangan (Ada/Tidak ada)"},
    "klaster": {"type": "text", "label": "Nama klaster (hasil model saat ini)"},
    "Bijih Terbukti (Ton)": {"type": "number", "label": "Bijih terbukti (ton)"},
    "Luas Wilayah": {"type": "number", "label": "Luas wilayah (ha)"},
    "jarak_pelabuhan": {"type": "number", "label": "Jarak ke pelabuhan (km)"},
    "jarak_jalan": {"type": "number", "label": "Jarak ke jalan (km)"},
    "jarak_smelter": {"type": "number", "label": "Jarak ke smelter (km)"},
    "jarak_feri": {"type": "number", "label": "Jarak ke terminal feri (km)"},
    "jarak_jalan_imputed": {"type": "bool", "label": "Jarak jalan diimputasi (True/False)"},
}
ALLOWED_OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "contains"}
MAX_FILTER_LIMIT = 500


def build_filter_schema(d: pd.DataFrame) -> str:
    """Deskripsi kolom yang diizinkan untuk LLM (termasuk contoh nilai)."""
    lines = ["KOLOM YANG DIIZINKAN UNTUK FILTER:"]
    for col, meta in FILTER_COLUMNS.items():
        if col not in d.columns:
            continue
        line = f"- {col} (tipe: {meta['type']}, arti: {meta['label']})"
        if meta["type"] == "text":
            vals = [str(v) for v in pd.Series(d[col].dropna().unique()).head(12).tolist()]
            if vals:
                line += f"; contoh nilai: {vals}"
        elif meta["type"] == "number":
            s = pd.to_numeric(d[col], errors="coerce")
            line += f"; rentang data: min={_fmt_num(float(s.min()))}, max={_fmt_num(float(s.max()))}"
        elif meta["type"] == "bool":
            line += "; nilai: true/false"
        lines.append(line)
    lines.append("")
    lines.append("CATATAN SATUAN UNTUK PENGGUNA: bijih ditampilkan sebagai juta ton, jarak sebagai km.")
    lines.append("PENTING KONVERSI: kolom 'Bijih Terbukti (Ton)' ada dalam TON. Jika pengguna menyebut 'X juta ton', konversi ke ton: X * 1000000.")
    return "\n".join(lines)


class FilterValidationError(ValueError):
    pass


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def validate_filter_spec(spec: Any) -> dict:
    """Validasi ketat spesifikasi filter JSON dari LLM. Mengembalikan spec bersih."""
    if not isinstance(spec, dict):
        raise FilterValidationError("Respons AI bukan objek JSON.")
    allowed_keys = {"filters", "sort_by", "ascending", "limit", "explanation"}
    extra = set(spec.keys()) - allowed_keys
    if extra:
        raise FilterValidationError(f"Kunci JSON tidak diizinkan: {sorted(extra)}")
    filters = spec.get("filters", [])
    if not isinstance(filters, list):
        raise FilterValidationError("'filters' harus berupa list.")
    clean_filters = []
    for i, f in enumerate(filters):
        if not isinstance(f, dict):
            raise FilterValidationError(f"Filter #{i+1} bukan objek.")
        if set(f.keys()) - {"column", "op", "value"}:
            raise FilterValidationError(f"Filter #{i+1} memiliki kunci tidak diizinkan.")
        col = f.get("column")
        op = f.get("op")
        val = f.get("value")
        if col not in FILTER_COLUMNS:
            raise FilterValidationError(f"Kolom tidak diizinkan: {col!r}")
        if op not in ALLOWED_OPS:
            raise FilterValidationError(f"Operator tidak diizinkan: {op!r}")
        meta = FILTER_COLUMNS[col]
        if op == "in":
            if not isinstance(val, list) or len(val) == 0 or len(val) > 100:
                raise FilterValidationError("Operator 'in' membutuhkan list nilai (1-100 item).")
            for item in val:
                _validate_value_type(meta["type"], item, col)
        elif op == "contains":
            if meta["type"] != "text" or not isinstance(val, str) or not val.strip():
                raise FilterValidationError("Operator 'contains' hanya untuk kolom teks dengan nilai string non-kosong.")
            if len(val) > 100:
                raise FilterValidationError("Nilai contains terlalu panjang.")
        else:
            _validate_value_type(meta["type"], val, col)
            if meta["type"] == "text" and not isinstance(val, str):
                raise FilterValidationError(f"Nilai untuk kolom teks harus string: {col}")
            if meta["type"] == "bool" and not isinstance(val, bool):
                raise FilterValidationError(f"Nilai untuk kolom boolean harus true/false: {col}")
            if meta["type"] == "number" and not _is_number(val):
                raise FilterValidationError(f"Nilai untuk kolom angka harus number: {col}")
        clean_filters.append({"column": col, "op": op, "value": val})

    sort_by = spec.get("sort_by", None)
    if sort_by is not None and sort_by not in FILTER_COLUMNS:
        raise FilterValidationError(f"sort_by tidak diizinkan: {sort_by!r}")
    ascending = spec.get("ascending", True)
    if not isinstance(ascending, bool):
        raise FilterValidationError("'ascending' harus boolean.")
    limit = spec.get("limit", 50)
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise FilterValidationError("'limit' harus integer.")
    limit = max(1, min(limit, MAX_FILTER_LIMIT))
    explanation = spec.get("explanation", "")
    if not isinstance(explanation, str):
        explanation = str(explanation)
    explanation = explanation[:500]
    return {"filters": clean_filters, "sort_by": sort_by, "ascending": ascending, "limit": limit, "explanation": explanation}


_SUSPICIOUS = re.compile(r"(__|import|eval|exec|os\.system|subprocess|;|--|/\*|\*/|drop\s+table|select\s+|insert\s+|update\s+|delete\s+)", re.IGNORECASE)


def _validate_value_type(col_type: str, val: Any, col: str) -> None:
    if col_type == "number":
        if not _is_number(val):
            raise FilterValidationError(f"Nilai kolom angka '{col}' harus number.")
        if abs(float(val)) > 1e15:
            raise FilterValidationError(f"Nilai angka terlalu besar untuk '{col}'.")
    elif col_type == "text":
        if not isinstance(val, str):
            raise FilterValidationError(f"Nilai kolom teks '{col}' harus string.")
        if len(val) > 200:
            raise FilterValidationError(f"Nilai teks terlalu panjang untuk '{col}'.")
        if _SUSPICIOUS.search(val):
            raise FilterValidationError(f"Nilai teks mengandung pola tidak diizinkan untuk '{col}'.")
    elif col_type == "bool":
        if not isinstance(val, bool):
            raise FilterValidationError(f"Nilai kolom boolean '{col}' harus true/false.")


def apply_filters(df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Terapkan filter tervalidasi ke DataFrame. Mengembalikan (hasil, rincian per filter)."""
    mask = pd.Series(True, index=df.index)
    details = []
    for f in spec["filters"]:
        col, op, val = f["column"], f["op"], f["value"]
        s = df[col]
        if op == "==":
            m = s == val
        elif op == "!=":
            m = s != val
        elif op == ">":
            m = pd.to_numeric(s, errors="coerce") > float(val)
        elif op == ">=":
            m = pd.to_numeric(s, errors="coerce") >= float(val)
        elif op == "<":
            m = pd.to_numeric(s, errors="coerce") < float(val)
        elif op == "<=":
            m = pd.to_numeric(s, errors="coerce") <= float(val)
        elif op == "in":
            m = s.isin(val)
        elif op == "contains":
            m = s.astype(str).str.lower().str.contains(str(val).lower(), na=False, regex=False)
        else:
            raise FilterValidationError(f"Operator tidak didukung: {op}")
        before = int(mask.sum())
        mask = mask & m.fillna(False)
        after = int(mask.sum())
        details.append({"filter": f, "rows_before": before, "rows_after": after})
    out = df.loc[mask].copy()
    sort_by = spec.get("sort_by")
    if sort_by and sort_by in out.columns:
        out = out.sort_values(sort_by, ascending=spec.get("ascending", True))
    limit = spec.get("limit", 50)
    return out.head(limit), details
