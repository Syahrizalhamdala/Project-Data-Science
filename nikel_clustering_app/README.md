# Klasterisasi Tambang Nikel Sulawesi–Maluku (K-Prototypes)

Aplikasi Streamlit untuk klasterisasi lokasi tambang nikel berdasarkan potensi sumber daya dan aksesibilitas infrastruktur (Sulawesi & Maluku) menggunakan K-Prototypes.

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
python prepare_data.py        # opsional: data/ sudah disertakan
python precompute_eval.py     # opsional: data/eval_k.csv sudah disertakan
streamlit run app.py
```

## Struktur
- `core.py` – fitur, jarak Gower, K-Prototypes, K-Means pembanding (tanpa Streamlit)
- `app.py` – antarmuka Streamlit
- `llm.py` – lapisan interpretasi LLM (Anthropic); LLM hanya menjelaskan angka dari Python
- `raw/` – file mentah; `data/` – hasil pembersihan
- `tests/` – pytest (LLM di-mock, tanpa panggilan API sungguhan)

## Halaman / fitur
8 halaman asli (perilaku tidak berubah): Beranda, Data & Preprocessing, Eksplorasi Data (EDA), Pemilihan k & Perbandingan Metode, Peta Hasil Klaster, Profil Klaster, Cek Tambang, Catatan & Keterbatasan.

Fitur AI (opsional, butuh API key):
- **Narasi Klaster (AI)**: narasi terstruktur + usulan nama klaster (usulan saja, tidak mengubah nama heuristik).
- **Tanya Data (AI)**: pertanyaan bahasa natural -> filter JSON tervalidasi (whitelist kolom/operator/tipe, tanpa `eval/exec/df.query` string LLM) -> tabel + peta.
- **Penjelas metodologi (di halaman Pemilihan k & Perbandingan Metode)**: penjelasan sederhana / mode laporan, jujur bila K-Means one-hot setara/lebih baik.
- **Draf Laporan (AI)**: draf Markdown per bagian (Data & Preprocessing, Metodologi, Hasil, Pembahasan, Keterbatasan & Saran).
- **Ringkasan AI per tambang (di halaman Cek Tambang)**: ringkasan ~150 kata vs median klaster.

Guardrail: konteks hanya angka agregat/tambang terpilih, cek angka output vs konteks, label "Dihasilkan AI — verifikasi...", tombol unduh .md, tanpa API key aplikasi tetap jalan normal (hanya info cara aktifkan).

## Mengaktifkan LLM (opsional)
1. Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`.
2. Isi `ANTHROPIC_API_KEY`. Opsional: set `LLM_MODEL` untuk mengganti model (default Gemini: `gemini-2.0-flash`; bisa juga `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`).
3. Atau set environment variable `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `LLM_PROVIDER` / `LLM_MODEL`.

`.streamlit/secrets.toml` sudah di-ignore oleh git. Jangan simpan key di kode.

## Menjalankan tes
```bash
python3 -m pytest -q
```
Tes memakai mock untuk LLM (tidak memanggil API sungguhan) dan mencakup validator filter, pembuat konteks, cek angka, perilaku error `generate()`, serta smoke test AppTest semua halaman (dengan/tanpa API key, `only_reserve` False/True).

## Tampilan (UI)
- `ui.py` – palet klaster (colorblind-safe), warna fasilitas, template Plotly, CSS, helper KPI/badge.
- `.streamlit/config.toml` – tema default (dark). Ganti `base = "light"` untuk mode terang; palet klaster/fasilitas dikontrol di `ui.py` (`CLUSTER_COLORS`, `FACILITY_COLORS`).
- Peta: pilihan basemap (Gelap/Terang/Jalan/Satelit Esri), titik tanpa cadangan ditandai lingkaran kosong, halaman Cek Tambang menampilkan garis ke pelabuhan/smelter terdekat.

## Tes
- `tests/test_ui_regression.py` – baseline angka kunci (jumlah klaster, cost, silhouette, median bijih) + smoke AppTest 8 halaman (only_reserve False/True).
