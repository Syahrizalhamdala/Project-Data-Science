# Laporan Analisis Klasterisasi Tambang Nikel Sulawesi–Maluku Menggunakan Metode K-Prototypes

**Proyek:** Klasterisasi Tambang Nikel Sulawesi–Maluku (K-Prototypes)  
**Wilayah kajian:** Sulawesi dan Maluku  
**Sumber data:** Dataset tambang nikel Sulawesi–Maluku, data pelabuhan, data smelter, dan data terminal feri (OpenStreetMap)  
**Metode utama:** K-Prototypes  
**Aplikasi:** Dashboard Streamlit (`nikel_clustering_app`)

---

## Bab 1. Pendahuluan

### 1.1 Latar Belakang
Nikel merupakan komoditas mineral strategis di kawasan Sulawesi dan Maluku. Lokasi tambang nikel di wilayah ini memiliki karakteristik yang beragam, baik dari sisi potensi sumber daya (cadangan bijih dan luas wilayah) maupun aksesibilitas terhadap infrastruktur pendukung seperti pelabuhan, jalan, smelter, dan terminal feri. Keragaman tersebut menyulitkan pemangku kepentingan untuk melihat pola umum lokasi tambang secara cepat dan objektif.

Analisis klasterisasi dapat digunakan untuk mengelompokkan tambang berdasarkan kemiripan karakteristiknya. Hasil pengelompokan ini membantu merangkum profil lokasi tambang, mengidentifikasi kelompok tambang dengan cadangan besar namun akses terbatas, serta membedakan tambang yang sudah memiliki data cadangan dari yang belum tercatat. Karena data tambang mencakup variabel numerik dan kategorikal, metode yang digunakan perlu mampu menangani data campuran.

Proyek ini mengembangkan dashboard analitik berbasis Streamlit untuk melakukan pra-pemrosesan data, eksplorasi data, klasterisasi, evaluasi model, visualisasi peta, dan penyajian profil klaster tambang nikel Sulawesi–Maluku.

### 1.2 Rumusan Masalah
Rumusan masalah dalam proyek ini adalah:
1. Bagaimana menyiapkan data tambang nikel Sulawesi–Maluku beserta variabel aksesibilitas infrastrukturnya agar siap dianalisis?
2. Bagaimana mengelompokkan tambang nikel menggunakan metode K-Prototypes berdasarkan fitur numerik dan kategorikal?
3. Bagaimana hasil evaluasi dan profil klaster yang dihasilkan pada berbagai nilai `k` serta pada mode data yang berbeda?
4. Bagaimana menyajikan hasil klasterisasi dalam bentuk dashboard yang mudah dieksplorasi?

### 1.3 Tujuan
Tujuan proyek ini adalah:
1. Membersihkan dan menggabungkan data tambang, pelabuhan, smelter, dan terminal feri menjadi dataset analisis.
2. Membangun fitur numerik dan kategorikal yang relevan untuk klasterisasi tambang nikel.
3. Menerapkan metode K-Prototypes sebagai metode utama dan K-Means sebagai pembanding.
4. Mengevaluasi hasil klasterisasi menggunakan cost, silhouette berbasis jarak Gower, stabilitas ARI, dan perbandingan antar-metode.
5. Menyajikan hasil dalam dashboard interaktif yang menampilkan peta, profil klaster, dan detail per tambang.

### 1.4 Manfaat
Manfaat yang diharapkan dari proyek ini:
- **Manfaat analitis:** memberikan ringkasan pola tambang nikel berdasarkan potensi cadangan dan aksesibilitas.
- **Manfaat operasional:** memudahkan eksplorasi data lokasi tambang melalui peta dan tabel profil.
- **Manfaat metodologis:** menunjukkan penerapan K-Prototypes pada data campuran numerik–kategorikal.
- **Manfaat pengembangan:** menyediakan dasar untuk pengayaan data (misalnya jarak tempuh aktual, validasi cadangan, atau variabel ekonomi) pada analisis lanjutan.

### 1.5 Ruang Lingkup
Ruang lingkup proyek ini meliputi:
- Wilayah kajian mencakup Sulawesi dan Maluku.
- Data yang digunakan adalah dataset tambang nikel, pelabuhan, smelter, dan terminal feri yang tersedia pada folder proyek.
- Variabel aksesibilitas dihitung dari jarak garis lurus (haversine) atau kolom jarak pada dataset; bukan jarak tempuh jaringan jalan.
- Metode utama adalah K-Prototypes; pembanding menggunakan K-Means (numerik saja dan one-hot encoding).
- Hasil klaster bersifat eksploratif dan memerlukan validasi domain sebelum digunakan untuk pengambilan keputusan.

---

## Bab 2. Data dan Metodologi

### 2.1 Sumber Data
Data mentah disimpan pada `nikel_clustering_app/raw/` dan data hasil pembersihan pada `nikel_clustering_app/data/`.

| Dataset | Berkas | Isi | Jumlah |
|---|---|---|---:|
| Tambang | `data/tambang_clean.csv` | Data tambang nikel bersih | 264 baris |
| Pelabuhan | `data/pelabuhan.csv` | Pelabuhan/terminal lepas pantai | 59 baris |
| Smelter | `data/smelter.csv` | Lokasi smelter | 27 baris |
| Terminal feri | `data/feri.csv` | Terminal feri (OSM) | 96 baris |

Ringkasan data tambang:
- Total tambang: **264**.
- Tambang dengan data cadangan (`Bijih Terbukti (Ton) > 0`): **151** (57,2%).
- Tambang tanpa data cadangan tercatat: **113** (42,8%).
- Total bijih terbukti tercatat: **1.173,14 juta ton**.
- Median bijih (tambang ber-cadangan): **2,40 juta ton**.
- Provinsi: Sulawesi Tenggara 149, Sulawesi Tengah 61, Maluku Utara 43, Sulawesi Selatan 10, Maluku 1.
- Status: Operasi Produksi 232, Eksplorasi 29, Eksplorasi Rinci 3.
- Jenis izin: IUP 251, IUPK 13.

### 2.2 Pra-pemrosesan Data
Pra-pemrosesan dilakukan melalui `prepare_data.py`. Tahapan utama:

1. **Pembersihan nilai numerik**  
   Kolom numerik seperti `Luas Wilayah` dikonversi dari format teks/titik ribuan ke angka.

2. **Seleksi kolom cadangan**  
   Kolom `Logam Terbukti (Ton)` tidak digunakan karena ditemukan 71 baris dengan nilai logam lebih besar dari bijih, yang mengindikasikan ketidakjelasan format titik ribuan.

3. **Perhitungan jarak aksesibilitas**  
   Jarak dihitung menggunakan rumus haversine (garis lurus) ke fasilitas terdekat:
   - `jarak_pelabuhan`: jarak ke pelabuhan/terminal lepas pantai terdekat.
   - `jarak_smelter`: jarak ke smelter terdekat.
   - `jarak_feri`: jarak ke terminal feri terdekat.
   - `jarak_jalan`: jarak ke jalan (menggunakan kolom dataset).

4. **Penanganan nilai kosong**  
   - Jarak pelabuhan/smelter: jika kolom asli kosong, diisi hasil hitung haversine.
   - Jarak jalan: 29 baris kosong diimputasi dengan median per kelompok provinsi (`Provinsi_grup`) dan ditandai `jarak_jalan_imputed=True`.
   - Luas wilayah: 2 baris kosong diimputasi median dan ditandai `luas_imputed=True`.

5. **Penambahan fitur kategorikal turunan**  
   - `data_cadangan`: bernilai `Ada` jika bijih terbukti > 0, selain itu `Tidak ada`.
   - `Provinsi_grup`: Maluku dikelompokkan dengan Maluku Utara untuk stabilitas kelompok.

6. **Koreksi koordinat**  
   Koordinat pelabuhan LETI dikoreksi dari data asli (tetap perlu verifikasi ke sumber resmi).

### 2.3 Rekayasa Fitur
Fitur model dibangun oleh fungsi `build_features()` pada `core.py`.

| Jenis fitur | Kolom | Perlakuan |
|---|---|---|
| Numerik | `bijih` (juta ton) | `log1p` + z-score untuk model |
| Numerik | `luas` (ha) | `log1p` + z-score untuk model |
| Numerik | `pelabuhan` (km) | `log1p` + z-score untuk model |
| Numerik | `jalan` (km) | `log1p` + z-score untuk model |
| Numerik | `smelter` (km) | `log1p` + z-score untuk model |
| Numerik | `feri` (km) | `log1p` + z-score untuk model |
| Kategorikal | `status` | Dipakai apa adanya |
| Kategorikal | `izin` | Dipakai apa adanya |
| Kategorikal | `provinsi` | Dipakai sebagai `Provinsi_grup` |
| Kategorikal | `data_cadangan` | Dipakai pada mode semua tambang; dihapus pada mode hanya ber-cadangan karena konstan |

Mode data:
- **Semua tambang** (`only_reserve=False`): 264 tambang, termasuk fitur `data_cadangan`.
- **Hanya tambang ber-cadangan** (`only_reserve=True`): 151 tambang dengan bijih terbukti > 0.

### 2.4 Metode Klasterisasi
Metode utama yang digunakan adalah **K-Prototypes** karena data memiliki fitur numerik dan kategorikal.

Konfigurasi utama:
- Algoritma: `KPrototypes` (`kmodes`), inisialisasi `Cao`.
- Parameter default aplikasi: `k=4`, `gamma=0.5`, `n_init=10`, `seed=0`.
- Gamma default dihitung dengan aturan praktis Huang (1998): `gamma = 0.5 * rata-rata standar deviasi fitur numerik terstandarisasi`.

Pembanding:
- **K-Means numerik**: hanya menggunakan fitur numerik terstandarisasi.
- **K-Means one-hot**: fitur numerik + fitur kategorikal yang di-one-hot encoding.

Penamaan klaster:
Nama klaster dibuat secara heuristik oleh fungsi `name_clusters()` berdasarkan median cadangan dan tingkat akses relatif antar klaster. Contoh pola nama: “Cadangan besar, akses sedang”. Nama ini bersifat deskriptif, bukan label resmi lapangan.

### 2.5 Evaluasi Model
Evaluasi dilakukan untuk `k = 2` sampai `k = 8`.

| Metrik | Penjelasan |
|---|---|
| Cost | Nilai objektif K-Prototypes; semakin kecil umumnya semakin rapat, tetapi perlu dicek bersama metrik lain |
| Silhouette (Gower) | Mengukur pemisahan klaster dengan jarak Gower (cocok untuk data campuran) |
| Stabilitas (ARI) | Rata-rata Adjusted Rand Index antar hasil dengan seed berbeda; semakin mendekati 1 semakin stabil |
| ARI K-Prototypes vs K-Means | Mengukur kesamaan hasil K-Prototypes dengan pembanding K-Means |
| ARI terhadap provinsi | Mengecek apakah klaster hanya mengikuti pemisahan provinsi |

### 2.6 Implementasi Sistem
Sistem diimplementasikan sebagai dashboard Streamlit dengan struktur:

| Komponen | Fungsi |
|---|---|
| `core.py` | Logika fitur, jarak Gower, K-Prototypes, K-Means, evaluasi |
| `prepare_data.py` | Pembersihan data mentah menjadi data siap pakai |
| `app.py` | Antarmuka dashboard Streamlit |
| `overview_map.py` | Peta ringkasan fasilitas dan tambang |
| `ui.py` | Komponen tampilan, palet warna, CSS |
| `llm.py` | Fitur AI opsional (narasi, tanya data, draf laporan) dengan guardrail |
| `tests/` | Pengujian pytest (termasuk mock LLM) |

Fitur AI bersifat opsional. Jika API key tidak tersedia, aplikasi tetap berjalan tanpa fitur AI. Saat aktif, LLM hanya diberi konteks angka hasil perhitungan Python dan output diberi label verifikasi.

---

## Bab 3. Hasil dan Pembahasan

### 3.1 Gambaran Umum Data
Berdasarkan data bersih, terdapat 264 tambang nikel di wilayah kajian. Sebanyak 151 tambang memiliki data cadangan tercatat, sedangkan 113 tambang belum memiliki data cadangan tercatat. Total bijih terbukti tercatat adalah 1.173,14 juta ton.

Sebaran provinsi menunjukkan konsentrasi terbesar di Sulawesi Tenggara (149 tambang), diikuti Sulawesi Tengah (61), Maluku Utara (43), Sulawesi Selatan (10), dan Maluku (1). Mayoritas tambang berstatus Operasi Produksi (232) dengan izin IUP (251).

Kondisi kualitas data yang penting untuk interpretasi:
- 113 tambang tanpa cadangan perlu diperlakukan sebagai “belum tercatat”, bukan otomatis “tidak ada bijih”.
- 29 nilai jarak jalan diimputasi.
- 2 nilai luas wilayah diimputasi.
- Jarak aksesibilitas adalah jarak garis lurus/kolom dataset, bukan jarak tempuh.

### 3.2 Hasil Evaluasi Pemilihan k
Evaluasi dilakukan pada mode semua tambang (`n=264`, gamma default 0,5) untuk `k=2..8`.

| k | Cost | Silhouette K-Prototypes | Silhouette K-Means numerik | Silhouette K-Means one-hot | Stabilitas K-Prototypes | ARI KProto vs KMeans numerik | ARI KProto vs Provinsi |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1383,14 | 0,4454 | 0,1363 | 0,4537 | 0,9949 | 0,0294 | -0,0033 |
| 3 | 1169,35 | 0,2716 | 0,1560 | 0,2699 | 0,9833 | 0,3096 | -0,0017 |
| 4 | 1025,00 | 0,2227 | 0,1473 | 0,2804 | 0,9605 | 0,4224 | 0,1183 |
| 5 | 900,88 | 0,1491 | 0,1447 | 0,2297 | 0,8599 | 0,9235 | 0,0912 |
| 6 | 792,20 | 0,1943 | 0,1876 | 0,2229 | 0,9841 | 0,9782 | 0,1234 |
| 7 | 745,70 | 0,1692 | 0,1977 | 0,2382 | 0,7562 | 0,7455 | 0,1071 |
| 8 | 696,31 | 0,1757 | 0,1827 | 0,2287 | 0,7093 | 0,6057 | 0,1120 |

Interpretasi evaluasi:
- Cost menurun dari 1383,14 (k=2) ke 696,31 (k=8), yang menunjukkan klaster semakin banyak memang menurunkan kedekatan internal.
- Silhouette Gower tertinggi ada pada k=2 (0,4454), tetapi pemisahan dua klaster terlalu kasar untuk kebutuhan profil tambang.
- K=4 memberikan kompromi yang dapat dipakai sebagai default eksplorasi: cost sudah turun signifikan dari k=2/k=3, stabilitas masih tinggi (0,9605), dan profil klaster mudah diinterpretasikan.
- ARI terhadap provinsi rendah (-0,0033 s.d. 0,1234), sehingga hasil klaster tidak sekadar meniru batas provinsi.
- K-Means one-hot memiliki silhouette Gower yang lebih tinggi pada beberapa k (misalnya k=4: 0,2804 vs 0,2227). Namun K-Prototypes tetap dipilih sebagai metode utama karena secara desain menangani variabel kategorikal tanpa one-hot encoding dan memberikan profil campuran yang langsung dapat dijelaskan.

### 3.3 Profil Klaster Hasil Utama
Konfigurasi hasil utama: **semua tambang**, `k=4`, `gamma=0.5`, `n_init=10`, `seed=0`.

| Klaster | n | Median bijih (juta ton) | Total bijih (juta ton) | Median jarak pelabuhan (km) | Median jarak jalan (km) | Median jarak smelter (km) | Median jarak feri (km) | Median luas (ha) | Dominasi provinsi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| K0: Cadangan sedang, akses terbatas | 51 | 1,816 | 262,31 | 60,61 | 0,43 | 38,75 | 65,85 | 386,49 | Sulawesi Tenggara (45) |
| K1: Cadangan besar, akses sedang | 60 | 4,832 | 722,08 | 18,05 | 1,19 | 10,42 | 99,12 | 1.368,00 | Maluku Utara (32), Sulawesi Tengah (20) |
| K2: Cadangan kecil, akses baik | 62 | 0,998 | 188,75 | 10,72 | 0,59 | 13,71 | 12,34 | 1.379,50 | Sulawesi Tenggara (43), Sulawesi Tengah (19) |
| K3: Tanpa data cadangan, akses terbatas | 91 | 0,000 | 0,00 | 41,81 | 0,64 | 35,14 | 70,96 | 1.963,00 | Sulawesi Tenggara (56), Sulawesi Tengah (18) |

Ringkasan profil:
- **K1 (Cadangan besar, akses sedang)** adalah klaster paling penting dari sisi cadangan tercatat. Klaster ini memiliki median bijih tertinggi (4,832 juta ton) dan total bijih terbesar (722,08 juta ton). Jarak median ke pelabuhan (18,05 km) dan smelter (10,42 km) relatif dekat, tetapi jarak median ke terminal feri tinggi (99,12 km).
- **K0 (Cadangan sedang, akses terbatas)** memiliki cadangan sedang (median 1,816 juta ton) dengan akses yang lebih terbatas ke pelabuhan/smelter/feri dibanding K1 dan K2.
- **K2 (Cadangan kecil, akses baik)** memiliki cadangan tercatat lebih kecil (median 0,998 juta ton), tetapi akses paling baik ke pelabuhan, smelter, dan terminal feri.
- **K3 (Tanpa data cadangan, akses terbatas)** berisi tambang yang belum memiliki data cadangan tercatat. Kelompok ini tidak boleh diartikan sebagai tambang tanpa potensi bijih; perlu verifikasi data lapangan/sumber resmi.

### 3.4 Perbandingan Mode Data
Perbandingan mode pada konfigurasi `k=4`, `gamma=0.5`:

| Mode | n | Cost | Silhouette K-Prototypes (Gower) | Silhouette K-Means one-hot | ARI KProto vs KMeans one-hot |
|---|---:|---:|---:|---:|---:|
| Semua tambang | 264 | 1025,00 | 0,2227 | 0,2804 | 0,7924 |
| Hanya tambang ber-cadangan | 151 | 516,96 | 0,2333 | 0,2445 | 0,9341 |

Mode hanya-ber-cadangan menghasilkan partisi yang lebih selaras dengan K-Means one-hot (ARI 0,9341) dan sedikit meningkatkan silhouette K-Prototypes (0,2333). Namun mode ini mengecualikan 113 tambang tanpa cadangan tercatat. Karena itu, mode semua tambang tetap berguna untuk melihat kelompok data-cadangan-belum-tercatat secara eksplisit.

### 3.5 Pembahasan
Hasil menunjukkan bahwa kombinasi fitur cadangan dan aksesibilitas dapat memisahkan tambang menjadi profil yang bermakna. K-Prototypes mampu menggabungkan variabel numerik (bijih, luas, jarak) dengan variabel kategorikal (status, izin, provinsi, ketersediaan data cadangan) tanpa perlu mengubah kategori menjadi one-hot encoding pada metode utama.

Nilai ARI terhadap provinsi yang rendah menandakan bahwa klaster tidak hanya mengikuti batas administratif. Faktor yang lebih terlihat pada profil adalah kombinasi ukuran cadangan tercatat dan kedekatan terhadap infrastruktur. Walaupun begitu, jarak yang digunakan adalah jarak garis lurus/kolom dataset, sehingga interpretasi aksesibilitas harus dibaca sebagai indikator awal, bukan estimasi waktu tempuh atau biaya logistik sebenarnya.

### 3.6 Keterbatasan
Keterbatasan utama proyek ini:
1. **Data cadangan kosong**: 113 tambang tanpa data cadangan kemungkinan belum tercatat, bukan bukti tidak ada bijih.
2. **Kolom logam tidak dipakai**: `Logam Terbukti (Ton)` diabaikan karena anomali nilai.
3. **Imputasi jarak jalan**: 29 nilai diimputasi median provinsi; jarak jalan juga memiliki variasi kecil.
4. **Definisi jarak**: jarak merupakan haversine/kolom dataset, bukan jarak tempuh sebenarnya.
5. **Kelengkapan data feri**: data terminal feri dari OSM mungkin tidak lengkap, terutama Maluku Utara.
6. **Koreksi koordinat**: koordinat pelabuhan LETI dikoreksi berdasarkan asumsi dan perlu verifikasi.
7. **Sensitivitas model**: hasil K-Prototypes dipengaruhi oleh `k`, `gamma`, `n_init`, dan seed.
8. **Validasi domain**: nama klaster bersifat heuristik dan belum tervalidasi ahli pertambangan.

### 3.7 Kesimpulan
1. Proyek berhasil menyiapkan dataset analisis tambang nikel Sulawesi–Maluku berisi 264 tambang, terintegrasi dengan data pelabuhan (59), smelter (27), dan terminal feri (96).
2. Metode K-Prototypes dapat digunakan untuk mengelompokkan tambang nikel berdasarkan fitur numerik dan kategorikal, dengan K-Means sebagai pembanding.
3. Pada konfigurasi default (`k=4`, `gamma=0.5`, `n_init=10`, `seed=0`, semua tambang), diperoleh 4 klaster: cadangan sedang-akses terbatas, cadangan besar-akses sedang, cadangan kecil-akses baik, dan tanpa data cadangan-akses terbatas.
4. Hasil evaluasi menunjukkan trade-off antar jumlah klaster; k=4 dipilih sebagai konfigurasi eksploratif yang cukup stabil (stabilitas ARI 0,9605) dan mudah diinterpretasikan.
5. Dashboard Streamlit berhasil menyajikan hasil pembersihan data, EDA, evaluasi model, peta klaster, profil klaster, dan fitur pemeriksaan per tambang.

### 3.8 Saran
1. Melakukan verifikasi data cadangan yang kosong dan koordinat fasilitas yang dikoreksi ke sumber resmi.
2. Menambahkan variabel aksesibilitas yang lebih realistis, seperti jarak tempuh jalan, waktu perjalanan, atau biaya logistik.
3. Melengkapi data fasilitas (pelabuhan aktif, terminal feri, smelter) dan memvalidasi cakupan OSM.
4. Menguji sensitivitas parameter (`k`, `gamma`, seed) dan membandingkan dengan metode klaster campuran lain.
5. Melibatkan pakar domain pertambangan untuk memvalidasi interpretasi klaster dan memberi label prioritas yang lebih operasional.
