"""Cleaning + rekayasa fitur. Jalankan sekali: python prepare_data.py
Membaca file mentah di ./raw dan menulis CSV bersih ke ./data (dipakai app.py)."""
import numpy as np, pandas as pd, geopandas as gpd, sqlite3
from pathlib import Path

RAW, OUT = Path("raw"), Path("data")
OUT.mkdir(exist_ok=True)


def to_num(s):
    """'2.854.271.728' -> 2854271728 ; '91480.27' tetap desimal."""
    s = str(s).strip()
    if s in ("", "nan", "None"):
        return np.nan
    if s.count(".") > 1:
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def haversine(lat1, lon1, lat2, lon2):
    p, R = np.pi / 180, 6371.0
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def nearest(lat, lon, tlat, tlon):
    d = haversine(lat[:, None], lon[:, None], tlat[None, :], tlon[None, :])
    return d.min(1), d.argmin(1)


# ---------- tambang ----------
m = pd.read_csv(RAW / "Dataset_Hilirisasi_-_Tambang_Nikel_Sul-Mal_Final.csv")
m["Luas Wilayah"] = m["Luas Wilayah"].map(to_num)
m["Status"] = (m["Status Penyelidikan Mineral Logam"].str.strip()
               .replace({"Explorasi": "Eksplorasi", "Explorasi Rinci": "Eksplorasi Rinci"}))
m["Jenis Izin"] = m["Jenis Izin"].str.strip()
m["Provinsi"] = m["Provinsi"].str.strip()
# NB: 'Logam Terbukti (Ton)' sengaja TIDAK dipakai: 71 baris bernilai > bijih (format titik ribuan ambigu).

# ---------- pelabuhan ----------
P = pd.concat([pd.read_csv(RAW / f"Dataset_pelabuhan_-_{f}.csv", sep=";") for f in ("Sulawesi", "Maluku")], ignore_index=True)
for c in ["Name", "Province", "Type"]:
    P[c] = P[c].str.strip()
P["Latitude"] = pd.to_numeric(P["Latitude"])
P.loc[P.Name == "LETI", "Latitude"] = -8.1685          # koreksi asumsi (data asli -0.1685)
P = P[P.Type.isin(["PORT", "OFFSHORE_TERMINAL"])].reset_index(drop=True)

# ---------- smelter ----------
S = pd.read_csv(RAW / "Smelter.csv")

# ---------- feri (hanya Sulawesi-Maluku) ----------
F = gpd.read_file(RAW / "ferry_terminal.gpkg")
F = F[F.geometry.y.between(-10, 3) & F.geometry.x.between(118, 131)].reset_index(drop=True)
F = pd.DataFrame({"name": F["name"], "latitude": F.geometry.y, "longitude": F.geometry.x})

# ---------- fitur jarak ----------
la, lo = m.latitude.to_numpy(), m.longitude.to_numpy()
d, i = nearest(la, lo, P.Latitude.to_numpy(), P.Longitude.to_numpy())
m["jarak_pelabuhan_hitung"], m["pelabuhan_terdekat"], m["aktivitas_pelabuhan"] = d, P.Name.to_numpy()[i], P.RecentPortCalls.to_numpy()[i]
d, i = nearest(la, lo, S.latitude.to_numpy(), S.longitude.to_numpy())
m["jarak_smelter_hitung"], m["smelter_terdekat"] = d, S.perusahaan.to_numpy()[i]
m["jarak_feri"], _ = nearest(la, lo, F.latitude.to_numpy(), F.longitude.to_numpy())

# kolom asli dipakai bila ada; NaN diisi hasil hitung ulang (haversine)
m["jarak_pelabuhan"] = (m["Mine_port(meter)"] / 1000).fillna(m.jarak_pelabuhan_hitung)
m["jarak_smelter"] = (m["Mine_Smelter(meter)"] / 1000).fillna(m.jarak_smelter_hitung)
m["jarak_jalan_imputed"] = m["Mine_road(meter)"].isna()
m["Provinsi_grup"] = m.Provinsi.replace({"Maluku": "Maluku Utara"}).replace({"Maluku Utara": "Maluku & Maluku Utara"})
m["jarak_jalan"] = (m["Mine_road(meter)"] / 1000)
m["jarak_jalan"] = m["jarak_jalan"].fillna(m.groupby("Provinsi_grup")["jarak_jalan"].transform("median"))
m["luas_imputed"] = m["Luas Wilayah"].isna()
m["Luas Wilayah"] = m["Luas Wilayah"].fillna(m["Luas Wilayah"].median())
m["data_cadangan"] = np.where(m["Bijih Terbukti (Ton)"] > 0, "Ada", "Tidak ada")

keep = ["Nama objek", "Kabupaten", "Kecamatan", "Provinsi", "Provinsi_grup", "Status", "Jenis Izin",
        "Bijih Terbukti (Ton)", "Luas Wilayah", "data_cadangan", "jarak_pelabuhan", "jarak_jalan",
        "jarak_smelter", "jarak_feri", "pelabuhan_terdekat", "aktivitas_pelabuhan", "smelter_terdekat",
        "jarak_jalan_imputed", "luas_imputed", "latitude", "longitude"]
m[keep].to_csv(OUT / "tambang_clean.csv", index=False)
P.to_csv(OUT / "pelabuhan.csv", index=False)
S.to_csv(OUT / "smelter.csv", index=False)
F.to_csv(OUT / "feri.csv", index=False)
print("OK:", len(m), "tambang |", len(P), "pelabuhan |", len(S), "smelter |", len(F), "feri")
