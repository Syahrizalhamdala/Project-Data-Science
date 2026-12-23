"""Logika inti (tanpa Streamlit): fitur, jarak Gower, K-Prototypes, K-Means pembanding."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
DATA = Path(__file__).parent / "data"

NUM_COLS = ["bijih", "luas", "pelabuhan", "jalan", "smelter", "feri"]
LABEL = {
    "bijih": "Bijih terbukti", "luas": "Luas wilayah", "pelabuhan": "Jarak ke pelabuhan",
    "jalan": "Jarak ke jalan", "smelter": "Jarak ke smelter", "feri": "Jarak ke terminal feri",
}
UNIT = {"bijih": "juta ton", "luas": "ha", "pelabuhan": "km", "jalan": "km", "smelter": "km", "feri": "km"}
ACCESS_COLS = ["pelabuhan", "jalan", "smelter", "feri"]
CAT_COLS = ["status", "izin", "provinsi", "data_cadangan"]


def load_data():
    m = pd.read_csv(DATA / "tambang_clean.csv")
    return (m, pd.read_csv(DATA / "pelabuhan.csv"), pd.read_csv(DATA / "smelter.csv"), pd.read_csv(DATA / "feri.csv"))


def build_features(df, only_reserve=False):
    """Return d (data terpilih), raw (satuan asli), Xz (numerik log+z-score), cat (kategorikal)."""
    d = df[df["Bijih Terbukti (Ton)"] > 0] if only_reserve else df
    d = d.reset_index(drop=True)
    raw = pd.DataFrame({
        "bijih": d["Bijih Terbukti (Ton)"] / 1e6, "luas": d["Luas Wilayah"], "pelabuhan": d["jarak_pelabuhan"],
        "jalan": d["jarak_jalan"], "smelter": d["jarak_smelter"], "feri": d["jarak_feri"]})
    X = pd.DataFrame({
        "bijih": np.log1p(d["Bijih Terbukti (Ton)"]), "luas": np.log1p(d["Luas Wilayah"]),
        "pelabuhan": np.log1p(d["jarak_pelabuhan"]), "jalan": np.log1p(d["jarak_jalan"]),
        "smelter": np.log1p(d["jarak_smelter"]), "feri": np.log1p(d["jarak_feri"])})
    Xz = (X - X.mean()) / X.std()
    cat = pd.DataFrame({"status": d["Status"], "izin": d["Jenis Izin"], "provinsi": d["Provinsi_grup"],
                        "data_cadangan": d["data_cadangan"]})
    if only_reserve:
        cat = cat.drop(columns="data_cadangan")  # konstan -> tidak informatif
    return d, raw, Xz, cat.astype(object)


def gower(Xz, cat):
    rng = Xz.max() - Xz.min()
    dn = sum(np.abs(Xz[c].to_numpy()[:, None] - Xz[c].to_numpy()[None]) / rng[c] for c in Xz.columns)
    dc = sum((lambda a: (a[:, None] != a[None]).astype(float))(cat[c].to_numpy(dtype=object)) for c in cat.columns)
    return (dn + dc) / (Xz.shape[1] + cat.shape[1])


def default_gamma(Xz):
    return float(0.5 * Xz.std().mean())  # aturan praktis Huang (1998)


def _reorder(labels, Xz):
    """Urutkan klaster: 0 = rata-rata cadangan tertinggi."""
    order = pd.Series(Xz["bijih"].to_numpy()).groupby(labels).mean().sort_values(ascending=False).index
    mp = {old: new for new, old in enumerate(order)}
    return np.array([mp[x] for x in labels])


def fit_kproto(Xz, cat, k, gamma, n_init=10, seed=0):
    D = pd.concat([Xz, cat], axis=1)
    idx = list(range(Xz.shape[1], D.shape[1]))
    km = KPrototypes(n_clusters=k, init="Cao", n_init=n_init, gamma=gamma, random_state=seed, n_jobs=1)
    lab = km.fit_predict(D.to_numpy(), categorical=idx)
    return _reorder(lab, Xz), float(km.cost_)


def fit_kmeans(Xz, cat, k, onehot=False, seed=0):
    M = pd.concat([Xz, pd.get_dummies(cat).astype(float)], axis=1) if onehot else Xz
    return _reorder(KMeans(k, n_init=10, random_state=seed).fit_predict(M), Xz)


def evaluate_k(Xz, cat, ks, gamma, n_init=10):
    G = gower(Xz, cat)
    prov = pd.factorize(cat["provinsi"])[0]
    rows = []
    for k in ks:
        l, cost = fit_kproto(Xz, cat, k, gamma, n_init)
        l_num, l_oh = fit_kmeans(Xz, cat, k), fit_kmeans(Xz, cat, k, onehot=True)
        stab = np.mean([ARI(l, fit_kproto(Xz, cat, k, gamma, n_init, s)[0]) for s in (1, 2, 3)])
        stab_n = np.mean([ARI(l_num, fit_kmeans(Xz, cat, k, seed=s)) for s in (1, 2, 3)])
        stab_o = np.mean([ARI(l_oh, fit_kmeans(Xz, cat, k, onehot=True, seed=s)) for s in (1, 2, 3)])
        rows.append({
            "k": k, "cost": cost,
            "sil_kproto": silhouette_score(G, l, metric="precomputed"),
            "sil_kmeans_num": silhouette_score(G, l_num, metric="precomputed"),
            "sil_kmeans_onehot": silhouette_score(G, l_oh, metric="precomputed"),
            "stab_kproto": stab, "stab_kmeans_num": stab_n, "stab_kmeans_onehot": stab_o,
            "ari_kproto_vs_kmeans_num": ARI(l, l_num), "ari_kproto_vs_provinsi": ARI(l, prov)})
    return pd.DataFrame(rows)


def name_clusters(Xz, raw, labels):
    """Nama deskriptif heuristik: tingkat cadangan + tingkat akses (relatif antar klaster)."""
    g = raw.groupby(labels)
    med_bijih = g["bijih"].median()
    acc = Xz[ACCESS_COLS].groupby(labels).median().mean(axis=1)  # makin besar = makin jauh
    with_data = med_bijih[med_bijih > 0].sort_values(ascending=False)
    tiers = {}
    for rank, c in enumerate(with_data.index):
        n = len(with_data)
        tiers[c] = "Cadangan besar" if rank < max(1, n // 3) else ("Cadangan kecil" if rank >= n - max(1, n // 3) and n > 1 else "Cadangan sedang")
        if n == 1:
            tiers[c] = "Cadangan tercatat"
    names = {}
    for c in med_bijih.index:
        res = tiers.get(c, "Tanpa data cadangan")
        a = acc[c]
        akses = "akses baik" if a < -0.3 else ("akses terbatas" if a > 0.3 else "akses sedang")
        names[c] = f"K{c}: {res}, {akses}"
    return names
