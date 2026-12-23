"""Hitung tabel evaluasi k (default) -> data/eval_k.csv. Jalankan: python precompute_eval.py"""
import time
import pandas as pd
from core import *
m, *_ = load_data()
_, _, Xz, cat = build_features(m)
t = time.time()
R = evaluate_k(Xz, cat, range(2, 9), default_gamma(Xz), 10)
R.round(4).to_csv(DATA / "eval_k.csv", index=False)
print(R.round(3).to_string(index=False)); print("detik:", round(time.time() - t))
