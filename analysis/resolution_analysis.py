#!/usr/bin/env python3
"""Resolution analysis: 1 km versus 3 km.
Per scheme and variable RMSE difference (1 km minus 3 km) with paired moving-block bootstrap intervals; negative means 1 km is better.
Author: Oussama Douba
"""
import numpy as np, pandas as pd, os
BASE = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{BASE}/outputs'
os.makedirs(OUT, exist_ok=True)
m = pd.read_csv(f'{BASE}/data/merged_WRF_OBS_v81.csv', parse_dates=['Datetime'])
SC = ['MYJ', 'MYNN', 'YSU']
BLOCK = 200
NB = 3000
rng = np.random.default_rng(11)

def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return np.sqrt(np.mean((a[ok] - b[ok]) ** 2)) if ok.sum() else np.nan

def anom(df, col, dz=250):
    b = (df.Z // dz).astype(int)
    return df[col] - df.groupby(b)[col].transform('mean')
VARS = {'Wind speed (m s-1)': ('OBS_Wind', 'WRF_Wind_', False), 'Temperature (C)': ('OBS_Temp', 'WRF_Temp_', False), 'Temperature anomaly (C)': ('OBS_Temp', 'WRF_Temp_', True), 'Relative humidity (%)': ('OBS_RH', 'WRF_RH_', False)}

def compute(df, oc, mp, anomaly):
    o = anom(df, oc) if anomaly else df[oc]
    out = {}
    for s in SC:
        v1 = anom(df, f'{mp}{s}') if anomaly else df[f'{mp}{s}']
        v3 = anom(df, f'{mp}{s}_3km') if anomaly else df[f'{mp}{s}_3km']
        out[s] = (rmse(v1, o), rmse(v3, o))
    return out

def boot_diff(df, oc, mp, anomaly):
    N = len(df)
    nb = int(np.ceil(N / BLOCK))
    acc = {s: [] for s in SC}
    for _ in range(NB):
        st = rng.integers(0, max(N - BLOCK, 1), nb)
        idx = np.concatenate([np.arange(k, min(k + BLOCK, N)) for k in st])[:N]
        c = compute(df.iloc[idx], oc, mp, anomaly)
        for s in SC:
            acc[s].append(c[s][0] - c[s][1])
    return acc
rows = []
layers = {'whole profile': (0, 1000000000.0), '326-500 m': (326, 500), '500-1500 m': (500, 1500)}
for ln, (z0, z1) in layers.items():
    sub = m[(m.Z >= z0) & (m.Z < z1)]
    if len(sub) < 20:
        continue
    for vn, (oc, mp, anom_flag) in VARS.items():
        c = compute(sub, oc, mp, anom_flag)
        bd = boot_diff(sub, oc, mp, anom_flag)
        for s in SC:
            d = c[s][0] - c[s][1]
            lo, hi = np.percentile(bd[s], [2.5, 97.5])
            rows.append(dict(layer=ln, var=vn, scheme=s, rmse_1km=c[s][0], rmse_3km=c[s][1], dRMSE=d, CI_lo=lo, CI_hi=hi, p_1km_better=float(np.mean(np.array(bd[s]) < 0)), N=len(sub)))
t = pd.DataFrame(rows)
t.to_csv(f'{OUT}/resolution_v82.csv', index=False)
pd.set_option('display.width', 200)
print(t.round(4).to_string(index=False))
