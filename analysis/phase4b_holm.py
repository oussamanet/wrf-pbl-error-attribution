#!/usr/bin/env python3
"""Holm-corrected pairwise bootstrap tests.
Moving-block bootstrap (block 200 s) of pairwise RMSE differences, Holm correction over the 12 whole-profile tests.
Author: Oussama Douba
"""
import numpy as np, pandas as pd, os
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = os.path.join(PROJ, 'outputs')
os.makedirs(OUT, exist_ok=True)
BLOCK, NB = (200, 5000)
rng = np.random.default_rng(11)
df = pd.read_csv(os.path.join(PROJ, 'data', 'merged_WRF_OBS_v81.csv'), parse_dates=['Datetime'])
pairs = [('MYJ', 'MYNN'), ('MYJ', 'YSU'), ('MYNN', 'YSU')]

def boot(mA, oA, mB, oB):
    ok = np.isfinite(mA) & np.isfinite(oA) & np.isfinite(mB) & np.isfinite(oB)
    mA, oA, mB, oB = (mA[ok], oA[ok], mB[ok], oB[ok])
    N = len(mA)
    nb = int(np.ceil(N / BLOCK))
    out = np.empty(NB)
    for k in range(NB):
        st = rng.integers(0, max(N - BLOCK, 1), nb)
        idx = np.concatenate([np.arange(s, min(s + BLOCK, N)) for s in st])[:N]
        out[k] = np.sqrt(np.mean((mA[idx] - oA[idx]) ** 2)) - np.sqrt(np.mean((mB[idx] - oB[idx]) ** 2))
    obs_d = np.sqrt(np.mean((mA - oA) ** 2)) - np.sqrt(np.mean((mB - oB) ** 2))
    p = 2 * min((out <= 0).mean(), (out >= 0).mean())
    p = max(p, 1.0 / NB)
    return (obs_d, np.percentile(out, 2.5), np.percentile(out, 97.5), min(p, 1.0))
rows = []
for var, key, obscol in [('wind_speed', 'Wind', 'OBS_Wind'), ('temperature', 'Temp', 'OBS_Temp')]:
    for A, B in pairs:
        for res, suf in [('1km', ''), ('3km', '_3km')]:
            d, lo, hi, p = boot(df[f'WRF_{key}_{A}{suf}'].values, df[obscol].values, df[f'WRF_{key}_{B}{suf}'].values, df[obscol].values)
            rows.append(dict(var=var, res=res, pair=f'{A}-{B}', dRMSE=d, ci_lo=lo, ci_hi=hi, p_raw=p))
t = pd.DataFrame(rows).sort_values('p_raw').reset_index(drop=True)
m = len(t)
adj = []
run = 0.0
for i, p in enumerate(t.p_raw):
    run = max(run, min(1.0, (m - i) * p))
    adj.append(run)
t['p_holm'] = adj
t['sig_raw_0.05'] = t.p_raw < 0.05
t['sig_holm_0.05'] = t.p_holm < 0.05
t.to_csv(os.path.join(OUT, 'phase4b_pairwise_holm.csv'), index=False)
print(t.round(4).to_string(index=False))
