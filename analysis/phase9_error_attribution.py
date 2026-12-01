#!/usr/bin/env python3
"""Error attribution: scheme spread versus common error.
Common bias and error E of the three-scheme mean, scheme spread S and the ratio S/E with moving-block bootstrap intervals; moisture as vapour pressure.
Author: Oussama Douba
"""
import os, numpy as np, pandas as pd
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = os.path.join(PROJ, 'outputs')
os.makedirs(OUT, exist_ok=True)
SCH = ['MYJ', 'MYNN', 'YSU']
BLOCK, NB = (200, 3000)
rng = np.random.default_rng(5)
df = pd.read_csv(os.path.join(PROJ, 'data', 'merged_WRF_OBS_v81.csv'), parse_dates=['Datetime'])

def es(T):
    return 6.112 * np.exp(17.62 * T / (243.12 + T))
df['OBS_e'] = df.OBS_RH / 100 * es(df.OBS_Temp)
for s in SCH:
    for suf in ['', '_3km']:
        df[f'WRF_e_{s}{suf}'] = df[f'WRF_RH_{s}{suf}'] / 100 * es(df[f'WRF_Temp_{s}{suf}'])
VARS = {'temperature (°C)': ('OBS_Temp', 'WRF_Temp_'), 'vapour pressure (hPa)': ('OBS_e', 'WRF_e_'), 'relative humidity (%)': ('OBS_RH', 'WRF_RH_'), 'wind speed (m/s)': ('OBS_Wind', 'WRF_Wind_')}
LAYERS = {'326-442 m (in PBL)': (0, 442), '442-1500 m': (442, 1500), '326-1500 m': (0, 1500)}

def stats(M, o):
    mbar = M.mean(axis=1)
    d = mbar - o
    S = np.sqrt(np.mean((M - mbar[:, None]) ** 2))
    E = np.sqrt(np.mean(d ** 2))
    return (d.mean(), E, S, S / E)

def boot(M, o):
    N = len(o)
    nb = int(np.ceil(N / BLOCK))
    out = np.empty((NB, 4))
    for k in range(NB):
        st = rng.integers(0, max(N - BLOCK, 1), nb)
        idx = np.concatenate([np.arange(s, min(s + BLOCK, N)) for s in st])[:N]
        out[k] = stats(M[idx], o[idx])
    return (np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0))
rows = []
for res, suf in [('1km', ''), ('3km', '_3km')]:
    for ln, (z0, z1) in LAYERS.items():
        sub = df[(df.Z >= (326 if z0 == 0 else z0)) & (df.Z < z1)].dropna(subset=['OBS_Temp'])
        for vn, (oc, mp) in VARS.items():
            M = np.column_stack([sub[f'{mp}{s}{suf}'].values for s in SCH])
            o = sub[oc].values
            ok = np.isfinite(M).all(axis=1) & np.isfinite(o)
            M, o = (M[ok], o[ok])
            b, E, S, r = stats(M, o)
            lo, hi = boot(M, o)
            sb = {s: float(np.mean(M[:, i] - o)) for i, s in enumerate(SCH)}
            rows.append(dict(res=res, layer=ln, var=vn, N=len(o), common_bias=b, bias_lo=lo[0], bias_hi=hi[0], E=E, S=S, S_over_E=r, SE_lo=lo[3], SE_hi=hi[3], bias_MYJ=sb['MYJ'], bias_MYNN=sb['MYNN'], bias_YSU=sb['YSU']))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, 'phase9_error_attribution.csv'), index=False)
pd.set_option('display.width', 250)
print(t.round(3).to_string(index=False))
blk = pd.read_csv(os.path.join(PROJ, 'data', 'obs_tke_blocks.csv'))
print('\nin-PBL blocks vs zi:', {zi: int((blk.Z < zi).sum()) for zi in (392, 442, 465, 490, 540)})
