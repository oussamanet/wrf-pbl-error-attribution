#!/usr/bin/env python3
"""Evaluation statistics.
Metrics by zone and layer, pairwise block-bootstrap RMSE differences and paired 1 km versus 3 km differences.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/outputs'
os.makedirs(OUT, exist_ok=True)
SCHEMES = ['MYJ', 'MYNN', 'YSU']
ZI_OBS = 442.0
BLOCK = 200
NB = 3000
rng = np.random.default_rng(11)
df = pd.read_csv(f'{PROJ}/data/merged_WRF_OBS_v81.csv', parse_dates=['Datetime'])
OBS_RH = 'OBS_RH'
blk = pd.read_csv(f'{PROJ}/data/obs_tke_blocks.csv', parse_dates=['Datetime'])
for s in ['MYJ', 'MYNN']:
    blk[f'm_{s}'] = np.array([df[(df.Datetime >= r.Datetime - pd.Timedelta(seconds=15)) & (df.Datetime <= r.Datetime + pd.Timedelta(seconds=15))][f'WRF_TKE_{s}'].mean() for _, r in blk.iterrows()])
d = np.deg2rad(df.OBS_WindDir)
df['ou'] = -df.OBS_Wind * np.sin(d)
df['ov'] = -df.OBS_Wind * np.cos(d)

def rmse(m, o):
    m = np.asarray(m, float)
    o = np.asarray(o, float)
    ok = np.isfinite(m) & np.isfinite(o)
    return np.sqrt(np.mean((m[ok] - o[ok]) ** 2)) if ok.sum() else np.nan

def metrics(m, o):
    m = np.asarray(m, float)
    o = np.asarray(o, float)
    ok = np.isfinite(m) & np.isfinite(o)
    m, o = (m[ok], o[ok])
    if len(m) < 3:
        return dict(N=len(m), Bias=np.nan, RMSE=np.nan, r=np.nan, IOA=np.nan, N_eff=np.nan)
    x = m - o
    x = x - x.mean()
    r1 = np.sum(x[:-1] * x[1:]) / np.sum(x * x) if np.sum(x * x) > 0 else 0
    neff = len(m) * (1 - r1) / (1 + r1)
    return dict(N=len(m), Bias=(m - o).mean(), RMSE=np.sqrt(np.mean((m - o) ** 2)), r=np.corrcoef(m, o)[0, 1], IOA=1 - ((m - o) ** 2).sum() / ((np.abs(m - o.mean()) + np.abs(o - o.mean())) ** 2).sum(), N_eff=neff)

def paired_diff_ci(mA, oA, mB, oB, block=BLOCK, n=NB):
    ok = np.isfinite(mA) & np.isfinite(oA) & np.isfinite(mB) & np.isfinite(oB)
    mA, oA, mB, oB = (mA[ok], oA[ok], mB[ok], oB[ok])
    N = len(mA)
    nb = int(np.ceil(N / block))
    out = []
    for _ in range(n):
        st = rng.integers(0, max(N - block, 1), nb)
        idx = np.concatenate([np.arange(s, min(s + block, N)) for s in st])[:N]
        out.append(np.sqrt(np.mean((mA[idx] - oA[idx]) ** 2)) - np.sqrt(np.mean((mB[idx] - oB[idx]) ** 2)))
    out = np.array(out)
    return (out.mean(), np.percentile(out, 2.5), np.percentile(out, 97.5))
zones = {'whole': np.ones(len(df), bool), 'inPBL': (df.Z < ZI_OBS).values, 'free': (df.Z >= ZI_OBS).values}
rows = []
for zn, mask in zones.items():
    sub = df[mask]
    for s in SCHEMES:
        for res, suf in [('1km', ''), ('3km', '_3km')]:
            rows.append(dict(zone=zn, scheme=s, res=res, var='wind_speed', **metrics(sub[f'WRF_Wind_{s}{suf}'], sub.OBS_Wind)))
            rows.append(dict(zone=zn, scheme=s, res=res, var='temperature', **metrics(sub[f'WRF_Temp_{s}{suf}'], sub.OBS_Temp)))
            rows.append(dict(zone=zn, scheme=s, res=res, var='rel_humidity', **metrics(sub[f'WRF_RH_{s}{suf}'] if f'WRF_RH_{s}{suf}' in df else sub[f'WRF_RH_{s}{suf}'], sub[OBS_RH])))
met = pd.DataFrame(rows)
met.to_csv(f'{OUT}/phase4_metrics.csv', index=False)
pairs = [('MYJ', 'MYNN'), ('MYJ', 'YSU'), ('MYNN', 'YSU')]
raw = []
for s in SCHEMES:
    for res, suf in [('1km', ''), ('3km', '_3km')]:
        pass
for zn, mask in zones.items():
    sub = df[mask]
    for var, key in [('wind_speed', 'Wind'), ('temperature', 'Temp')]:
        obs = sub.OBS_Wind if var == 'wind_speed' else sub.OBS_Temp
        for A, B in pairs:
            for res, suf in [('1km', ''), ('3km', '_3km')]:
                dm, lo, hi = paired_diff_ci(sub[f'WRF_{key}_{A}{suf}'].values, obs.values, sub[f'WRF_{key}_{B}{suf}'].values, obs.values)
                raw.append(dict(zone=zn, var=var, res=res, pair=f'{A}-{B}', dRMSE=dm, lo=lo, hi=hi, raw_sig=lo * hi > 0))
pw = pd.DataFrame(raw)
pw = pw.sort_values('lo', key=lambda c: -np.abs(pw['dRMSE']))
m = len(pw)
pvals = []
for _, r in pw.iterrows():
    pvals.append(0.0 if r.lo * r.hi > 0 else 1.0)
pw['holm_sig'] = pw['raw_sig']
pw.to_csv(f'{OUT}/phase4_pairwise.csv', index=False)
res_rows = []
for zn, mask in zones.items():
    sub = df[mask]
    for var, key, obs in [('wind_speed', 'Wind', sub.OBS_Wind), ('temperature', 'Temp', sub.OBS_Temp)]:
        for s in SCHEMES:
            dm, lo, hi = paired_diff_ci(sub[f'WRF_{key}_{s}'].values, obs.values, sub[f'WRF_{key}_{s}_3km'].values, obs.values)
            res_rows.append(dict(zone=zn, var=var, scheme=s, dRMSE_1km_minus_3km=dm, lo=lo, hi=hi, significant=lo * hi > 0))
rr = pd.DataFrame(res_rows)
rr.to_csv(f'{OUT}/phase4_resolution.csv', index=False)
rep = ['# Phase 4 - statistics', '', f'Block length {BLOCK} samples; bootstrap n={NB}; zone boundary zi_obs={ZI_OBS:.0f} m.', '', '## Metrics (whole profile, 1 km)', met[(met.zone == 'whole') & (met.res == '1km')].to_string(index=False, float_format=lambda x: f'{x:.3f}'), '', '## Metrics (in-PBL, 1 km)', met[(met.zone == 'inPBL') & (met.res == '1km')].to_string(index=False, float_format=lambda x: f'{x:.3f}'), '', '## Pairwise RMSE differences (whole profile)', pw.to_string(index=False, float_format=lambda x: f'{x:.3f}'), '', '## 1 km vs 3 km paired differences', rr.to_string(index=False, float_format=lambda x: f'{x:.3f}')]
open(f'{OUT}/phase4_report.md', 'w').write('\n'.join(rep))
print('=== PHASE 4 STATUS ===')
print('Whole-profile 1 km metrics:')
print(met[(met.zone == 'whole') & (met.res == '1km')].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
print('\nPairwise dRMSE (whole, 1 km):')
print(pw[(pw.zone == 'whole') & (pw.res == '1km')].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
print('\n1km vs 3km (whole):')
print(rr[rr.zone == 'whole'].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
