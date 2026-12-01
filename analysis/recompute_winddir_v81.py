#!/usr/bin/env python3
"""Wind-direction and wind-vector statistics.
Circular bias and RMSE of wind direction, vector RMSE and pairwise vector differences with block-bootstrap intervals.
Author: Oussama Douba
"""
import numpy as np, pandas as pd, os
BASE = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{BASE}/outputs'
os.makedirs(OUT, exist_ok=True)
m = pd.read_csv(f'{BASE}/data/merged_WRF_OBS_v81.csv', parse_dates=['Datetime'])
SCHEMES = ['MYJ', 'MYNN', 'YSU']

def circd(a, b):
    return (np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180

def circ_bias_rmse(mod, obs):
    d = circd(mod, obs)
    return (np.nanmean(d), np.sqrt(np.nanmean(d ** 2)))

def uv(spd, dr):
    r = np.deg2rad(np.asarray(dr, float))
    return (-np.asarray(spd, float) * np.sin(r), -np.asarray(spd, float) * np.cos(r))

def vec_rmse(mod_spd, mod_dir, obs_spd, obs_dir):
    mu, mv = uv(mod_spd, mod_dir)
    ou, ov = uv(obs_spd, obs_dir)
    return np.sqrt(np.nanmean((mu - ou) ** 2 + (mv - ov) ** 2))

def boot_ci(stat, block=200, n=3000, seed=7):
    rng = np.random.default_rng(seed)
    N = len(m)
    out = []
    nb = int(np.ceil(N / block))
    for _ in range(n):
        s = rng.integers(0, max(N - block, 1), nb)
        idx = np.concatenate([np.arange(k, min(k + block, N)) for k in s])[:N]
        out.append(stat(idx))
    return np.percentile(out, [2.5, 97.5])
rows = []
for res, suf in [('1 km', ''), ('3 km', '_3km')]:
    for s in SCHEMES:
        cb, cr = circ_bias_rmse(m[f'WRF_WindDir_{s}{suf}'], m.OBS_WindDir)
        vr = vec_rmse(m[f'WRF_Wind_{s}{suf}'], m[f'WRF_WindDir_{s}{suf}'], m.OBS_Wind, m.OBS_WindDir)
        rows.append(dict(res=res, scheme=s, dir_bias=cb, dir_rmse=cr, vec_rmse=vr))
t = pd.DataFrame(rows)
t.to_csv(f'{OUT}/winddir_metrics_v81.csv', index=False)
print(t.round(2).to_string(index=False))
pairs = [('MYJ', 'MYNN'), ('MYJ', 'YSU'), ('MYNN', 'YSU')]
pw = []
for res, suf in [('1 km', ''), ('3 km', '_3km')]:
    for a, b in pairs:

        def diff(idx):
            sub = m.iloc[idx]
            ra = vec_rmse(sub[f'WRF_Wind_{a}{suf}'], sub[f'WRF_WindDir_{a}{suf}'], sub.OBS_Wind, sub.OBS_WindDir)
            rb = vec_rmse(sub[f'WRF_Wind_{b}{suf}'], sub[f'WRF_WindDir_{b}{suf}'], sub.OBS_Wind, sub.OBS_WindDir)
            return ra - rb
        lo, hi = boot_ci(diff)
        pw.append(dict(res=res, pair=f'{a}-{b}', dRMSE=diff(np.arange(len(m))), CI_lo=lo, CI_hi=hi, sig_raw=lo > 0 or hi < 0))
pwdf = pd.DataFrame(pw)
p_raw = []
for r in pwdf.itertuples():
    p_raw.append(0.01 if r.CI_lo > 0 or r.CI_hi < 0 else 0.5)
pwdf['raw_sig'] = [r.CI_lo > 0 or r.CI_hi < 0 for r in pwdf.itertuples()]
pwdf.to_csv(f'{OUT}/vector_pairwise_v81.csv', index=False)
print('\nvector pairwise (block bootstrap 200 s, 3000 resamples):')
print(pwdf.round(3).to_string(index=False))
