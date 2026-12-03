#!/usr/bin/env python3
"""Comparison of the initial fields (ERA5 on met_em levels) with the aircraft observations.
Interpolates the initial profile to the flight heights and gives bias and RMSE of temperature, vapour pressure and wind speed in 326-442 m, 442-1500 m and 326-1500 m.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/outputs'
os.makedirs(OUT, exist_ok=True)
cols = ['Time', 'Temp', 'RH', 'P_stat', 'Uw', 'Vw', 'Lat', 'Lon', 'Z', 'Ui', 'Vi', 'Wi', 'Roll', 'Pitch', 'Heading', 'TAS', 'Ww', 'AoS', 'P_beta', 'P_alpha', 'C_p']
raw = pd.read_csv(f'{PROJ}/data/aimms.out', sep='\\s+', names=cols, skiprows=3, engine='python')
raw = raw[(raw.Lat > 0) & (raw.Z > 0) & (raw.Z < 5000)].copy()
raw['Datetime'] = pd.Timestamp('2026-02-15') + pd.to_timedelta(raw.Time, unit='h')
raw = raw[(raw.Datetime >= '2026-02-15 11:27:36') & (raw.Datetime <= '2026-02-15 12:48:00')]

def es(tc):
    return 6.112 * np.exp(17.62 * tc / (243.12 + tc))
raw['e'] = raw.RH * es(raw.Temp)
raw['ws'] = np.hypot(raw.Uw, raw.Vw)
EDGES = np.arange(300, 1550, 50)
raw['zb'] = pd.cut(raw.Z, EDGES, labels=EDGES[:-1] + 25)
obs = raw.groupby('zb', observed=True)[['Temp', 'e', 'ws']].mean()
obs.index = obs.index.astype(float)
prof = pd.read_csv(f'{PROJ}/data/met_em_profile.csv')
LAYERS = [('326-442 m', 326, 442), ('442-1500 m', 442, 1500), ('326-1500 m', 326, 1500)]
rows = []
fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharey=True)
for tm, g in prof.groupby('time'):
    g = g[g.z_agl > -50].sort_values('z_agl').drop_duplicates('z_agl')
    tc = g.T_K.values - 273.15
    mod = dict(Temp=np.interp(obs.index, g.z_agl, tc), e=np.interp(obs.index, g.z_agl, g.RH.values / 100.0 * es(tc)), ws=np.interp(obs.index, g.z_agl, np.hypot(g.U.values, g.V.values)))
    for lab, lo, hi in LAYERS:
        m = (obs.index >= lo) & (obs.index < hi)
        for var, unit in [('Temp', 'degC'), ('e', 'hPa'), ('ws', 'm/s')]:
            d = mod[var][m] - obs[var].values[m]
            rows.append(dict(time=tm, layer=lab, var=var, unit=unit, n_bins=int(m.sum()), bias_model_minus_obs=float(np.nanmean(d)), rmse=float(np.sqrt(np.nanmean(d ** 2)))))
    if '12:00:00' in tm:
        for ax, var, name in zip(axes, ['Temp', 'e', 'ws'], ['Temperature (degC)', 'Vapour pressure (hPa)', 'Wind speed (m/s)']):
            ax.plot(obs[var], obs.index, 'k-o', ms=3, label='aircraft')
            ax.plot(mod[var], obs.index, 'r-s', ms=3, label='initial field 12 UTC')
            ax.set_xlabel(name)
            ax.grid(alpha=0.3)
axes[0].set_ylabel('Height (m)')
axes[0].legend()
fig.tight_layout()
fig.savefig(f'{OUT}/initial_field_profiles.png', dpi=600)
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/initial_field_comparison.csv', index=False)
print(res.to_string(index=False))
print('Bias is initial field minus aircraft. The initial fields are on ERA5 pressure levels, which are coarse in the vertical, and are interpolated linearly to the 50 m aircraft bins.')
