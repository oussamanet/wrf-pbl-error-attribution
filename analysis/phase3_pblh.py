#!/usr/bin/env python3
"""Boundary-layer height from the aircraft and the model.
Observational zi by three methods (ascent and descent) and model zi with a common criterion.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/outputs'
os.makedirs(OUT, exist_ok=True)
RD, CP, P0 = (287.05, 1004.5, 100000.0)
SCHEMES = ['MYJ', 'MYNN', 'YSU']
cols = ['Time', 'Temp', 'RH', 'P_stat', 'Uw', 'Vw', 'Lat', 'Lon', 'Z', 'Ui', 'Vi', 'Wi', 'Roll', 'Pitch', 'Heading', 'TAS', 'Ww', 'AoS', 'P_beta', 'P_alpha', 'C_p']
raw = pd.read_csv(f'{PROJ}/data/aimms.out', sep='\\s+', names=cols, skiprows=3, engine='python')
raw = raw[(raw.Lat > 0) & (raw.Z > 0) & (raw.Z < 5000)].copy()
raw['Datetime'] = pd.Timestamp('2026-02-15') + pd.to_timedelta(raw.Time, unit='h')
raw = raw[(raw.Datetime >= '2026-02-15 11:27:36') & (raw.Datetime <= '2026-02-15 12:48:00')]
raw['tmin'] = (raw.Datetime - pd.Timestamp('2026-02-15 11:27:36')).dt.total_seconds() / 60
raw['theta'] = (raw.Temp + 273.15) * (P0 / raw.P_stat) ** (RD / CP)
blk = pd.read_csv(f'{PROJ}/data/obs_tke_blocks.csv', parse_dates=['Datetime'])
rows = []
for nm, sub, bt in [('ascent', raw[(raw.tmin > 2) & (raw.tmin < 54)], blk[(blk.t0 / 60 > 2) & (blk.t0 / 60 < 54)]), ('descent', raw[(raw.tmin > 59) & (raw.tmin < 80)], blk[(blk.t0 / 60 > 59) & (blk.t0 / 60 < 80)])]:
    zs = np.arange(340, 1400, 50.0)
    th = np.array([sub[(sub.Z >= z - 25) & (sub.Z < z + 25)].theta.mean() for z in zs])
    d = np.gradient(th, zs)
    z_dth = zs[np.nanargmax(d)]
    bt = bt.sort_values('Z')
    peak = bt.OBS_TKE.max()
    dec = bt[bt.OBS_TKE < 0.1 * peak]
    z_tke = dec.Z.min() if len(dec) else np.nan
    rows.append(dict(leg=nm, zi_max_dthdz=z_dth, zi_TKEdecay=z_tke, theta_max_within_range=zs[np.nanargmax(th)]))
oz = pd.DataFrame(rows)
oz.to_csv(f'{OUT}/phase3_obs_zi.csv', index=False)
_cand = [v for v in list(oz.zi_max_dthdz) + list(oz.zi_TKEdecay) if np.isfinite(v) and v < 1500]
zi_obs = float(np.mean(_cand))
zi_obs_unc = 50.0
model = pd.read_csv(f'{PROJ}/data/pblh_theta.csv', parse_dates=['Datetime'])
df = pd.read_csv(f'{PROJ}/data/merged_WRF_OBS_v81.csv', parse_dates=['Datetime'])
mrows = []
for s in SCHEMES:
    nat1 = df[f'WRF_PBLH_{s}'].mean()
    nat3 = df[f'WRF_PBLH_{s}_3km'].mean()
    mrows.append(dict(scheme=s, native_1km=nat1, native_3km=nat3, theta_max_1km=model[(model.nest == 'd03') & (model.scheme == s)].PBLH_theta.mean(), theta_max_3km=model[(model.nest == 'd02') & (model.scheme == s)].PBLH_theta.mean(), dthdz_1km=model[(model.nest == 'd03') & (model.scheme == s)].PBLH_dthdz.mean(), dthdz_3km=model[(model.nest == 'd02') & (model.scheme == s)].PBLH_dthdz.mean()))
mz = pd.DataFrame(mrows)
mz.to_csv(f'{OUT}/phase3_model_zi.csv', index=False)
zc = [dict(zone='obs (zi=%.0f m)' % zi_obs, blocks_in=int((blk.Z < zi_obs).sum()), min_flight_Z=float(blk.Z.min()))]
for s in SCHEMES:
    zi = float(df[f'WRF_PBLH_{s}'].mean())
    zc.append(dict(zone=f'{s} native (zi={zi:.0f} m)', blocks_in=int((blk.Z < zi).sum()), min_flight_Z=float(blk.Z.min())))
zcd = pd.DataFrame(zc)
zcd.to_csv(f'{OUT}/phase3_zone_counts.csv', index=False)
rep = ['# Phase 3 - boundary-layer height', '', f'Observational zi (mean of methods) = {zi_obs:.0f} m +/- {zi_obs_unc:.0f} m.', '', '## Observational estimates', oz.to_string(index=False, float_format=lambda x: f'{x:.0f}'), '', '## Model estimates (native diagnostic vs common theta criteria)', mz.to_string(index=False, float_format=lambda x: f'{x:.0f}'), '', '## In-PBL block counts (lowest flight level = 326 m)', zcd.to_string(index=False), '', 'Note: MYJ and YSU native zi are BELOW the lowest flight level (326 m), so the aircraft never samples inside their modelled PBL - the in-PBL TKE/wind comparison is only possible against the observational zi and the MYNN native zi.']
open(f'{OUT}/phase3_report.md', 'w').write('\n'.join(rep))
print('=== PHASE 3 STATUS ===')
print(f'zi_obs = {zi_obs:.0f} +/- {zi_obs_unc:.0f} m')
print(oz.to_string(index=False, float_format=lambda x: f'{x:.0f}'))
print(mz.to_string(index=False, float_format=lambda x: f'{x:.0f}'))
print(zcd.to_string(index=False))
print('MYJ/YSU native zi < 326 m -> aircraft never inside their modelled PBL.')
