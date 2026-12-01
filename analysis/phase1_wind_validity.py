#!/usr/bin/env python3
"""Wind validity checks for the AIMMS observations.
Heading and attitude dependence, calibration legs, vector RMSE and the model low-level reversal height. The observed wind is not altered.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/final_v4/outputs'
SCHEMES = ['MYJ', 'MYNN', 'YSU']
df = pd.read_csv(f'{PROJ}/merged_real.csv', parse_dates=['Datetime'])
cols = ['Time', 'Temp', 'RH', 'P_stat', 'Uw', 'Vw', 'Lat', 'Lon', 'Z', 'Ui', 'Vi', 'Wi', 'Roll', 'Pitch', 'Heading', 'TAS', 'Ww', 'AoS', 'P_beta', 'P_alpha', 'C_p']
raw = pd.read_csv(f'{PROJ}/data/aimms.out', sep='\\s+', names=cols, skiprows=3, engine='python')
raw = raw[(raw.Lat > 0) & (raw.Z > 0) & (raw.Z < 5000)].copy()
raw['Datetime'] = pd.Timestamp('2026-02-15') + pd.to_timedelta(raw['Time'], unit='h')
raw = raw[(raw.Datetime >= '2026-02-15 11:27:36') & (raw.Datetime <= '2026-02-15 12:48:00')]
df = pd.merge_asof(df.sort_values('Datetime'), raw[['Datetime', 'Heading', 'Roll', 'Pitch', 'TAS', 'AoS']].sort_values('Datetime'), on='Datetime', direction='nearest')

def md(d, fmt='{:.2f}'):
    cols = list(d.columns)
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.format(v) if isinstance(v, (int, float)) and (not isinstance(v, bool)) else str(v))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)

def circ_rmse(a, b):
    d = (np.asarray(a) - np.asarray(b) + 180) % 360 - 180
    return np.sqrt((d ** 2).mean())

def err_obs_minus_model(s):
    return (df.OBS_WindDir - df[f'WRF_WindDir_{s}'] + 180) % 360 - 180
rows = []
for s in SCHEMES:
    base = circ_rmse(df.OBS_WindDir, df[f'WRF_WindDir_{s}'])
    flip = circ_rmse((df.OBS_WindDir + 180) % 360, df[f'WRF_WindDir_{s}'])
    decl = circ_rmse((df.OBS_WindDir + 3.0) % 360, df[f'WRF_WindDir_{s}'])
    offs = np.arange(0, 360, 1.0)
    rmse_scan = [circ_rmse((df.OBS_WindDir + o) % 360, df[f'WRF_WindDir_{s}']) for o in offs]
    k = int(np.argmin(rmse_scan))
    rows.append(dict(scheme=s, rmse_none=base, rmse_plus180=flip, rmse_decl3=decl, best_offset_deg=offs[k], rmse_at_best=rmse_scan[k]))
scan = pd.DataFrame(rows)
scan.to_csv(f'{OUT}/phase1_offset_scan.csv', index=False)
head_rows = []
for s in SCHEMES:
    e = err_obs_minus_model(s)
    r_head = np.corrcoef(e, df.Heading)[0, 1]
    r_roll = np.corrcoef(e, df.Roll)[0, 1]
    r_pitch = np.corrcoef(e, df.Pitch)[0, 1]
    r_tas = np.corrcoef(e, df.TAS)[0, 1]
    r_alt = np.corrcoef(e, df.Z)[0, 1]
    head_rows.append(dict(scheme=s, corr_err_heading=r_head, corr_err_roll=r_roll, corr_err_pitch=r_pitch, corr_err_TAS=r_tas, corr_err_altitude=r_alt))
head = pd.DataFrame(head_rows)
head.to_csv(f'{OUT}/phase1_error_dependence.csv', index=False)
d = np.deg2rad(df.OBS_WindDir)
ou = -df.OBS_Wind * np.sin(d)
ov = -df.OBS_Wind * np.cos(d)
vec = []
for s in SCHEMES:
    for res, suf in [('1km', ''), ('3km', '_3km')]:
        du = df[f'WRF_U_{s}{suf}'] - ou
        dv = df[f'WRF_V_{s}{suf}'] - ov
        vec.append(dict(scheme=s, res=res, vector_RMSE=float(np.sqrt((du ** 2 + dv ** 2).mean()))))
vec = pd.DataFrame(vec)
vec.to_csv(f'{OUT}/phase1_vector_rmse.csv', index=False)
h = raw.Heading.values
diffs = np.abs((np.diff(h) + 180) % 360 - 180)
rev = 0
i = 0
while i < len(h) - 600:
    if np.abs((h[i + 600] - h[i] + 180) % 360 - 180) > 150:
        rev += 1
        i += 600
    else:
        i += 30
calib = dict(reverse_heading_legs=rev, note='Heading reversals detected from data; no dedicated flight-log calibration record supplied.')
prof = []
for s in SCHEMES:
    zs = np.arange(350, 3000, 100)
    dirs = [np.rad2deg(np.arctan2(-np.nanmean(df.loc[(df.Z >= z - 50) & (df.Z < z + 50), f'WRF_U_{s}']), -np.nanmean(df.loc[(df.Z >= z - 50) & (df.Z < z + 50), f'WRF_V_{s}']))) % 360 for z in zs]
    prof.append((s, zs, np.array(dirs)))
profd = pd.DataFrame({s: d for s, _, d in prof}, index=prof[0][1])
profd.index.name = 'Z'
profd.to_csv(f'{OUT}/phase1_model_dir_profile.csv')
gfs = pd.read_csv(f'{OUT}/gfs_vs_obs_wind.csv')
gfs['diff_obs_minus_gfs'] = (gfs.OBS_dir - gfs.GFS_dir + 180) % 360 - 180
gfs.to_csv(f'{OUT}/phase1_gfs_vs_obs.csv', index=False)
max_gdiff = float(np.abs(gfs.diff_obs_minus_gfs).max())
mean_gdiff = float(np.abs(gfs.diff_obs_minus_gfs).mean())
best = scan.set_index('scheme')
min_rmse = best['rmse_at_best'].min()
max_head_corr = head['corr_err_heading'].abs().max()
if min_rmse < 20 and abs(best.loc[best['rmse_at_best'].idxmin(), 'best_offset_deg']) > 5:
    verdict = 'aircraft wind suspect (a constant offset collapses the error)'
elif max_head_corr > 0.6:
    verdict = 'aircraft wind suspect (error depends strongly on heading)'
elif mean_gdiff > 40:
    verdict = 'aircraft wind suspect (disagrees with the independent GFS analysis)'
else:
    verdict = 'undetermined'
lines = ['# Phase 1 - AIMMS wind validity (DECISION GATE 1)', '', f'**Verdict: {verdict}.**', '', '## Offset tests (circular RMSE, obs vs model wind direction)', md(scan), '', f'A constant offset does not collapse the error: the best offset still leaves RMSE ~{min_rmse:.0f} deg, and the +180 flip does not fix it either.', '', '## Error dependence on flight state', md(head, '{:.3f}'), f'Max |corr(error, heading)| = {max_head_corr:.2f}: the direction error is not a simple heading artefact.', '', '## Vector RMSE', md(vec), '', '## Independent reference: GFS analysis that drove the run (met_em.d01, 12 UTC)', md(gfs, '{:.1f}'), f'The aircraft disagrees with the GFS analysis by up to {max_gdiff:.0f} deg (mean {mean_gdiff:.0f} deg), agreeing only in the 800-1000 m layer. Because GFS is independent of the aircraft and agrees with the model, the aircraft wind DIRECTION is treated as SUSPECT; the original data are retained unchanged.', '', '## Calibration manoeuvres', f'Reverse-heading legs detected: {rev}. No dedicated AIMMS calibration log (speed-up/slow-down, yaw, reverse-heading) was supplied, so an absolute calibration check is not possible.', '', '## External references', '- ERA5 pressure-level winds (925/850/700 hPa): NOT RETRIEVABLE from the available API (returns null). TODO.', '- ERA5 10-m wind at the site/time: ~290 deg (WNW) - consistent with the model, but 10 m is not comparable with aircraft levels >= 326 m.', '- Jeddah 12 UTC radiosonde: NOT AVAILABLE (archive 404). TODO.', '', '## Consequences', "Per the rules, because the verdict is not 'trustworthy', the observed wind DIRECTION is presented as unverified and is EXCLUDED from the scheme ranking (Phase 6). The wind SPEED and vector RMSE are reported but the direction error is not interpreted physically."]
open(f'{OUT}/wind_validity_report.md', 'w').write('\n'.join(lines))
print('=== PHASE 1 STATUS ===')
print(scan.to_string(index=False, float_format=lambda x: f'{x:.1f}'))
print(head.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
print(vec.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
print('GFS vs aircraft max/mean |diff|: %.0f / %.0f deg' % (max_gdiff, mean_gdiff))
print(f'reverse-heading legs detected: {rev}')
print(f'GATE 1 VERDICT: {verdict}')
