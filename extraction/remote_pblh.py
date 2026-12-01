#!/usr/bin/env python3
"""Model boundary-layer height from potential-temperature profiles.
Computes a theta-based PBLH from the model profiles at the aircraft position and time for MYJ, MYNN and YSU on d03 and d02.
Author: Oussama Douba
"""
import glob, os
import numpy as np
import pandas as pd
from netCDF4 import Dataset
BASE = os.environ.get('WRF_PBL_BASE', '.')
DATE = '2026-02-15'
SCHEMES = ['MYJ', 'MYNN', 'YSU']
NESTS = {'d03': '', 'd02': '_3km'}
RD, CP, P0, G = (287.05, 1004.5, 100000.0, 9.81)

def pblh_theta(z, th):
    m = (z > 100.0) & (z < 2000.0)
    zz, tt = (z[m], th[m])
    if len(zz) < 5:
        return np.nan
    return float(zz[np.argmax(tt)])

def pblh_dthdz(z, th):
    m = (z > 100.0) & (z < 2000.0)
    zz, tt = (z[m], th[m])
    if len(zz) < 5:
        return np.nan
    d = np.gradient(tt, zz)
    return float(zz[np.nanargmax(d)])
obs = pd.read_csv(f'{BASE}/data/obs_clean.csv', parse_dates=['Datetime'])
rows = []
for scheme in SCHEMES:
    for nest, suf in NESTS.items():
        for f in sorted(glob.glob(f'{BASE}/{scheme}/wrfout_{nest}_{DATE}_*')):
            tstr = os.path.basename(f).split('_')
            ft = pd.Timestamp(tstr[2] + ' ' + tstr[3])
            if not pd.Timestamp('2026-02-15 11:00') <= ft <= pd.Timestamp('2026-02-15 13:00'):
                continue
            o = obs.iloc[(obs.Datetime - ft).abs().argsort()[:1]].iloc[0]
            ds = Dataset(f)
            XLAT = ds.variables['XLAT'][0]
            XLONG = ds.variables['XLONG'][0]
            jj, ii = np.unravel_index(np.argmin((XLAT - o.Lat) ** 2 + ((XLONG - o.Lon) * np.cos(np.deg2rad(o.Lat))) ** 2), XLAT.shape)
            T = ds.variables['T'][0][:, jj, ii]
            P = ds.variables['P'][0][:, jj, ii]
            PB = ds.variables['PB'][0][:, jj, ii]
            PH = ds.variables['PH'][0][:, jj, ii]
            PHB = ds.variables['PHB'][0][:, jj, ii]
            zstag = (PH + PHB) / G
            zc = 0.5 * (zstag[:-1] + zstag[1:])
            th = (T + 300.0) * (P0 / (P + PB)) ** (-RD / CP)
            rows.append(dict(Datetime=ft, scheme=scheme, nest=nest, PBLH_theta=pblh_theta(zc, th), PBLH_dthdz=pblh_dthdz(zc, th)))
            ds.close()
out = pd.DataFrame(rows).sort_values(['nest', 'scheme', 'Datetime'])
out.to_csv(f'{BASE}/data/pblh_theta.csv', index=False)
for nest in ['d03', 'd02']:
    print(f'--- {nest} ---')
    for s in SCHEMES:
        v = out[(out.nest == nest) & (out.scheme == s)].PBLH_theta
        print(f'  {s:5s} mean {v.mean():6.1f} m  range {v.min():.0f}-{v.max():.0f}')
print('wrote pblh_theta.csv')
