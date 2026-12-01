#!/usr/bin/env python3
"""Extract WRF fields along the aircraft trajectory.
Reads raw wrfout files (d03 1 km and d02 3 km) for MYJ, MYNN and YSU and writes model_fields.csv, one row per observation time.
Author: Oussama Douba
"""
import glob
import os
import numpy as np
import pandas as pd
from netCDF4 import Dataset
BASE = os.environ.get('WRF_PBL_BASE', '.')
DATE = '2026-02-15'
SCHEMES = ['MYJ', 'MYNN', 'YSU']
NESTS = {'d03': '', 'd02': '_3km'}
G = 9.81
RD = 287.05
CP = 1004.5
P0 = 100000.0
TSTART = '2026-02-15 11:27:00'
TEND = '2026-02-15 12:48:30'

def nearest_ij(XLAT, XLONG, lat, lon, chunk=300):
    nlon = XLAT.shape[1]
    i = np.empty(len(lat), dtype=int)
    j = np.empty(len(lat), dtype=int)
    for s in range(0, len(lat), chunk):
        e = min(s + chunk, len(lat))
        dlat = XLAT[None, :, :] - lat[s:e, None, None]
        dlon = (XLONG[None, :, :] - lon[s:e, None, None]) * np.cos(np.deg2rad(lat[s:e]))[:, None, None]
        d2 = dlat * dlat + dlon * dlon
        idx = np.argmin(d2.reshape(e - s, -1), axis=1)
        j[s:e] = idx // nlon
        i[s:e] = idx % nlon
    return (i, j)

def extract(file, i, j, zair, scheme):
    ds = Dataset(file)
    U = ds.variables['U'][0]
    V = ds.variables['V'][0]
    T = ds.variables['T'][0]
    P = ds.variables['P'][0]
    PB = ds.variables['PB'][0]
    QV = ds.variables['QVAPOR'][0]
    PH = ds.variables['PH'][0]
    PHB = ds.variables['PHB'][0]
    PBLH = ds.variables['PBLH'][0]
    TK = None
    if scheme == 'MYJ' and 'TKE_PBL' in ds.variables:
        TK = ds.variables['TKE_PBL'][0]
    elif scheme == 'MYNN' and 'QKE' in ds.variables:
        TK = ds.variables['QKE'][0]
    zstag = (PH + PHB) / G
    n = len(i)
    out = {k: np.full(n, np.nan) for k in ['U', 'V', 'Temp', 'Rh', 'PBLH', 'TKE']}
    for k in range(n):
        ii = int(i[k])
        jj = int(j[k])
        zc = 0.5 * (zstag[:-1, jj, ii] + zstag[1:, jj, ii])
        ua = 0.5 * (U[:, jj, ii] + U[:, jj, ii + 1])
        va = 0.5 * (V[:, jj, ii] + V[:, jj + 1, ii])
        p = P[:, jj, ii] + PB[:, jj, ii]
        theta = T[:, jj, ii] + 300.0
        tk = theta * (p / P0) ** (RD / CP)
        q = QV[:, jj, ii]
        e = p * q / (0.622 + q)
        tc = tk - 273.15
        es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
        rh = 100.0 * e / es
        z = zair[k]
        out['U'][k] = np.interp(z, zc, ua)
        out['V'][k] = np.interp(z, zc, va)
        out['Temp'][k] = np.interp(z, zc, tk) - 273.15
        out['Rh'][k] = np.interp(z, zc, rh)
        out['PBLH'][k] = float(PBLH[jj, ii])
        if TK is not None:
            if TK.shape[0] == zc.shape[0] + 1:
                tkc = 0.5 * (TK[:-1, jj, ii] + TK[1:, jj, ii])
            else:
                tkc = TK[:, jj, ii]
            if scheme == 'MYNN':
                tkc = 0.5 * tkc
            out['TKE'][k] = np.interp(z, zc, tkc)
    ds.close()
    return out

def main():
    obs = pd.read_csv(f'{BASE}/data/obs_clean.csv', parse_dates=['Datetime'])
    obs = obs[(obs.Z > 0) & (obs.Z < 5000)].reset_index(drop=True)
    obs = obs[(obs.Datetime >= TSTART) & (obs.Datetime <= TEND)].reset_index(drop=True)
    lat = obs.Lat.values.astype(float)
    lon = obs.Lon.values.astype(float)
    zair = obs.Z.values.astype(float)
    tobs = obs.Datetime.values.astype('datetime64[s]').astype('int64')
    print(f'obs rows in window: {len(obs)}')
    result = pd.DataFrame({'Datetime': obs.Datetime})
    for scheme in SCHEMES:
        for nest, suf in NESTS.items():
            files = sorted(glob.glob(f'{BASE}/{scheme}/wrfout_{nest}_{DATE}_*'))
            files = [f for f in files if '11:00' <= f.split('_')[-1][:5] <= '13:00']
            if not files:
                print(f'  no files for {scheme} {nest}')
                continue
            ftime = []
            for f in files:
                p = os.path.basename(f).split('_')
                ftime.append(pd.Timestamp(p[2] + ' ' + p[3]))
            ftnum = np.array([t.value // 10 ** 9 for t in ftime], dtype='int64')
            ds0 = Dataset(files[0])
            i, j = nearest_ij(ds0.variables['XLAT'][0], ds0.variables['XLONG'][0], lat, lon)
            ds0.close()
            per = []
            for f, ft in zip(files, ftime):
                per.append(extract(f, i, j, zair, scheme))
                print(f'  extracted {scheme} {nest} {ft}')
            for var in ['U', 'V', 'Temp', 'Rh', 'PBLH', 'TKE']:
                arr = np.stack([p[var] for p in per], axis=0)
                out = np.full(len(obs), np.nan)
                for k in range(len(obs)):
                    tt = tobs[k]
                    if tt <= ftnum[0]:
                        out[k] = arr[0, k]
                    elif tt >= ftnum[-1]:
                        out[k] = arr[-1, k]
                    else:
                        hi = int(np.searchsorted(ftnum, tt))
                        lo = hi - 1
                        w = (tt - ftnum[lo]) / (ftnum[hi] - ftnum[lo])
                        out[k] = (1 - w) * arr[lo, k] + w * arr[hi, k]
                result[f'WRF_{var}_{scheme}{suf}'] = out
            u = result[f'WRF_U_{scheme}{suf}'].values
            v = result[f'WRF_V_{scheme}{suf}'].values
            result[f'WRF_Wind_{scheme}{suf}'] = np.sqrt(u ** 2 + v ** 2)
            result[f'WRF_WindDir_{scheme}{suf}'] = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    out_path = f'{BASE}/data/model_fields.csv'
    result.to_csv(out_path, index=False)
    print('WROTE', out_path, result.shape)
if __name__ == '__main__':
    main()
