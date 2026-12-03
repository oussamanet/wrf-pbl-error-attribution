#!/usr/bin/env python3
"""Vertical profile of the WPS initial fields (ERA5 on met_em levels) at the grid cell nearest to a point.
Writes met_em_profile.csv with height above ground, temperature, relative humidity, wind components and pressure for each file.
Usage: python met_em_profile.py met_em.d03.2026-02-15_*.nc
Author: Oussama Douba
"""
import sys
import numpy as np
import pandas as pd
try:
    from netCDF4 import Dataset
except ImportError:
    from scipy.io import netcdf_file
    Dataset = lambda p: netcdf_file(p, 'r', mmap=False)
LAT, LON = (23.36, 38.69)
rows = []
for path in sys.argv[1:]:
    ds = Dataset(path)
    v = ds.variables
    xlat = np.array(v['XLAT_M'][0])
    xlon = np.array(v['XLONG_M'][0])
    j, i = np.unravel_index(np.argmin((xlat - LAT) ** 2 + ((xlon - LON) * np.cos(np.radians(LAT))) ** 2), xlat.shape)
    hgt = float(np.array(v['HGT_M'][0])[j, i])
    tt = np.array(v['TT'][0])[:, j, i]
    rh = np.array(v['RH'][0])[:, j, i]
    uu = np.array(v['UU'][0])
    vv = np.array(v['VV'][0])
    u = 0.5 * (uu[:, j, i] + uu[:, j, i + 1])
    vcomp = 0.5 * (vv[:, j, i] + vv[:, j + 1, i])
    ght = np.array(v['GHT'][0])[:, j, i]
    pname = next((n for n in ('PRES', 'PRESSURE') if n in v), None)
    pr = np.array(v[pname][0])[:, j, i] if pname else np.full(len(ght), np.nan)
    time = path.split('met_em.d03.')[-1].replace('.nc', '') if 'met_em.d03.' in path else path
    print(f'{path}: cell j = {j}, i = {i}, lat = {xlat[j, i]:.3f}, lon = {xlon[j, i]:.3f}, terrain = {hgt:.1f} m, levels = {len(ght)}')
    for k in range(len(ght)):
        rows.append(dict(time=time, k=k, z_agl=ght[k] - hgt, T_K=tt[k], RH=rh[k], U=u[k], V=vcomp[k], P_Pa=pr[k]))
out = pd.DataFrame(rows)
out.to_csv('met_em_profile.csv', index=False)
print(out[out.time == out.time.iloc[0]].head(30).to_string(index=False))
print('written: met_em_profile.csv')
