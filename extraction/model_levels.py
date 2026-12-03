#!/usr/bin/env python3
"""Model levels inside the boundary layer.
Number of WRF mass levels below given heights and the thickness of the lowest layer at the grid cell nearest to a point.
Usage: python model_levels.py wrfout_d03_file [lat lon]
Author: Oussama Douba
"""
import sys
import numpy as np
try:
    from netCDF4 import Dataset
except ImportError:
    from scipy.io import netcdf_file
    Dataset = lambda p: netcdf_file(p, 'r', mmap=False)
path = sys.argv[1]
LAT, LON = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (23.36, 38.69)
TOPS = {'observed zi': 442.0, 'MYJ (166 m)': 166.0, 'MYNN (215 m)': 215.0, 'YSU (249 m)': 249.0}
ds = Dataset(path)
v = ds.variables
xlat = np.array(v['XLAT'][0])
xlon = np.array(v['XLONG'][0])
j, i = np.unravel_index(np.argmin((xlat - LAT) ** 2 + ((xlon - LON) * np.cos(np.radians(LAT))) ** 2), xlat.shape)
hgt = float(np.array(v['HGT'][0])[j, i])
nt = v['PH'].shape[0]
print(f'file: {path}')
print(f'nearest grid cell: j = {j}, i = {i}, lat = {xlat[j, i]:.3f}, lon = {xlon[j, i]:.3f}, terrain height = {hgt:.1f} m, times in file = {nt}')
res = []
for t in range(nt):
    zf = (np.array(v['PH'][t])[:, j, i] + np.array(v['PHB'][t])[:, j, i]) / 9.81 - hgt
    zm = 0.5 * (zf[1:] + zf[:-1])
    res.append((zf, zm))
zf, zm = res[nt // 2]
print(f'number of mass levels: {len(zm)}')
print('heights of the lowest 15 mass levels above ground (m):', np.round(zm[:15], 1).tolist())
print()
for name, top in TOPS.items():
    counts = [int((m < top).sum()) for _, m in res]
    print(f'mass levels below {name}, {top:.0f} m: {counts[nt // 2]} (min {min(counts)}, max {max(counts)} over the times in the file)')
print(f'mass levels below 1500 m: {int((zm < 1500).sum())}')
thick = [float(f[1] - f[0]) for f, _ in res]
print()
print(f'thickness of the lowest layer: {thick[nt // 2]:.1f} m (min {min(thick):.1f}, max {max(thick):.1f}); height of the lowest mass level: {zm[0]:.1f} m')
print(f'thickness of the layers between 100 and 500 m: {np.round(np.diff(zf[(zf >= 100) & (zf <= 500)]), 1).tolist()}')
