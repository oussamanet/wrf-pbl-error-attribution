#!/usr/bin/env python3
"""Location of the profiling legs and separation between ascent and descent.
Mean position and time of the ascent and descent near the inversion, the same dtheta/dz estimate of zi with 50 m and 25 m bins, and whether the position lies inside d03.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/outputs'
os.makedirs(OUT, exist_ok=True)
RD, CP, P0 = (287.05, 1004.5, 100000.0)
cols = ['Time', 'Temp', 'RH', 'P_stat', 'Uw', 'Vw', 'Lat', 'Lon', 'Z', 'Ui', 'Vi', 'Wi', 'Roll', 'Pitch', 'Heading', 'TAS', 'Ww', 'AoS', 'P_beta', 'P_alpha', 'C_p']
raw = pd.read_csv(f'{PROJ}/data/aimms.out', sep='\\s+', names=cols, skiprows=3, engine='python')
raw = raw[(raw.Lat > 0) & (raw.Z > 0) & (raw.Z < 5000)].copy()
raw['Datetime'] = pd.Timestamp('2026-02-15') + pd.to_timedelta(raw.Time, unit='h')
raw = raw[(raw.Datetime >= '2026-02-15 11:27:36') & (raw.Datetime <= '2026-02-15 12:48:00')]
raw['tmin'] = (raw.Datetime - pd.Timestamp('2026-02-15 11:27:36')).dt.total_seconds() / 60
raw['theta'] = (raw.Temp + 273.15) * (P0 / raw.P_stat) ** (RD / CP)
LEGS = {'ascent': raw[(raw.tmin > 2) & (raw.tmin < 54)], 'descent': raw[(raw.tmin > 59) & (raw.tmin < 80)]}

def zi_dthdz(sub, step):
    zs = np.arange(340, 1400, step)
    th = np.array([sub[(sub.Z >= z - step / 2) & (sub.Z < z + step / 2)].theta.mean() for z in zs])
    return float(zs[np.nanargmax(np.gradient(th, zs))])

def hav(lat1, lon1, lat2, lon2):
    p1, p2 = (np.radians(lat1), np.radians(lat2))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))

def stats(sub):
    return dict(n=len(sub), t_mean=sub.Datetime.mean(), lat=sub.Lat.mean(), lon=sub.Lon.mean(), z_mean=sub.Z.mean())
rows = []
for nm, sub in LEGS.items():
    z50, z25 = (zi_dthdz(sub, 50), zi_dthdz(sub, 25))
    for lab, s in [('whole leg', sub), ('300-600 m', sub[(sub.Z >= 300) & (sub.Z < 600)]), (f'inversion bin 50 m ({z50:.0f} m)', sub[(sub.Z >= z50 - 25) & (sub.Z < z50 + 25)])]:
        rows.append(dict(leg=nm, selection=lab, zi_50m=z50, zi_25m=z25, **stats(s)))
tab = pd.DataFrame(rows)
tab.to_csv(f'{OUT}/leg_geometry.csv', index=False)
print(tab.to_string(index=False))
print()
sep = []
for lab in ['whole leg', '300-600 m', 'inversion']:
    a = tab[(tab.leg == 'ascent') & tab.selection.str.startswith(lab)].iloc[0]
    d = tab[(tab.leg == 'descent') & tab.selection.str.startswith(lab)].iloc[0]
    dt = (d.t_mean - a.t_mean).total_seconds() / 60
    km = float(hav(a.lat, a.lon, d.lat, d.lon))
    sep.append(dict(selection=lab, minutes=dt, km=km))
    print(f'{lab}: ascent {a.t_mean:%H:%M:%S} ({a.lat:.3f}N, {a.lon:.3f}E), descent {d.t_mean:%H:%M:%S} ({d.lat:.3f}N, {d.lon:.3f}E), separation {dt:.0f} min and {km:.1f} km')
pd.DataFrame(sep).to_csv(f'{OUT}/leg_separation.csv', index=False)
print()
print('zi (max dtheta/dz) with 50 m bins:', {k: zi_dthdz(v, 50) for k, v in LEGS.items()})
print('zi (max dtheta/dz) with 25 m bins:', {k: zi_dthdz(v, 25) for k, v in LEGS.items()})
sel = LEGS['ascent'][(LEGS['ascent'].Z >= 326) & (LEGS['ascent'].Z < 442)]
print(f'ascent between 326 and 442 m: mean position {sel.Lat.mean():.3f}N, {sel.Lon.mean():.3f}E, {sel.Lat.min():.3f}-{sel.Lat.max():.3f}N, {sel.Lon.min():.3f}-{sel.Lon.max():.3f}E')
R = 6370000.0
PHI1, LON0 = (np.radians(24.17), np.radians(38.847))
N_LCC = np.sin(PHI1)
F_LCC = np.cos(PHI1) * np.tan(np.pi / 4 + PHI1 / 2) ** N_LCC / N_LCC

def lcc(lat, lon):
    rho = R * F_LCC / np.tan(np.pi / 4 + np.radians(lat) / 2) ** N_LCC
    th = N_LCC * (np.radians(lon) - LON0)
    return (rho * np.sin(th), -rho * np.cos(th))
cx, cy = lcc(22.8, 39.0)
dx1 = 9000.0
x2 = cx + (57 - 1 - (191 - 1) / 2) * dx1
y2 = cy + (71 - 1 - (224 - 1) / 2) * dx1
x3 = x2 + (57 - 1) * 3000.0
y3 = y2 + (64 - 1) * 3000.0
x3e, y3e = (x3 + (376 - 1) * 1000.0, y3 + (382 - 1) * 1000.0)
for nm, la, lo in [('ascent 326-442 m', sel.Lat.mean(), sel.Lon.mean()), ('whole validation window', raw.Lat.mean(), raw.Lon.mean())]:
    x, y = lcc(la, lo)
    print(f'{nm}: inside d03 = {x3 <= x <= x3e and y3 <= y <= y3e}; distance to the d03 edge: W {(x - x3) / 1000:.0f} km, E {(x3e - x) / 1000:.0f} km, S {(y - y3) / 1000:.0f} km, N {(y3e - y) / 1000:.0f} km')
cxd, cyd = ((x3 + x3e) / 2, (y3 + y3e) / 2)
x, y = lcc(sel.Lat.mean(), sel.Lon.mean())
print(f'ascent 326-442 m: {np.hypot(x - cxd, y - cyd) / 1000:.0f} km from the d03 centre')
