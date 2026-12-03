#!/usr/bin/env python3
"""Ogive of the 20 Hz AIMMS velocity and temperature variance.
Cumulative variance from high to low frequency in 200 s segments, in the boundary layer and above it, and the fraction of the variance at periods shorter than 10, 30 and 60 s. Used to test the 30 s TKE window.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/outputs'
os.makedirs(OUT, exist_ok=True)
FS = 20.0
ZI_OBS = 442.0
SEG = 4000
NPERSEG = 2000
PERIODS = [10, 30, 60]
cols = ['Time', 'Temp', 'RH', 'P_stat', 'Uw', 'Vw', 'Lat', 'Lon', 'Z', 'Ui', 'Vi', 'Wi', 'Roll', 'Pitch', 'Heading', 'TAS', 'Ww', 'AoS', 'P_beta', 'P_alpha', 'C_p']
raw = pd.read_csv(f'{PROJ}/data/aimms.out', sep='\\s+', names=cols, skiprows=3, engine='python')
raw = raw[(raw.Lat > 0) & (raw.Z > 0) & (raw.Z < 5000)].reset_index(drop=True)
raw['Datetime'] = pd.Timestamp('2026-02-15') + pd.to_timedelta(raw['Time'], unit='h')
raw = raw[(raw.Datetime >= '2026-02-15 11:27:36') & (raw.Datetime <= '2026-02-15 12:48:00')].reset_index(drop=True)

def detrend(y):
    t = np.arange(len(y), dtype=float)
    A = np.vstack([np.ones_like(t), t - t.mean()]).T
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return y - A @ b
VARS = {'u': 'Uw', 'v': 'Vw', 'w': 'Ww', 'T': 'Temp'}
store = {k: {'inPBL': [], 'free': []} for k in VARS}
for b0 in range(0, len(raw) - SEG + 1, SEG):
    b = raw.iloc[b0:b0 + SEG]
    if (b.Datetime.iloc[-1] - b.Datetime.iloc[0]).total_seconds() > SEG / FS * 1.05:
        continue
    zone = 'inPBL' if b.Z.mean() < ZI_OBS else 'free'
    for k, col in VARS.items():
        f, P = signal.welch(detrend(b[col].values.astype(float)), fs=FS, nperseg=NPERSEG, noverlap=NPERSEG // 2)
        store[k][zone].append(P)
n_seg = {z: len(store['u'][z]) for z in ('inPBL', 'free')}
print('200 s segments:', n_seg)
fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
rows = []
for ax, k in zip(axes.ravel(), VARS):
    for zone, colr in (('free', 'tab:blue'), ('inPBL', 'tab:red')):
        if not store[k][zone]:
            continue
        P = np.median(np.array(store[k][zone]), axis=0)
        m = f > 0
        df = f[1] - f[0]
        og = np.cumsum(P[m][::-1] * df)[::-1]
        og = og / og[0]
        per = 1.0 / f[m]
        ax.semilogx(per, og, color=colr, label=('in PBL' if zone == 'inPBL' else 'above PBL') + f' (n={n_seg[zone]}' + (', indicative)' if zone == 'inPBL' else ')'))
        row = dict(var=k, zone=zone, n_segments=n_seg[zone])
        for p in PERIODS:
            row[f'fraction_period_le_{p}s'] = float(np.interp(1.0 / p, f[m], og))
        rows.append(row)
    ax.axvline(30, color='k', ls='--', lw=0.8)
    ax.set_title(k)
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel('Period (s)')
for ax in axes[:, 0]:
    ax.set_ylabel('Cumulative variance fraction')
axes[0, 0].legend(fontsize=8)
fig.suptitle('Cumulative variance fraction at periods shorter than x (dashed line: 30 s window)', fontsize=10)
fig.tight_layout()
fig.savefig(f'{OUT}/ogive.png', dpi=600)
tab = pd.DataFrame(rows)
tab.to_csv(f'{OUT}/ogive_table.csv', index=False)
print(tab.to_string(index=False))
print('Fraction = share of the variance at periods up to 100 s that lies at periods shorter than 10, 30 and 60 s. Segments are 200 s, Welch segments 100 s, median over segments.')
print('At the mean true air speed of', round(raw.TAS.mean(), 1), 'm/s a period of 30 s corresponds to', round(raw.TAS.mean() * 30 / 1000, 1), 'km along the flight path.')
