#!/usr/bin/env python3
"""Turbulence processing of the 20 Hz AIMMS data.
Welch spectra, noise floor, velocity-variance components, dissipation rate from the inertial range and TKE window sensitivity.
Author: Oussama Douba
"""
import os
import numpy as np
import pandas as pd
from scipy import signal
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = f'{PROJ}/outputs'
os.makedirs(OUT, exist_ok=True)
FS = 20.0
ZI_OBS = 442.0
ALPHA = 0.5
cols = ['Time', 'Temp', 'RH', 'P_stat', 'Uw', 'Vw', 'Lat', 'Lon', 'Z', 'Ui', 'Vi', 'Wi', 'Roll', 'Pitch', 'Heading', 'TAS', 'Ww', 'AoS', 'P_beta', 'P_alpha', 'C_p']
raw = pd.read_csv(f'{PROJ}/data/aimms.out', sep='\\s+', names=cols, skiprows=3, engine='python')
raw = raw[(raw.Lat > 0) & (raw.Z > 0) & (raw.Z < 5000)].reset_index(drop=True)
raw['Datetime'] = pd.Timestamp('2026-02-15') + pd.to_timedelta(raw['Time'], unit='h')
raw = raw[(raw.Datetime >= '2026-02-15 11:27:36') & (raw.Datetime <= '2026-02-15 12:48:00')].reset_index(drop=True)

def detrend(y, t):
    A = np.vstack([np.ones_like(t), t - t.mean()]).T
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ b
BLK = 600
recs = []
psds = {'u': [], 'v': [], 'w': []}
psd_zone = {'inPBL': [], 'free': []}
for b0 in range(0, len(raw) - BLK + 1, BLK):
    b = raw.iloc[b0:b0 + BLK]
    t = (b.Datetime - pd.Timestamp('2026-02-15 11:27:36')).dt.total_seconds().values
    sig = {}
    for c, col in [('u', 'Uw'), ('v', 'Vw'), ('w', 'Ww')]:
        y = detrend(b[col].values.astype(float), t)
        sig[c] = y.std(ddof=1)
    tke = 0.5 * (sig['u'] ** 2 + sig['v'] ** 2 + sig['w'] ** 2)
    z = b.Z.mean()
    tas = b.TAS.mean()
    f, Pw = signal.welch(detrend(b.Ww.values.astype(float), t), fs=FS, nperseg=256)
    recs.append(dict(Datetime=b.Datetime.iloc[BLK // 2], Z=z, TAS=tas, su=sig['u'], sv=sig['v'], sw=sig['w'], TKE=tke))
    zone = 'inPBL' if z < ZI_OBS else 'free'
    psd_zone[zone].append(Pw)
    psds['w'].append(Pw)
blk = pd.DataFrame(recs)
freq = f
Pw_in = np.median(np.array(psd_zone['inPBL']), axis=0) if psd_zone['inPBL'] else np.full_like(freq, np.nan)
Pw_free = np.median(np.array(psd_zone['free']), axis=0)
pd.DataFrame({'f_Hz': freq, 'PSD_w_inPBL': Pw_in, 'PSD_w_free': Pw_free}).to_csv(f'{OUT}/phase2_spectra_w.csv', index=False)
hi = (freq >= 6) & (freq <= 10)
noise_in = float(np.nanmedian(Pw_in[hi])) if psd_zone['inPBL'] else np.nan
noise_free = float(np.median(Pw_free[hi]))
noise_var = noise_free * (FS / 2 - 6.0)
blk['zone'] = np.where(blk.Z < ZI_OBS, 'inPBL', 'free')
sig_rows = []
for z in ['inPBL', 'free', 'whole']:
    b = blk if z == 'whole' else blk[blk.zone == z]
    sig_rows.append(dict(zone=z, n=len(b), su=b.su.mean(), sv=b.sv.mean(), sw=b.sw.mean(), TKE=b.TKE.mean(), TKE_minus_noise=max(b.TKE.mean() - noise_var, np.nan)))
sig = pd.DataFrame(sig_rows)
sig.to_csv(f'{OUT}/phase2_sigma.csv', index=False)
eps_rows = []
fit_lo, fit_hi = (0.5, 5.0)
for _, r in blk.iterrows():
    b = raw[(raw.Datetime >= r.Datetime - pd.Timedelta(seconds=15)) & (raw.Datetime <= r.Datetime + pd.Timedelta(seconds=15))]
    if len(b) < 200:
        continue
    t = (b.Datetime - pd.Timestamp('2026-02-15 11:27:36')).dt.total_seconds().values
    y = detrend(b.Ww.values.astype(float), t)
    fq, P = signal.welch(y, fs=FS, nperseg=256)
    m = (fq >= fit_lo) & (fq <= fit_hi)
    if m.sum() < 3:
        continue
    U = r.TAS
    comp = P[m] * fq[m] ** (5 / 3)
    eps = (np.median(comp) / (ALPHA * (U / (2 * np.pi)) ** (2 / 3))) ** 1.5
    sl = np.polyfit(np.log(fq[m]), np.log(P[m]), 1)[0]
    eps_rows.append(dict(Z=r.Z, zone=r.zone, TAS=U, epsilon=eps, spectral_slope=sl))
eps = pd.DataFrame(eps_rows)
eps.to_csv(f'{OUT}/phase2_epsilon.csv', index=False)
win_rows = []
for w in [10, 30, 60, 120]:
    n = int(w * FS)
    vals = []
    for b0 in range(0, len(raw) - n + 1, n):
        b = raw.iloc[b0:b0 + n]
        t = (b.Datetime - pd.Timestamp('2026-02-15 11:27:36')).dt.total_seconds().values
        su = detrend(b.Uw.values.astype(float), t).std(ddof=1)
        sv = detrend(b.Vw.values.astype(float), t).std(ddof=1)
        sw = detrend(b.Ww.values.astype(float), t).std(ddof=1)
        vals.append(0.5 * (su ** 2 + sv ** 2 + sw ** 2))
    win_rows.append(dict(window_s=w, n_blocks=len(vals), TKE_mean=float(np.mean(vals))))
win = pd.DataFrame(win_rows)
win.to_csv(f'{OUT}/phase2_window_sensitivity.csv', index=False)
imax = blk.TKE.idxmax()
mx = blk.loc[imax]
pd.DataFrame([dict(Z=mx.Z, zone=mx.zone, TKE=mx.TKE, sw=mx.sw, TAS=mx.TAS)]).to_csv(f'{OUT}/phase2_max_tke.csv', index=False)
frac_noise = noise_var / blk.TKE.mean()
gate = 'PASS' if frac_noise < 0.5 else 'FAIL (TKE dominated by noise floor)'
report = ['# Phase 2 - turbulence processing (DECISION GATE 2)', '', f'Sampling frequency: {FS:.0f} Hz. 30 s blocks: {len(blk)}.', '', '## Noise floor', f'High-frequency plateau (6-10 Hz) median PSD = {noise_free:.3e} (m2/s2/Hz). Integrated plateau variance = {noise_var:.4f} m2/s2, i.e. {100 * frac_noise:.0f}% of the mean TKE.', '', '## sigma components and TKE by zone', sig.to_string(index=False), '', '## Inertial-range slope (mean) and epsilon', f'mean spectral slope = {eps.spectral_slope.mean():.2f} (expected -1.67); mean epsilon = {eps.epsilon.mean():.2e} m2/s3.', '', '## Window sensitivity', win.to_string(index=False), '', f'## Max-TKE block: Z = {mx.Z:.0f} m ({mx.zone}), TKE = {mx.TKE:.3f} m2/s2.', '', f'## GATE 2: {gate}']
open(f'{OUT}/phase2_report.md', 'w').write('\n'.join(report))
print('=== PHASE 2 STATUS ===')
print(sig.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print(f'noise plateau variance {noise_var:.4f} m2/s2 ({100 * frac_noise:.0f}% of mean TKE)')
print(f'mean spectral slope {eps.spectral_slope.mean():.2f} (expect ~ -1.67); mean epsilon {eps.epsilon.mean():.2e}')
print(win.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print(f'max-TKE block: Z={mx.Z:.0f} m ({mx.zone}) TKE={mx.TKE:.3f}; GATE2={gate}')
