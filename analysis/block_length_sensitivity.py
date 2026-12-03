#!/usr/bin/env python3
"""Sensitivity of the bootstrap results to the block length.
Runs phase4b_holm.py and phase9_error_attribution.py for several block lengths and tabulates the Holm-adjusted p-values and the S/E ratios.
Usage: python block_length_sensitivity.py [100 200 300 400 600]
Author: Oussama Douba
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.environ.get('WRF_PBL_BASE', '.')
OUT = os.path.join(PROJ, 'outputs')
os.makedirs(OUT, exist_ok=True)
LENGTHS = [int(a) for a in sys.argv[1:]] or [100, 200, 300, 400, 600]
JOBS = [('phase4b_holm.py', 'phase4b_pairwise_holm.csv'), ('phase9_error_attribution.py', 'phase9_error_attribution.csv')]
for L in LENGTHS:
    dest = os.path.join(OUT, f'block_{L}s')
    os.makedirs(dest, exist_ok=True)
    for script, result in JOBS:
        src = open(os.path.join(HERE, script)).read()
        code, n = re.subn('BLOCK, NB = \\(\\d+,', f'BLOCK, NB = ({L},', src)
        assert n == 1, script
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, script)
            open(path, 'w').write(code)
            subprocess.run([sys.executable, path], check=True, env=dict(os.environ, WRF_PBL_BASE=PROJ), stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(OUT, result), os.path.join(dest, result))
    print(f'block length {L} s done', flush=True)
s1, s2 = ([], [])
for L in LENGTHS:
    h = pd.read_csv(os.path.join(OUT, f'block_{L}s', 'phase4b_pairwise_holm.csv'))
    h.insert(0, 'block_s', L)
    s1.append(h)
    a = pd.read_csv(os.path.join(OUT, f'block_{L}s', 'phase9_error_attribution.csv'))
    a = a[a.res == '1km'][['layer', 'var', 'N', 'S_over_E', 'SE_lo', 'SE_hi']]
    a.insert(0, 'block_s', L)
    s2.append(a)
t1, t2 = (pd.concat(s1), pd.concat(s2))
t1.to_csv(os.path.join(OUT, 'TableS1_holm_by_block_length.csv'), index=False)
t2.to_csv(os.path.join(OUT, 'TableS2_SE_by_block_length.csv'), index=False)
print()
print('Smallest Holm-adjusted p and number of significant tests (12 tests):')
print(t1.groupby('block_s').agg(min_p_holm=('p_holm', 'min'), n_sig_holm=('sig_holm_0.05', 'sum'), n_sig_raw=('sig_raw_0.05', 'sum')).to_string())
print()
print('S/E (1 km) by layer and variable [95 % interval]:')
t2['S/E'] = t2.apply(lambda r: f'{r.S_over_E:.2f} [{r.SE_lo:.2f}, {r.SE_hi:.2f}]', axis=1)
print(t2.pivot_table(index=['layer', 'var'], columns='block_s', values='S/E', aggfunc='first').to_string())
print()
print(f'Tables written to {OUT}: TableS1_holm_by_block_length.csv, TableS2_SE_by_block_length.csv')
