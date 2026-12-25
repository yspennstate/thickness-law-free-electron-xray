"""Line yield at 25 keV: deposited spectra of Zhai et al. against both signs.

Usage: python3 figures_yield.py WORK   (WORK is written by convert_deposit.py)
Needs data/wide_window_yield.json.  Writes paper/figs/fig_yield.
The yield is the emission integrated within 190 eV of the peak; bremsstrahlung is
subtracted from the measured spectra with the deposited bremsstrahlung curves.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from paths import data, fig as figpath

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'cm',
                     'axes.linewidth': 0.7, 'legend.frameon': False, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                     'savefig.bbox': 'tight'})
HALF = 190.0
d = sys.argv[1]


def table(name):
    rows = open(os.path.join(d, 'files', name), encoding='utf-8').read().splitlines()[1:]
    n = max(len(r.split('\t')) for r in rows)
    out = np.full((len(rows), n), np.nan)
    for i, r in enumerate(rows):
        for j, v in enumerate(r.split('\t')):
            try:
                out[i, j] = float(v.strip('"'))
            except ValueError:
                pass
    return out


def area(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    pk = x[np.argmax(y)]
    m = (x >= pk - HALF - 1e-6) & (x <= pk + HALF + 1e-6)
    return float(np.sum((x[m][1:] - x[m][:-1]) * (y[m][1:] + y[m][:-1]) / 2))


ex, br, em = table('fig3b_exp.tab'), table('fig3b_brems.tab'), table('fig3b_emission.tab')


def minus_brems(k, x, y):
    bx, by = br[:, 2 * k], br[:, 2 * k + 1]
    ok = np.isfinite(bx) & np.isfinite(by)
    return area(x, y - np.interp(x, bx[ok], by[ok]))


meas = [minus_brems(k, ex[:, 4 * k], ex[:, 4 * k + 2]) for k in range(4)]
dep = [minus_brems(k, em[:, 2 * k], em[:, 2 * k + 1]) for k in range(4)]

wide = json.load(open(data('wide_window_yield.json')))
ours = {s: [r['area'] for r in wide if r['half'] == HALF and r['sign'] == s] for s in (1, -1)}

xs = np.arange(4)
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.plot(xs - 0.18, dep, '^', color='0.45', ms=5, label='deposited calculation')
ax.plot(xs, ours[1], 'o', color='#1f5fbf', ms=5, label=r'ours, $\kappa=+1$')
ax.plot(xs, ours[-1], 's', color='#d9822b', ms=4.5, label=r'ours, $\kappa=-1$')
ax.plot(xs + 0.18, meas, 'D', color='k', ms=4.5, label='measured')
ax.set_yscale('log')
ax.set_ylim(3, 900)
ax.set_xticks(xs)
ax.set_xticklabels(['29 nm', '76 nm', '150 nm', '1 mm'])
ax.set_ylabel('line yield (photons/s/nA)')
ax.legend(loc='upper left', fontsize=7)
ax.text(0.93, 0.08, 'b', transform=ax.transAxes, fontweight='bold', fontsize=10)
fig.savefig(figpath('fig_yield.pdf'))
fig.savefig(figpath('fig_yield.png'), dpi=170)
for k, n in enumerate(('29nm', '76nm', '150nm', '1mm')):
    print(n, 'meas %.3g  dep %.3g  plus %.3g  minus %.3g | meas/plus %.2f meas/minus %.2f dep/minus %.2f dep/plus %.2f meas/dep %.2f' % (
        meas[k], dep[k], ours[1][k], ours[-1][k], meas[k] / ours[1][k], meas[k] / ours[-1][k],
        dep[k] / ours[-1][k], dep[k] / ours[1][k], meas[k] / dep[k]))
