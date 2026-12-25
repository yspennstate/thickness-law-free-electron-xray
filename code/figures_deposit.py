"""Comparison with the deposited data of Zhai et al.

Usage: python3 figures_deposit.py WORK   (WORK is written by convert_deposit.py)
Needs data/hbn_flux.json, deposit_graphite.json and deposit_sharp_peak.json.
Writes paper/figs/fig_deposit and prints the ratios and lengths quoted in the text."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from paths import data, fig as figpath

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.7, 'lines.linewidth': 1.3, 'legend.frameon': False,
                     'legend.fontsize': 8, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'savefig.bbox': 'tight'})
C = ['#0072B2', '#D55E00', '#009E73', '#7F3C8D']
flux = json.load(open(data('hbn_flux.json')))
graphite = json.load(open(data('deposit_graphite.json')))
sharp = json.load(open(data('deposit_sharp_peak.json')))

# deposited values, read from the files of the dataset
work = sys.argv[1]
sheets = json.load(open(os.path.join(work, 'sheets.json')))
pub4a = {side: {float(r[0]): float(r[1]) for r in sheets['fig4a_%s.xlsx' % side][1:] if r[0] and r[1]}
         for side in ('left', 'right')}
pub3d = {float(r[0]): float(r[1]) for r in sheets['fig3d.xlsx'][1:]}
pub3c = {float(r[0]): float(r[1]) for r in sheets['fig3c.xlsx'][1:13]}
inset = {}
with open(os.path.join(work, 'files', 'fig3a_inset.tab'), encoding='utf-8') as f:
    for line in f.read().splitlines()[1:]:
        p = line.split('\t')
        if len(p) > 1 and p[0].strip():
            inset[float(p[0])] = float(p[1])
for r in flux:
    r['pub'] = pub4a[r['panel']][float(r['x'])]
for r in graphite['inset']:
    r['pub'] = inset[r['l']]
for r in sharp['f3d']:
    r['pub'] = pub3d[r['l']]
for r in sharp['f3c']:
    r['pub'] = pub3c[float(r['kev'])]


def save(fig, name):
    fig.savefig(figpath(name + '.pdf'))
    fig.savefig(figpath(name + '.png'), dpi=160)
    plt.close(fig)


fig, ax = plt.subplots(2, 3, figsize=(6.5, 4.1), gridspec_kw={'height_ratios': [2.2, 1]},
                       sharex='col')
panels = []
for side, key, title, xl, scale in (('right', 'x', '(a) h-BN, 300 keV, 10 eV band', 'film thickness $l$ (nm)', 1e9),
                                    ('left', 'x', '(b) h-BN, 2 mm, 10 eV band', 'beam energy (keV)', 1)):
    rows = [r for r in flux if r['panel'] == side]
    x = sorted({r[key] for r in rows})
    panels.append((title, xl, [v * scale for v in x],
                   [next(r['pub'] for r in rows if r[key] == v) for v in x],
                   {s: [next(r['peak'] for r in rows if r[key] == v and r['sign'] == s) for v in x] for s in (1, -1)}))
ins = graphite['inset']
x = sorted({r['l'] for r in ins})
panels.append(('(c) graphite, 25 keV, peak', 'film thickness $l$ (nm)', [v * 1e9 for v in x],
               [next(r['pub'] for r in ins if r['l'] == v) for v in x],
               {s: [next(r['eds'] for r in ins if r['l'] == v and r['sign'] == s) for v in x] for s in (1, -1)}))

for k, (title, xl, xs, pub, ours) in enumerate(panels):
    a, b = ax[0, k], ax[1, k]
    a.plot(xs, pub, 's', color='k', ms=3.2, mfc='white', label='deposited')
    a.plot(xs, ours[1], color=C[0], label=r'$\kappa=+1$')
    a.plot(xs, ours[-1], color=C[1], ls='--', label=r'$\kappa=-1$')
    for s, c, ls in ((1, C[0], '-'), (-1, C[1], '--')):
        b.plot(xs, np.array(pub) / np.array(ours[s]), color=c, ls=ls)
    b.axhline(1.0, color='k', lw=0.7)
    b.axhspan(0.9, 1.1, color='0.88', zorder=0)
    for q in (a, b):
        q.set_xscale('log')
    a.set_yscale('log')
    a.set_title(title, fontsize=8.5)
    b.set_xlabel(xl)
    b.set_ylim(0.3, 1.8)
    b.set_yticks([0.5, 1.0, 1.5])
ax[0, 0].set_ylabel('flux (ph/s/nA)')
ax[0, 2].set_ylabel('peak (ph/eV/s/nA)')
ax[1, 0].set_ylabel('deposited / ours')
ax[0, 0].legend(loc='lower right', fontsize=7)
ax[0, 1].yaxis.set_major_locator(FixedLocator([10, 20, 30, 50]))
ax[0, 1].yaxis.set_major_formatter(ScalarFormatter())
ax[0, 1].yaxis.set_minor_formatter(NullFormatter())
fig.tight_layout(w_pad=0.6, h_pad=0.4)
save(fig, 'fig_deposit')
for name, (title, xl, xs, pub, ours) in zip('abc', panels):
    for s in (1, -1):
        r = np.array(pub) / np.array(ours[s])
        print(name, s, ' '.join('%g:%.3f' % (a, b) for a, b in zip(xs, r)))

# panel c: secant exponents between neighbouring thicknesses
_, _, xs, pub, ours = panels[2]
sec = lambda y: np.diff(np.log(y)) / np.diff(np.log(xs))
print('secant exponents, deposited minus ours (kappa=-1):', np.round(sec(pub) - sec(ours[-1]), 3))
# graphite at 300 keV against thickness and 2 mm against energy: peak per eV, no broadening
for key, var in (('f3d', 'l'), ('f3c', 'kev')):
    for r in sharp[key]:
        if r['sign'] == -1:
            print(key, '%g' % r[var], 'deposited/ours %.3f' % (r['pub'] / r['sharp']))
# interaction lengths with the detector-broadened peak and with a 10 eV window, nm
for key, v in graphite['lengths'].items():
    print('lengths', key, ' '.join('%s=%.0f' % (a, b) for a, b in v.items()))
