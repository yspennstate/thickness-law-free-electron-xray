"""Test of the reduction theorem (bound) and the spectra.  Needs data/bound_check.json.
Writes paper/figs/fig_{bound,spectra}."""
import json, numpy as np
from paths import data, fig as figpath
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.7, 'lines.linewidth': 1.3, 'legend.frameon': False,
                     'legend.fontsize': 8, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'savefig.bbox': 'tight'})
C = ['#0072B2', '#D55E00', '#009E73', '#7F3C8D']
d = json.load(open(data('bound_check.json')))


def save(fig, name):
    fig.savefig(figpath(name + '.pdf'))
    fig.savefig(figpath(name + '.png'), dpi=160)
    plt.close(fig)


fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.8))
for E, c, m in ((25.0, C[0], 'o'), (100.0, C[1], 's')):
    r = sorted([x for x in d['check'] if x['E'] == E], key=lambda x: x['l'])
    l = np.array([x['l'] for x in r])
    mc = np.array([x['mc'] for x in r])
    pa = np.array([x['path'] for x in r])
    df = np.abs([x['diff'] for x in r])
    er = np.array([x['err'] for x in r])
    bd = np.array([x['bound'] for x in r])
    ax.plot(l, pa, color=c, label='%g keV, path integral' % E)
    ax.plot(l, mc, m, color=c, ms=4, mfc='white', label='%g keV, flight sum' % E)
    bx.plot(l, bd, color=c, label='%g keV, bound' % E)
    bx.errorbar(l, df, yerr=er, fmt=m, color=c, ms=4, mfc='white', capsize=1.5, label='%g keV, difference' % E)
    print('E', E, 'max |diff|/bound', float((df / bd).max()), 'max rel diff', float((df / mc).max()),
          'rel diff at l=1600', float(df[-1] / mc[-1]), 'bound/path at 1600', float(bd[-1] / pa[-1]))
for a in (ax, bx):
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_xlabel('film thickness $l$ (nm)')
ax.set_ylabel('intensity (ph/eV/s/nA)')
bx.set_ylabel('intensity (ph/eV/s/nA)')
ax.legend(loc='upper left', fontsize=7)
bx.set_ylim(top=bx.get_ylim()[1] * 30)
bx.legend(loc='upper left', fontsize=7)
ax.text(0.93, 0.06, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)
bx.text(0.93, 0.91, 'b', transform=bx.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
save(fig, 'fig_bound')

fig, ax = plt.subplots(figsize=(6.4, 3.0))
for s, c in zip(d['spectra'], C):
    e = np.array(s['e'])
    lab = ('%g nm' % s['l']) if s['l'] < 1000 else ('%g $\\mu$m' % (s['l'] / 1000))
    ax.plot(e, s['slab'], color=c, label=lab)
    ax.plot(e, s['mc'], 'o', ms=2.6, color=c, mfc='white')
    a, b = np.array(s['mc']), np.array(s['slab'])
    print('spectrum l', s['l'], 'peak mc', a.max(), 'peak slab', b.max(), 'max abs dev / peak',
          np.abs(a - b).max() / a.max())
ax.set_xlabel('photon energy (eV)')
ax.set_ylabel('intensity (ph/eV/s/nA)')
ax.legend(title='thickness', fontsize=8)
fig.tight_layout()
save(fig, 'fig_spectra')
