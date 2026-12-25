"""Figures: thickness curves, interaction length, local exponent, emission weight and the
ratio of saturation intensities.  Needs data/thickness_curves.json, local_exponent.json and
solver_data.json.  Writes paper/figs/fig_{thickness,length,exponent,weight,amplitude}."""
import json, numpy as np
from paths import data, fig as figpath
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from published_values import E, IS, LNM

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.7, 'lines.linewidth': 1.3, 'legend.frameon': False,
                     'legend.fontsize': 8, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'savefig.bbox': 'tight'})
C = ['#0072B2', '#D55E00', '#009E73', '#7F3C8D', '#666666']
res = json.load(open(data('thickness_curves.json')))
exponent = json.load(open(data('local_exponent.json')))
fd = json.load(open(data('solver_data.json')))


def get(mat, var, key):
    return np.array([r[key] for r in res if r['mat'] == mat and r['var'] == var])


def rec(mat, var, Ev):
    return [r for r in res if r['mat'] == mat and r['var'] == var and r['E'] == Ev][0]


def save(fig, name):
    fig.savefig(figpath(name + '.pdf'))
    fig.savefig(figpath(name + '.png'), dpi=160)
    plt.close(fig)


def tag(ax, s):
    ax.text(0.03, 0.97, s, transform=ax.transAxes, va='top', fontweight='bold', fontsize=10)


# 1 thickness curves ------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.7))
slab = {}
for Ev, l, v in fd['slab']:
    slab.setdefault(Ev, []).append((l, v))
for ax, Ev, s in zip(axs.flat, [10, 25, 60, 300], 'abcd'):
    r = rec('graphite', 'sum', Ev)
    ls, I = np.array(r['ls']), np.array(r['I'])
    x = np.geomspace(ls[0], ls[-1], 300)
    ax.plot(x, r['Ifit'] * (1 - np.exp(-x / r['Lfit'])), color=C[0], label=r'$I_s(1-e^{-l/L})$')
    ax.plot(ls, I, 'o', ms=4, mfc='white', color='k', label='Monte Carlo')
    sp = np.array(sorted(slab[Ev]))
    ax.plot(sp[:, 0], sp[:, 1], 'x', ms=5, color=C[1], label='transport solver')
    ax.axvline(r['Lfit'], color=C[4], lw=0.6, ls=':')
    ax.set_xscale('log')
    ax.set_ylim(0, 1.18 * I.max())
    ax.set_title('%g keV,  $L$ = %s' % (Ev, ('%.0f nm' % r['Lfit']) if r['Lfit'] < 1000 else
                                          ('%.2f $\\mu$m' % (r['Lfit'] / 1000))), fontsize=9)
    tag(ax, s)
for ax in axs[1]:
    ax.set_xlabel('film thickness $l$ (nm)')
for ax in axs[:, 0]:
    ax.set_ylabel('peak intensity (ph/eV/s/nA)')
axs[0, 0].legend(loc='center left', bbox_to_anchor=(0.0, 0.62))
fig.tight_layout()
save(fig, 'fig_thickness')

# 2 interaction length against energy --------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.4), sharex=True,
                        gridspec_kw=dict(height_ratios=[2.4, 1]))
for j, (mat, name) in enumerate([('graphite', 'graphite'), ('hBN', 'h-BN')]):
    ax, bx = axs[0, j], axs[1, j]
    Lf, L1 = get(mat, 'sum', 'Lfit'), get(mat, 'sum', 'L1')
    ax.plot(E, Lf / 1000, color=C[0], label='this work, simulation')
    ax.plot(E, L1 / 1000, '--', color=C[2], label=r'this work, formula $L_1$')
    ax.plot(E, LNM[mat] / 1000, 's', ms=4, mfc='none', color=C[1], label='Zhai et al., Supp. Fig. 9b')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(name, fontsize=9)
    bx.axhspan(0.9, 1.1, color='0.9')
    bx.axhline(1, color='k', lw=0.6)
    bx.plot(E, LNM[mat] / Lf, 's', ms=4, mfc='none', color=C[1])
    bx.set_ylim(0.75, 1.3)
    bx.set_xlabel('beam energy (keV)')
    bx.set_xticks([10, 20, 50, 100, 300])
    bx.set_xticklabels(['10', '20', '50', '100', '300'])
    bx.minorticks_off()
    tag(ax, 'ab'[j])
axs[0, 0].set_ylabel(r'$L$ ($\mu$m)')
axs[1, 0].set_ylabel('published / ours')
axs[0, 0].legend(loc='lower right')
fig.tight_layout()
save(fig, 'fig_length')

# 3 local exponent --------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.6))
xx = np.geomspace(0.02, 20, 300)
ax.plot(xx, xx / np.expm1(xx), color=C[0])
for y, x0 in ((0.75, 0.5503), (0.5, 1.2564)):
    ax.plot([xx[0], x0, x0], [y, y, 0], color=C[4], lw=0.6, ls=':')
ax.text(0.025, 0.77, '3/4 at $l=0.55L$', fontsize=8)
ax.text(0.025, 0.52, '1/2 at $l=1.26L$', fontsize=8)
ax.set_xscale('log')
ax.set_xlim(xx[0], xx[-1])
ax.set_ylim(0, 1.08)
ax.set_xlabel('$l/L$')
ax.set_ylabel(r'$d\ln I/d\ln l$')
ax.text(0.93, 0.93, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)
bx.axvspan(35, 170, color='0.9')
bx.axhline(0.75, color=C[4], lw=0.6, ls=':')
for k, c in (('11', C[0]), ('25', C[1])):
    ls, I = np.array(exponent[k]['ls']), np.array(exponent[k]['I'])
    mid = np.sqrt(ls[1:] * ls[:-1])
    bx.plot(mid, np.diff(np.log(I)) / np.diff(np.log(ls)), color=c, label=k + ' keV')
bx.set_xscale('log')
bx.set_ylim(0, 1.45)
bx.set_xlabel('film thickness $l$ (nm)')
bx.legend(loc='lower left')
bx.text(0.93, 0.93, 'b', transform=bx.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
save(fig, 'fig_exponent')

# 4 mechanism -------------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.6))
for k, c in (('10', C[0]), ('25', C[1]), ('300', C[2])):
    m = fd['mech'][k]
    ax.plot(m['theta'], m['w'], color=c, label=k + ' keV')
    x = np.array(m['x'])
    bx.plot(x, m['phi'], color=c, label=k + ' keV')
    bx.plot(x, np.exp(-x * m['L'] * (m['out'] + m['mu'])) * np.exp(x * m['L'] * m['mu']), ':', color=c, lw=0.9)
ax.set_xlabel(r'angle $\vartheta$ between velocity and beam (deg)')
ax.set_ylabel(r'$w(\vartheta)/w(0)$')
ax.set_xlim(0, 120)
ax.legend()
ax.text(0.45, 0.93, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)
bx.set_xlabel('path length $s/L$')
bx.set_ylabel(r'$\Phi(s)/\Phi(0)$')
bx.set_yscale('log')
bx.set_ylim(0.03, 1.1)
bx.set_xlim(0, 4)
bx.text(0.93, 0.93, 'b', transform=bx.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
save(fig, 'fig_weight')

# 5 saturation flux and the measured points --------------------------------------------
fig, ax = plt.subplots(figsize=(3.3, 2.8))
for var, lab, c, ls_ in (('sum', 'terms added', C[0], '-'), ('diff', 'terms subtracted', C[1], '--')):
    for mat, a in (('graphite', 1.0), ('hBN', 0.45)):
        ax.plot(E, IS[mat] / get(mat, var, 'Ifit'), ls_, color=c, alpha=a,
                marker='o' if mat == 'graphite' else '^', ms=3.5,
                label='%s, %s' % (lab, 'graphite' if mat == 'graphite' else 'h-BN'))
ax.axhline(1, color='k', lw=0.6)
ax.set_xscale('log')
ax.set_xticks([10, 20, 50, 100, 300])
ax.set_xticklabels(['10', '20', '50', '100', '300'])
ax.minorticks_off()
ax.set_ylim(0.3, 2.35)
ax.set_xlabel('beam energy (keV)')
ax.set_ylabel(r'published $I_s$ / simulated $I_s$')
ax.legend(fontsize=6.5, loc='upper left', labelspacing=0.3)
ax.text(0.93, 0.08, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
save(fig, 'fig_amplitude')

# numbers quoted in the text ------------------------------------------------------------
for mat in ('graphite', 'hBN'):
    for var in ('sum', 'diff'):
        q = IS[mat] / get(mat, var, 'Ifit')
        print(mat, var, 'Is ratio', np.nanmin(q).round(2), np.nanmax(q).round(2),
              'L ratio', np.nanmin(LNM[mat] / get(mat, var, 'Lfit')).round(2),
              np.nanmax(LNM[mat] / get(mat, var, 'Lfit')).round(2),
              'median dev', np.nanmedian(np.abs(LNM[mat] / get(mat, var, 'Lfit') - 1)).round(3))
    q = get(mat, 'sum', 'L1') / get(mat, 'sum', 'Lfit')
    print(mat, 'L1/Lfit', q.min().round(2), q.max().round(2), 'rms of exp fit', get(mat, 'sum', 'rms').max())
    print(mat, 'sum/diff Is', (get(mat, 'sum', 'Ifit') / get(mat, 'diff', 'Ifit')).round(2))
    print(mat, 'sum/diff L', (get(mat, 'sum', 'Lfit') / get(mat, 'diff', 'Lfit')).round(3))
for k, m in fd['mech'].items():
    print('coeff min', k, m['coeff_min'], 'L', m['L'])
r = {(a, round(b, 3)): c for a, b, c in fd['slab']}
dev = []
for rr in res:
    if rr['mat'] == 'graphite' and rr['var'] == 'sum' and rr['E'] in (10, 25, 60, 300):
        for l, I in zip(rr['ls'], rr['I']):
            if (rr['E'], round(l, 3)) in r:
                dev.append(abs(r[(rr['E'], round(l, 3))] / I - 1))
print('solver vs MC: max', max(dev), 'median', np.median(dev), len(dev))
