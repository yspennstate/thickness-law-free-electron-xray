"""Figures: sample electron paths coloured by their emission weight, the map of the local
thickness exponent over beam energy and film thickness, and the best beam energy.
Needs data/solver_data.json and data/thickness_curves.json.
Writes paper/figs/fig_{paths,map,design}."""
import json, warnings, numpy as np
from paths import data, fig as figpath
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from multiprocessing import Pool
import common as cm, mc, theory as th
warnings.filterwarnings('ignore')

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.7, 'savefig.bbox': 'tight'})


def paths(E0=25.0, n=120, seed=7):
    cr = cm.Crystal('graphite')
    rng = np.random.default_rng(seed)
    stab, Etab = cm.csda_table(cr, E0, 0.9 * E0 / cr.stopping(E0))
    m = json.load(open(data('solver_data.json')))['mech']['25']
    theta, w = np.array(m['theta']), np.array(m['w'])
    segs, col = [], []
    for _ in range(n):
        r = np.zeros(3)
        v = np.array([[0.0, 0.0, 1.0]])
        s = 0.0
        while s < 3000:
            E = np.interp(s, stab, Etab)
            (inv, al), = cr.elastic(E)
            t = rng.exponential(1 / inv)
            new = r + v[0] * t
            if new[2] < 0:
                t = r[2] / -v[0, 2]
                new = r + v[0] * t
            segs.append([(r[0], r[2]), (new[0], new[2])])
            col.append(np.interp(np.degrees(np.arccos(np.clip(v[0, 2], -1, 1))), theta, w))
            if new[2] <= 1e-9:
                break
            r, s = new, s + t
            v = mc.scatter(rng, v, al)
    return np.array(segs), np.array(col), m['L']


OFFS = np.arange(-20.0, 3.0, 2.0)


def column(E):
    cr = cm.Crystal('graphite')
    ls = np.geomspace(5, 2e4, 240)
    # I(l) is the maximum over the photon energy; losses move the peak below the resonance at the beam energy
    e_res = cm.e_peak(cr, E)
    I = np.max([th.series(cr, E, ls, loss=True, ns=900, e0=e_res + off) for off in OFFS], axis=0)
    return E, np.gradient(np.log(I), np.log(ls)).tolist(), np.asarray(I).tolist()


if __name__ == '__main__':
    segs, col, L = paths()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    lc = LineCollection(segs[:, :, :], array=np.clip(col, 0, 1), cmap='inferno_r', linewidths=0.6)
    lc.set_clim(0, 1)
    ax.add_collection(lc)
    ax.set_xlim(-1100, 1100)
    ax.set_ylim(1500, -40)
    ax.set_aspect('auto')
    ax.axhline(0, color='k', lw=0.8)
    ax.axhline(L, color='0.3', lw=0.8, ls='--')
    ax.text(1070, L - 25, '$l=L$', ha='right', fontsize=9)
    ax.annotate('', xy=(0, 0), xytext=(0, -40), arrowprops=dict(arrowstyle='->', color='k'))
    ax.set_xlabel('lateral position (nm)')
    ax.set_ylabel('depth (nm)')
    cb = fig.colorbar(lc, ax=ax, pad=0.015)
    cb.set_label(r'emission weight $w(\vartheta)/w(0)$')
    fig.savefig(figpath('fig_paths.pdf'))
    fig.savefig(figpath('fig_paths.png'), dpi=170)
    plt.close(fig)

    Es = np.geomspace(10, 300, 30)
    with Pool(6) as p:
        cols = p.map(column, Es, chunksize=1)
    ls = np.geomspace(5, 2e4, 240)
    Z = np.array([c[1] for c in cols]).T
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    pc = ax.pcolormesh(Es, ls, np.clip(Z, 0, 1), cmap='viridis', shading='gouraud', vmin=0, vmax=1, rasterized=True)
    cs = ax.contour(Es, ls, Z, levels=[0.25, 0.5, 0.75, 0.9], colors='w', linewidths=0.9)
    ax.clabel(cs, fmt='%g', fontsize=8)
    res = [r for r in json.load(open(data('thickness_curves.json'))) if r['var'] == 'sum' and r['mat'] == 'graphite']
    ax.plot([r['E'] for r in res], [r['Lfit'] for r in res], color='k', lw=1.4, ls='--')
    ax.text(150, 5200, '$L(E)$', fontsize=9)
    ax.plot([11, 11, 12, 12, 11], [35, 170, 170, 35, 35], color='r', lw=1.2)
    ax.plot([25] * 3, [29, 76, 150], 'o', ms=4, mfc='none', color='r')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([10, 20, 50, 100, 300])
    ax.set_xticklabels(['10', '20', '50', '100', '300'])
    ax.minorticks_off()
    ax.set_xlabel('beam energy (keV)')
    ax.set_ylabel('film thickness $l$ (nm)')
    cb = fig.colorbar(pc, ax=ax, pad=0.015)
    cb.set_label(r'local exponent $d\ln I/d\ln l$')
    fig.savefig(figpath('fig_map.pdf'))
    fig.savefig(figpath('fig_map.png'), dpi=170)
    plt.close(fig)
    z = dict(zip(np.round(Es, 1), Z.T))
    for E in Es[[0, 8, 29]]:
        c = Z[:, list(Es).index(E)]
        for q in (0.75, 0.5):
            print('E %.0f exponent %.2f at l = %.0f nm' % (E, q, np.interp(-q, -c, ls)))

    # intensity over beam energy and thickness, and the best energy at each thickness
    II = np.array([c[2] for c in cols]).T                    # (thickness, energy)
    lE = np.log(Es)
    best = np.empty(ls.size)
    for i in range(ls.size):
        j = int(np.argmax(II[i]))
        if 0 < j < Es.size - 1:
            a, b, c = II[i, j - 1], II[i, j], II[i, j + 1]
            j_off = 0.5 * (a - c) / (a - 2 * b + c)
            best[i] = np.exp(lE[j] + j_off * (lE[1] - lE[0]))
        else:
            best[i] = Es[j]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.8), gridspec_kw=dict(width_ratios=[1.45, 1]))
    pc = ax.pcolormesh(Es, ls, II, cmap='magma', shading='gouraud', rasterized=True)
    ax.plot(best, ls, color='w', lw=1.4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([10, 20, 50, 100, 300])
    ax.set_xticklabels(['10', '20', '50', '100', '300'])
    ax.minorticks_off()
    ax.set_xlabel('beam energy (keV)')
    ax.set_ylabel('film thickness $l$ (nm)')
    cb = fig.colorbar(pc, ax=ax, pad=0.02)
    cb.set_label('peak intensity (ph/eV/s/nA)')
    bx.plot(ls, best, color='#0072B2')
    bx.set_xscale('log')
    bx.set_yscale('log')
    bx.set_yticks([10, 20, 50])
    bx.set_yticklabels(['10', '20', '50'])
    bx.minorticks_off()
    bx.set_ylim(9, 60)
    bx.set_xlabel('film thickness $l$ (nm)')
    bx.set_ylabel('best beam energy (keV)')
    ax.text(0.04, 0.95, 'a', transform=ax.transAxes, va='top', color='w', fontweight='bold', fontsize=10)
    bx.text(0.04, 0.95, 'b', transform=bx.transAxes, va='top', fontweight='bold', fontsize=10)
    fig.tight_layout()
    fig.savefig(figpath('fig_design.pdf'))
    fig.savefig(figpath('fig_design.png'), dpi=170)
    plt.close(fig)
    for l0 in (30, 100, 300, 1000, 3000, 10000, 20000):
        i = int(np.argmin(np.abs(ls - l0)))
        print('best energy at l=%d nm: %.1f keV, I=%.3f' % (l0, best[i], II[i].max()))
