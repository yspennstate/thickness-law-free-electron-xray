"""Deterministic transport solver at a few thicknesses, and the emission weight and its decay
along the path.  Needs data/thickness_curves.json.  Writes data/solver_data.json."""
import json, warnings, numpy as np
from paths import data
import common as cm, theory as th
from multiprocessing import Pool
warnings.filterwarnings('ignore')

ENERGIES = [10, 25, 60, 300]


def slab_point(job):
    E, l = job
    cr = cm.Crystal('graphite')
    eg = cm.e_peak(cr, E) + np.arange(-60.0, 21.0, 5.0)
    eg, S = th.slab(cr, E, l, e_grid=eg, nz=160, nmu=96)
    return E, l, float(S.max())


if __name__ == '__main__':
    res = json.load(open(data('thickness_curves.json')))
    jobs = []
    for r in res:
        if r['mat'] == 'graphite' and r['var'] == 'sum' and r['E'] in ENERGIES:
            jobs += [(r['E'], r['ls'][i]) for i in (1, 3, 5, 7, 9, 11, 13)]
    with Pool(5) as p:
        slab = p.map(slab_point, jobs, chunksize=1)
    cr = cm.Crystal('graphite')
    mech = {}
    for E in (10, 25, 300):
        lmax = 300
        W = th.window(cr, E, lmax=lmax, nfine=1200)
        nu, pl, tot = th.scatter_coeffs(cr, E, lmax)
        L = [r['Lfit'] for r in res if r['mat'] == 'graphite' and r['var'] == 'sum' and r['E'] == E][0]
        x = np.linspace(0, 5, 201)
        fac = (2 * np.arange(lmax + 1) + 1) / 2
        phi = np.exp(-np.outer(x * L, nu)) @ (fac * W['wl']) / W['w0']
        phi[0] = 1
        order = np.argsort(W['th'])
        _, out, mup, w0 = th.L_formula(cr, E)
        mech[E] = dict(theta=np.degrees(W['th'][order]).tolist(), w=(W['w'][order] / W['w0']).tolist(),
                       x=x.tolist(), phi=phi.tolist(), L=L, out=float(out), mu=float(mup),
                       coeff_min=float(np.min(fac * W['wl'] / W['w0'])))
    json.dump(dict(slab=slab, mech=mech), open(data('solver_data.json'), 'w'))
    print('done', len(slab))
