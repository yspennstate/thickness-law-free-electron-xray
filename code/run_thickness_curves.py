"""Saturation flux and fitted length for the twenty energies of Zhai et al., Supp. Fig. 9,
for four choices of the emission amplitude.  Writes data/thickness_curves.json."""
import json, time, warnings, numpy as np, common as cm, mc, theory as th
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
from paths import data
warnings.filterwarnings('ignore')

E_LIST = [10, 12.5, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300]
VARIANTS = {'sum': (1.0, 1.0), 'diff': (-1.0, 1.0), 'pxr': (0.0, 1.0), 'cb': (1.0, 0.0)}


def patched(pxr):
    base = cm.kernel.__wrapped__ if hasattr(cm.kernel, '__wrapped__') else cm.kernel

    def k(cr, vhat, E, sign_cb=1.0, pxr_=pxr):
        return base(cr, vhat, E, sign_cb, pxr_)
    k.__wrapped__ = base
    return k


def one(job):
    mat, var, E = job
    sign_cb, pxr = VARIANTS[var]
    cm.kernel = patched(pxr)
    cr = cm.Crystal(mat)
    L1 = th.L_formula(cr, E, sign_cb=1)[0]
    ls = L1 * np.array([0.03, 0.08, 0.15, 0.25, 0.4, 0.6, 0.8, 1, 1.3, 1.7, 2.3, 3, 4, 5.5, 8, 12])
    I = []
    for l in ls:
        eg, spec, err = mc.run(mat, E, l, n_e=4000, sign_cb=sign_cb)
        I.append(spec.max())
    I = np.array(I)

    def cost(logL):
        f = 1 - np.exp(-ls / np.exp(logL))
        a = f @ I / (f @ f)
        return np.sum((I - a * f) ** 2)

    r = minimize_scalar(cost, bounds=(np.log(L1 / 20), np.log(L1 * 20)), method='bounded')
    Lf = float(np.exp(r.x))
    f = 1 - np.exp(-ls / Lf)
    a = float(f @ I / (f @ f))
    ex = np.polyfit(np.log(ls[1:5]), np.log(I[1:5]), 1)[0]
    return dict(mat=mat, var=var, E=E, L1=float(L1), ls=ls.tolist(), I=I.tolist(), Ifit=a, Lfit=Lf,
                Imax=float(I[-1]), rms=float(np.sqrt(cost(r.x) / len(I)) / a), ex=float(ex))


if __name__ == '__main__':
    t = time.time()
    jobs = [(m, v, E) for m in ('graphite', 'hBN') for v in VARIANTS for E in E_LIST]
    with Pool(5) as p:
        res = p.map(one, jobs, chunksize=1)
    json.dump(res, open(data('thickness_curves.json'), 'w'))
    for m in ('graphite', 'hBN'):
        for v in VARIANTS:
            rr = [r for r in res if r['mat'] == m and r['var'] == v]
            print(m, v, 'Ifit', [round(r['Ifit'], 3) for r in rr])
            print(m, v, 'Lfit', [int(round(r['Lfit'])) for r in rr], 'rms max', max(r['rms'] for r in rr))
    print('L1 graphite', [int(r['L1']) for r in res if r['mat'] == 'graphite' and r['var'] == 'sum'])
    print(time.time() - t)
