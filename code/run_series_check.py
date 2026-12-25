"""The closed-form path-length series against the Monte Carlo at all energies.
Needs data/thickness_curves.json.  Writes data/series_vs_mc.json."""
import json, warnings, numpy as np, common as cm, theory as th
from multiprocessing import Pool
from scipy.optimize import curve_fit
from paths import data
warnings.filterwarnings('ignore')


def one(r):
    cr = cm.Crystal(r['mat'])
    ls = np.array(r['ls'])
    ep = cm.e_peak(cr, r['E'])
    I = np.array([th.series(cr, r['E'], ls, loss=True, e0=ep + d) for d in (-10, -5, 0, 5)]).max(0)
    p, _ = curve_fit(lambda x, a, b: a * (1 - np.exp(-x / b)), ls, I, p0=(I[-1], r['Lfit']))
    q = np.array(r['I']) / I
    return dict(mat=r['mat'], E=r['E'], I=I.tolist(), Is=float(p[0]), L=float(p[1]),
                maxdev=float(np.abs(q - 1).max()), Lratio=float(p[1] / r['Lfit']), Isratio=float(p[0] / r['Ifit']))


if __name__ == '__main__':
    res = [r for r in json.load(open(data('thickness_curves.json'))) if r['var'] == 'sum']
    with Pool(4) as pool:
        out = pool.map(one, res, chunksize=1)
    json.dump(out, open(data('series_vs_mc.json'), 'w'))
    for o in out:
        print(o['mat'], o['E'], 'maxdev %.3f Lratio %.3f Isratio %.3f' % (o['maxdev'], o['Lratio'], o['Isratio']))
