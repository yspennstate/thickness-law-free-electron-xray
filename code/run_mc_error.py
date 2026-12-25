"""Relative Monte Carlo standard error at the peak for the runs behind the thickness curves
(4000 electrons per thickness, as in run_thickness_curves.py).
Needs data/thickness_curves.json.  Writes data/mc_error.json."""
import json, warnings, numpy as np, common as cm, mc
from multiprocessing import Pool
from paths import data
warnings.filterwarnings('ignore')


def one(job):
    E, l = job
    _, spec, err = mc.run('graphite', E, l, n_e=4000, sign_cb=1.0)
    k = int(np.argmax(spec))
    return E, l, float(err[k] / spec[k])


if __name__ == '__main__':
    res = json.load(open(data('thickness_curves.json')))
    jobs = [(r['E'], l) for r in res if r['mat'] == 'graphite' and r['var'] == 'sum' and r['E'] in (10, 25, 60, 300)
            for l in r['ls']]
    with Pool(5) as p:
        out = p.map(one, jobs, chunksize=1)
    rel = np.array([x[2] for x in out])
    print('n', len(out), 'max', rel.max(), 'median', np.median(rel))
    for E in (10, 25, 60, 300):
        r = [x[2] for x in out if x[0] == E]
        print(E, 'max', max(r), 'median', np.median(r))
    json.dump(out, open(data('mc_error.json'), 'w'))
