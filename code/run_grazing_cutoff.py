"""Sensitivity to the cut-off on flights nearly parallel to the layers (|cos| < muc).
Writes data/grazing_cutoff.json."""
import json, warnings, numpy as np, common as cm, theory as th, mc
from multiprocessing import Pool
from paths import data
warnings.filterwarnings('ignore')
_orig = cm.kernel


def set_cut(muc):
    def k(cr, vh, E, sign_cb=1.0, pxr=1.0):
        om, A2 = _orig(cr, vh, E, sign_cb, pxr)
        if muc > 0:
            t = np.clip((np.abs(vh[..., 2]) - muc / 2) / (muc / 2), 0, 1)
            A2 = A2 * t * t * (3 - 2 * t)
        return om, A2
    cm.kernel = k


def ser(job):
    E, muc = job
    set_cut(muc)
    cr = cm.Crystal('graphite')
    ls = np.geomspace(10, 20000, 30)
    ep = cm.e_peak(cr, E)
    I = np.array([th.series(cr, E, ls, loss=True, e0=ep + d) for d in (-10, -5, 0, 5)]).max(0)
    return E, muc, I.tolist()


def sim(muc):
    set_cut(muc)
    cr = cm.Crystal('graphite')
    ep = cm.e_peak(cr, 25.0)
    out = []
    for l in (76.0, 459.0, 3000.0):
        _, I, err = mc.run('graphite', 25.0, l, n_e=20000, seed=5, e_grid=np.array([ep - 5, ep]))
        out.append((l, I.tolist(), err.tolist()))
    return muc, out


if __name__ == '__main__':
    with Pool(9) as pool:
        S = pool.map(ser, [(E, m) for E in (10.0, 25.0, 300.0) for m in (1e-6, 0.01, 0.03)], chunksize=1)
        M = pool.map(sim, [0.0, 0.03], chunksize=1)
    base = {E: np.array(I) for E, m, I in S if m == 1e-6}
    for E, m, I in S:
        print('series E=%g muc=%g max rel change from muc=1e-6: %.4f' % (E, m, np.abs(np.array(I) / base[E] - 1).max()))
    for (l, a, ea), (_, b, eb) in zip(M[0][1], M[1][1]):
        print('mc l=%g: no cut %s cut 0.03 %s rel change %.4f' % (l, a, b, max(abs(np.array(b) / np.array(a) - 1))))
    json.dump(dict(series=S, mc=M), open(data('grazing_cutoff.json'), 'w'))
