"""Convergence checks and the local exponent over the 35-170 nm window.
Writes data/local_exponent.json."""
import json, warnings, numpy as np, common as cm, mc, theory as th
from paths import data
warnings.filterwarnings('ignore')

cr = cm.Crystal('graphite')
ep = cm.e_peak(cr, 25)
for l in (29, 150, 2000):
    for loss in (False, True):
        eg = ep + np.arange(-30.0, 11.0, 5.0)
        e, I, err = mc.run('graphite', 25, l, n_e=40000, e_grid=eg, loss=loss)
        e2, S = th.slab(cr, 25, l, e_grid=eg, loss=loss, nz=200, nmu=128)
        ser = [th.series(cr, 25, [l], loss=loss, e0=x)[0] for x in eg[::2]]
        print('l', l, 'loss', loss, 'mc', np.round(I, 3), '\n   slab', np.round(S, 3), '\n   series(e0 even)', np.round(ser, 3), flush=True)

print('exponent check')
out = {}
for E in (11, 12, 25):
    ls = np.geomspace(5, 2000, 27)
    I = []
    for l in np.r_[ls, 35, 89, 123, 170]:
        e, spec, err = mc.run('graphite', E, l, n_e=40000, e_grid=cm.e_peak(cr, E) + np.arange(-40.0, 16.0, 4.0))
        I.append(float(spec.max()))
    I = np.array(I)
    at = I[-4:]
    lm = np.log([35, 89, 123, 170])
    out[E] = dict(ls=ls.tolist(), I=I[:-4].tolist(), at=at.tolist())
    print(E, 'I at 35,89,123,170', np.round(at, 4), 'secant', np.log(at[-1] / at[0]) / (lm[-1] - lm[0]),
          'lsq', np.polyfit(lm, np.log(at), 1)[0], flush=True)
json.dump(out, open(data('local_exponent.json'), 'w'))
