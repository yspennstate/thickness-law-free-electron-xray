"""Size of the face error term of the reduction theorem: constant energy, no absorption.

Per electron that leaves in direction u* the bound is w(u*) * l_b(u*) at the line centre, with
l_b(u) = sqrt(2/pi) hbar v / (sigma (1 - beta u.n)).  Printed: the mean of the bound over electrons,
expressed as nm of unscattered beam path, and the distribution of l_b(u*) itself.

Usage: python3 run_boundary_length.py MATERIALS ENERGIES THICKNESSES, comma separated, thickness in nm. The 80 cases of the paper are in data/boundary_length.txt.
"""
import numpy as np

import common as cm
import mc


def run(mat, E0, thick, n_e=4000, seed=7, max_coll=400000):
    cr = cm.Crystal(mat)
    ep = cm.e_peak(cr, E0) * cr.ghat[2]
    sig = cm.sigma_det(cr, E0, ep)
    beta = cm.kinematics(E0)[0]
    el = cr.elastic(E0)
    probs = np.array([x[0] for x in el])
    inv = probs.sum()
    al = np.array([x[1] for x in el])
    rng = np.random.default_rng(seed)
    v = np.zeros((n_e, 3))
    v[:, 2] = 1.0
    z = np.zeros(n_e)
    ident = np.arange(n_e)
    uexit = np.full((n_e, 3), np.nan)
    for _ in range(max_coll):
        free = rng.exponential(1.0 / inv, ident.size)
        vz = v @ cr.ghat
        znew = z + vz * free
        out = (znew < 0) | (znew > thick)
        uexit[ident[out]] = v[out]
        ident, v, z = ident[~out], v[~out], znew[~out]
        if not ident.size:
            break
        pick = rng.choice(len(el), ident.size, p=probs / inv)
        v = mc.scatter(rng, v, al[pick])

    def w_lb(u):
        om_e, A2 = cm.kernel(cr, u, E0, 1.0)
        fac = 1 - beta * (u @ cm.nhat())
        return om_e * A2 / fac, np.sqrt(2 / np.pi) * cm.HBAR * beta * cm.C_NM / (sig * fac)

    left = ~np.isnan(uexit[:, 0])
    w, lb = w_lb(uexit[left])
    w0, lb0 = w_lb(np.array([[0.0, 0.0, 1.0]]))
    X = (w * lb).sum() / n_e / w0[0]
    se = np.std(w * lb) / np.sqrt(left.sum()) / w0[0]
    print("%-8s E=%-4g l=%-6g left %.3f  l_b beam %.2f  exit: mean %.2f median %.2f q90 %.2f max %.2f  "
          "bound as beam path %.2f +- %.2f nm" % (mat, E0, thick, left.mean(), lb0[0], lb.mean(),
                                                  np.median(lb), np.quantile(lb, 0.9), lb.max(), X, se), flush=True)


import sys
for mat in sys.argv[1].split(","):
    for E0 in map(float, sys.argv[2].split(",")):
        for thick in map(float, sys.argv[3].split(",")):
            try:
                run(mat, E0, thick)
            except Exception as ex:
                print(mat, E0, thick, "FAILED", type(ex).__name__, ex, flush=True)
