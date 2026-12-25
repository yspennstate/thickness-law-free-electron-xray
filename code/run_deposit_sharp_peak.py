"""Fig. 3c and 3d of Zhai et al. (graphite): the peak per eV with no detector broadening.

Usage: python3 run_deposit_sharp_peak.py WORK/sheets.json OUT.json
(sheets.json is written by convert_deposit.py)
"""
import json
import sys
import time
import numpy as np
import common as cm
import mc

OFF = np.linspace(-10.0, 10.0, 41)


def run_sharp(material, E0, thickness, n_e=4000, seed=1, sign_cb=1.0):
    """maximum over e0+OFF of the unsmoothed segment sum, photons / eV / s / nA"""
    cr = cm.Crystal(material)
    e0 = cm.e_peak(cr, E0)
    grid = e0 + OFF
    mug = np.array([cr.mu(e) for e in grid])      # absorption at each photon energy
    nz = cm.nhat() @ cr.ghat
    smax = cm.path_end(cr, E0)
    stab, Etab = cm.csda_table(cr, E0, smax)
    z_dead = 14.0 * abs(nz) / mug.min()
    rng = np.random.default_rng(seed)
    total = np.zeros(grid.size)
    ident = np.arange(n_e)
    vhat = np.zeros((n_e, 3))
    vhat[:, 2] = 1.0
    z = np.zeros(n_e)
    s = np.zeros(n_e)
    while ident.size:
        E = np.interp(s, stab, Etab)
        inv = sum(x[0] for x in cr.elastic(E))
        free = rng.exponential(1.0 / inv)
        vz = vhat @ cr.ghat
        with np.errstate(divide="ignore"):
            to_face = np.where(vz > 0, (thickness - z) / np.where(vz > 0, vz, 1),
                               np.where(vz < 0, z / np.where(vz < 0, -vz, 1), np.inf))
        seg = np.minimum(np.minimum(free, to_face), smax - s)
        Em = np.interp(s + seg / 2, stab, Etab)
        zm = z + vz * seg / 2
        om_e, A2 = cm.kernel(cr, vhat, Em, sign_cb)
        beta = cm.kinematics(Em)[0]
        om = om_e / cm.HBAR
        fac = 1 - beta * (vhat @ cm.nhat())
        T = seg / (beta * cm.C_NM)
        amp = cm.ALPHA * om * A2 / (4 * np.pi ** 2 * cm.C_NM ** 2) / cm.HBAR * T ** 2
        x = (grid[None, :] - om_e[:, None]) * (fac * T / (2 * cm.HBAR))[:, None]
        total += amp @ (np.sinc(x / np.pi) ** 2 * np.exp(-np.outer(zm, mug) / abs(nz)))
        z = z + vz * seg
        s = s + seg
        alive = (free < to_face) & (s < smax * 0.999) & (z < z_dead)
        ident, z, s, vhat = ident[alive], z[alive], s[alive], vhat[alive]
        if ident.size:
            el = cr.elastic(np.interp(s, stab, Etab))
            if len(el) > 1:
                probs = np.array([x[0] for x in el])
                probs = probs / probs.sum(0)
                pick = (rng.random(ident.size) > probs[0]).astype(int)
                al = np.choose(pick, [x[1] for x in el])
            else:
                al = el[0][1]
            vhat = mc.scatter(rng, vhat, al)
    total *= cm.OMEGA_DET * cm.E_PER_NA / n_e
    j = int(np.argmax(total))
    return float(total[j]), float(OFF[j]), float(total[20])


def main(dep, outname):
    S = json.load(open(dep))
    pub3d = {float(r[0]): float(r[1]) for r in S["fig3d.xlsx"][1:]}
    pub3c = {float(r[0]): float(r[1]) for r in S["fig3c.xlsx"][1:13]}
    out = {"f3d": [], "f3c": []}
    t0 = time.time()
    for l in (2e-8, 3e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 1e-5, 1e-4, 2e-3):
        key = min(pub3d, key=lambda t: abs(np.log(t / l)))
        for sg in (1, -1):
            p, off, mid = run_sharp("graphite", 300.0, key * 1e9, sign_cb=float(sg))
            out["f3d"].append(dict(l=key, sign=sg, sharp=p, off=off, mid=mid))
            json.dump(out, open(outname, "w"))
            print("3d l=%.2g sign %+d sharp %.5g (at %+.1f eV) deposited %.5g [%.0f s]"
                  % (key, sg, p, off, pub3d[key], time.time() - t0), flush=True)
    for kev in (10, 20, 30, 50, 100, 200, 300):
        for sg in (1, -1):
            p, off, mid = run_sharp("graphite", float(kev), 2e6, sign_cb=float(sg))
            out["f3c"].append(dict(kev=kev, sign=sg, sharp=p, off=off, mid=mid))
            json.dump(out, open(outname, "w"))
            print("3c %d keV sign %+d sharp %.5g (at %+.1f eV) deposited %.5g [%.0f s]"
                  % (kev, sg, p, off, pub3c[float(kev)], time.time() - t0), flush=True)
    print("DONE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
