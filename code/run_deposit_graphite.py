"""Comparison with the data deposited by Zhai et al. (DR-NTU doi 10.21979/N9/WZAMZ0),
with both relative signs of the two amplitudes.

window yield : unbroadened segment sum integrated over e0 +- 5 eV (exact sinc^2 integral per flight)
eds yield    : peak of the segment sum convolved with the detector Gaussian

Usage: python3 run_deposit_graphite.py WORK/sheets.json OUT.json
(WORK is written by convert_deposit.py)
"""
import json
import sys
import time
import numpy as np
from scipy.special import sici
import common as cm
import mc
import theory as th

HALF = 5.0                    # eV, half of the 10 eV window
SC = cm.OMEGA_DET * cm.E_PER_NA


def G(x):
    """antiderivative of sin^2 x / x^2"""
    s = np.where(x == 0, 0.0, np.sin(x) ** 2 / np.where(x == 0, 1.0, x))
    return sici(2 * x)[0] - s


def run_window(material, E0, thickness, n_e=4000, seed=1, sign_cb=1.0, tilt=None):
    """photons / s / nA into the detector within e0 +- HALF (same transport as mc.run)"""
    cr = cm.Crystal(material)
    if tilt is not None:
        t_, p_ = np.radians(tilt)
        cr.ghat = np.array([np.sin(t_) * np.cos(p_), np.sin(t_) * np.sin(p_), np.cos(t_)])
    e0 = cm.e_peak(cr, E0) * cr.ghat[2]
    mu0 = cr.mu(e0)
    nz = cm.nhat() @ cr.ghat
    smax = cm.path_end(cr, E0)
    stab, Etab = cm.csda_table(cr, E0, smax)
    z_dead = 14.0 * abs(nz) / mu0
    rng = np.random.default_rng(seed)
    per = np.zeros(n_e)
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
        pref = cm.ALPHA * om * A2 / (4 * np.pi ** 2 * cm.C_NM ** 2)
        k = fac * T / (2 * cm.HBAR)
        val = pref * 2 * T / fac * (G((e0 + HALF - om_e) * k) - G((e0 - HALF - om_e) * k))
        per[ident] += val * np.exp(-zm * mu0 / abs(nz))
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
    return per.mean() * SC, per.std() / np.sqrt(n_e) * SC


def eds_peak(material, E0, thickness, sign_cb, n_e=4000, tilt=None, spectrum=False):
    cr = cm.Crystal(material)
    g3 = 1.0
    if tilt is not None:
        g3 = np.cos(np.radians(tilt[0]))
    e0 = cm.e_peak(cr, E0) * g3
    grid = e0 + np.arange(-60.0, 61.0, 5.0)
    e, I, err = mc.run(material, E0, thickness, n_e=n_e, e_grid=grid, sign_cb=sign_cb, tilt=tilt,
                       batch=4000)
    j = int(np.argmax(I))
    if spectrum:
        return float(I[j]), float(err[j]), e.tolist(), I.tolist()
    return float(I[j]), float(err[j])


def rate_window(cr, E, mu_nodes, e0, sign_cb, nphi=720):
    """window yield per unit path at constant energy, collision-broadened line, azimuth average"""
    phi = (np.arange(nphi // 2) + 0.5) * np.pi / (nphi // 2)
    mu_nodes = np.atleast_1d(mu_nodes)
    st = np.sqrt(1 - mu_nodes ** 2)
    vh = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)),
                   np.repeat(mu_nodes[:, None], phi.size, 1)], axis=-1).reshape(-1, 3)
    om_e, A2 = cm.kernel(cr, vh, E, sign_cb)
    beta = cm.kinematics(E)[0]
    fac = 1 - beta * (vh @ cm.nhat())
    v = beta * cm.C_NM
    hw = cm.HBAR * v * sum(x[0] for x in cr.elastic(E)) / fac
    frac = (np.arctan((e0 + HALF - om_e) / hw) - np.arctan((e0 - HALF - om_e) / hw)) / np.pi
    val = cm.ALPHA * (om_e / cm.HBAR) * A2 / (4 * np.pi ** 2 * cm.C_NM ** 2) * 2 * np.pi / fac * frac / v
    return val.reshape(mu_nodes.size, phi.size).mean(1)


def lengths_window(cr, E, sign_cb):
    """L_s, L_1 (nm) for the 10 eV window"""
    e0 = cm.e_peak(cr, E)
    w0 = rate_window(cr, E, np.array([1.0]), e0, sign_cb, 4)[0]
    x, wq = np.polynomial.legendre.leggauss(400)
    out = 0.0
    for inv, al in cr.elastic(E):
        lo, hi = np.log(al), np.log(1 + al)
        y = lo + (x + 1) / 2 * (hi - lo)
        s = np.exp(y) - al
        wy = wq * (hi - lo) / 2 * al * (1 + al) / (s + al)
        w = rate_window(cr, E, 1 - 2 * s, e0, sign_cb, 720)
        out += inv * np.sum(wy * (1 - w / w0))
    mu = cr.mu(e0) / abs(cm.nhat()[2])
    return float(1 / out), float(1 / (out + mu))


def main(dep, outname):
    S = json.load(open(dep))
    out = {}
    t0 = time.time()

    def save(msg):
        keep = {k: ([{a: b for a, b in r.items() if a != "pub"} for r in v] if isinstance(v, list) else v)
                for k, v in out.items() if not k.startswith("pub")}
        json.dump(keep, open(outname, "w"))
        print(msg, "  [%.0f s]" % (time.time() - t0), flush=True)

    cr = cm.Crystal("graphite")
    # narrow window against detector broadening: lengths
    out["lengths"] = {}
    for kev in (25, 300):
        E = float(kev)                      # energies are in keV throughout
        for sg in (1, -1):
            Lf, out_rate, mu, _ = th.L_formula(cr, E, sign_cb=float(sg))
            Ls, L1 = lengths_window(cr, E, float(sg))
            out["lengths"]["%d_%d" % (kev, sg)] = dict(eds_Ls=1 / out_rate, eds_L1=Lf, win_Ls=Ls, win_L1=L1)
            save("lengths %d keV sign %+d: %s" % (kev, sg, out["lengths"]["%d_%d" % (kev, sg)]))

    r3d = S["fig3d.xlsx"][1:]
    pub3d = {float(r[0]): float(r[1]) for r in r3d}
    r3c = S["fig3c.xlsx"][1:13]
    pub3c = {float(r[0]): float(r[1]) for r in r3c}
    out["pub3d"] = sorted(pub3d.items())
    out["pub3c"] = sorted(pub3c.items())
    # Fig 3d: 300 keV against thickness
    out["f3d"] = []
    for l in (2e-8, 3e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 1e-5, 1e-4, 2e-3):
        key = min(pub3d, key=lambda t: abs(np.log(t / l)))
        for sg in (1, -1):
            w, we = run_window("graphite", 300.0, key * 1e9, sign_cb=float(sg))
            p, pe = eds_peak("graphite", 300.0, key * 1e9, float(sg))
            out["f3d"].append(dict(l=key, sign=sg, win=w, win_err=we, eds=p, eds_err=pe, pub=pub3d[key]))
            save("3d l=%.2g sign %+d  window %.5g  eds %.5g  deposited %.5g" % (key, sg, w, p, pub3d[key]))
    # Fig 3c: 2 mm against energy
    out["f3c"] = []
    for kev in (10, 20, 30, 50, 100, 200, 300):
        for sg in (1, -1):
            w, we = run_window("graphite", float(kev), 2e6, sign_cb=float(sg))
            p, pe = eds_peak("graphite", float(kev), 2e6, float(sg))
            out["f3c"].append(dict(kev=kev, sign=sg, win=w, win_err=we, eds=p, eds_err=pe, pub=pub3c[float(kev)]))
            save("3c %d keV sign %+d  window %.5g  eds %.5g  deposited %.5g" % (kev, sg, w, p, pub3c[float(kev)]))
    # Fig 3a inset: 25 keV against thickness (EDS peak)
    L = open(dep.replace("sheets.json", "files/fig3a_inset.tab"), encoding="utf-8").read().splitlines()[1:]
    inset = {}
    for line in L:
        p = line.split("\t")
        if len(p) > 1 and p[0].strip():
            inset[float(p[0])] = float(p[1])
    out["inset"] = []
    out["pub_inset"] = sorted(inset.items())
    for l in (3e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 1e-5):
        key = min(inset, key=lambda t: abs(np.log(t / l)))
        for sg in (1, -1):
            p, pe = eds_peak("graphite", 25.0, key * 1e9, float(sg), n_e=20000)
            out["inset"].append(dict(l=key, sign=sg, eds=p, eds_err=pe, pub=inset[key]))
            save("inset l=%.2g sign %+d  eds %.5g  deposited %.5g" % (key, sg, p, inset[key]))
    # Fig 3a spectra with the sample tilts
    out["spec"] = []
    # one tilt per sample, Supplementary Table 4
    for l, tilt in ((29.0, (9.5, 120)), (76.0, (13.0, 120)), (150.0, (6.5, 180)), (1e6, (9.5, 40))):
        for sg in (1, -1):
            p, pe, e, I = eds_peak("graphite", 25.0, l, float(sg), n_e=40000, tilt=tilt, spectrum=True)
            out["spec"].append(dict(l=l, sign=sg, tilt=tilt, peak=p, err=pe, e=e, I=I))
            save("spectrum l=%g sign %+d  peak %.5g" % (l, sg, p))
    save("DONE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
