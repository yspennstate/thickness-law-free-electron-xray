"""Unbroadened segment-sum spectrum in photon-energy bins.

Transport as in mc.run.  Each flight contributes the exact integral of its sinc^2 line over every bin,
and the photons of a bin are attenuated with the absorption coefficient at the energy of that bin.
"""
import numpy as np
from scipy.special import sici

import common as cm
import mc

SC = cm.OMEGA_DET * cm.E_PER_NA


def G(x):
    """int_0^x sin^2 t / t^2 dt"""
    s = np.where(x == 0, 0.0, np.sin(x) ** 2 / np.where(x == 0, 1.0, x))
    return sici(2 * x)[0] - s


def binned(cr, E0, thickness, n_e, seed, sign_cb, edges):
    """photons / s / nA into the detector in each bin of `edges` (eV)"""
    mid = 0.5 * (edges[1:] + edges[:-1])
    mub = np.array([cr.mu(max(e, 1.0)) for e in mid])
    nz = cm.nhat() @ cr.ghat
    smax = cm.path_end(cr, E0)
    stab, Etab = cm.csda_table(cr, E0, smax)
    z_dead = 14.0 * abs(nz) / mub.min()
    rng = np.random.default_rng(seed)
    total = np.zeros(mid.size)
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
        amp = pref * 2 * T / fac
        for a in range(0, om_e.size, 2000):
            b = a + 2000
            g = G((edges[None, :] - om_e[a:b, None]) * k[a:b, None])
            att = np.exp(-np.outer(zm[a:b], mub) / abs(nz))
            total += amp[a:b] @ (np.diff(g, axis=1) * att)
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
    return total / n_e * SC


def window_sum(mid, spec, centre, half):
    """sum over bins within `half` of `centre`, the two end bins (centred on the limits) at weight 1/2"""
    d = np.abs(mid - centre)
    w = np.where(d < half - 1e-6, 1.0, np.where(d <= half + 1e-6, 0.5, 0.0))
    return float(w @ spec)
