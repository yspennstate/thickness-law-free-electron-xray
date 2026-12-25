"""Transport form of the segment model: Legendre series on the sphere of directions.

window()      azimuthal average of the emission rate per unit path, w(cos theta)
bounds()      L from 1/L = mu' + n * int (1 - w(theta)/w(0)) dsigma
series()      I(l) for the path-length model (depth = path), Goudsmit-Saunderson sum
slab()        I(l) for the true slab: depth, direction and energy, both faces absorbing
"""
import functools
import numpy as np
import common as cm

SC = cm.OMEGA_DET * cm.E_PER_NA

# Gauss-Legendre nodes are expensive to build for large orders
_leggauss = functools.lru_cache(maxsize=None)(np.polynomial.legendre.leggauss)


def rate_per_path(cr, E, mu_nodes, e0, sig, gamma_width, sign_cb=1.0, nphi=720):
    """emission per unit path length (photons/eV/sr/nm) at photon energy e0, averaged over the
    azimuth, for electrons of energy E moving at polar cosine mu."""
    from scipy.special import voigt_profile
    phi = (np.arange(nphi // 2) + 0.5) * np.pi / (nphi // 2)     # symmetric in phi
    mu_nodes = np.atleast_1d(mu_nodes)
    st = np.sqrt(1 - mu_nodes ** 2)
    vh = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)),
                   np.repeat(mu_nodes[:, None], phi.size, 1)], axis=-1).reshape(-1, 3)
    om_e, A2 = cm.kernel(cr, vh, E, sign_cb)
    beta = cm.kinematics(E)[0]
    fac = 1 - beta * (vh @ cm.nhat())
    om = om_e / cm.HBAR
    pref = cm.ALPHA * om * A2 / (4 * np.pi ** 2 * cm.C_NM ** 2)
    # collisions broaden the line into a Lorentzian of half width hbar*v/lambda/(1 - v.n/c)
    v = beta * cm.C_NM
    hw = cm.HBAR * v * gamma_width / fac
    line = voigt_profile(e0 - om_e, sig, hw)                   # per eV
    val = pref * 2 * np.pi / fac * line / v
    return val.reshape(mu_nodes.size, phi.size).mean(1)


def legendre(mu, lmax):
    P = np.empty((lmax + 1, mu.size))
    P[0] = 1
    if lmax:
        P[1] = mu
    for l in range(1, lmax):
        P[l + 1] = ((2 * l + 1) * mu * P[l] - l * P[l - 1]) / (l + 1)
    return P


def fine_mu(n=1500):
    """quadrature in theta, refined near the forward and backward poles"""
    x, w = _leggauss(n)
    th = (x + 1) * np.pi / 2
    wt = w * np.pi / 2
    return np.cos(th), wt * np.sin(th), th


def scatter_coeffs(cr, E, lmax, nq=3000):
    """nu_l = n * int (1 - P_l) dsigma  (1/nm), p_l = first-collision Legendre moments, total rate"""
    tot, nu = 0.0, 0.0
    x, w = _leggauss(nq)
    for inv, al in cr.elastic(E):
        # u uniform is the scattering probability; substitution resolves the backward end
        t = (x + 1) / 2
        u = 1 - (1 - t) ** 3
        wu = 1.5 * (1 - t) ** 2 * w
        s = al * u / (1 + al - u)
        P = legendre(1 - 2 * s, lmax)
        nu = nu + inv * ((1 - P) @ wu)
        tot += inv
    return nu, 1 - nu / tot, tot


def window(cr, E, e0=None, sign_cb=1.0, lmax=200, collision=True, nfine=900, nphi=720):
    ep = cm.e_peak(cr, E)
    e0 = ep if e0 is None else e0
    sig = cm.sigma_det(cr, E, ep)
    gw = sum(x[0] for x in cr.elastic(E)) if collision else 0.0
    mu, wt, th = fine_mu(nfine)
    w = rate_per_path(cr, E, mu, e0, sig, gw, sign_cb, nphi)
    w_forward = rate_per_path(cr, E, np.array([1.0]), e0, sig, gw, sign_cb, 4)[0]
    wl = legendre(mu, lmax) @ (w * wt)
    return dict(mu=mu, wt=wt, th=th, w=w, w0=w_forward, wl=wl, sig=sig, ep=ep, e0=e0)


def L_formula(cr, E, e0=None, sign_cb=1.0, absorb=True):
    """1/L = mu_abs/|n_z| + n int (1 - w(theta)/w(0)) dsigma"""
    ep = cm.e_peak(cr, E)
    e0 = ep if e0 is None else e0
    sig = cm.sigma_det(cr, E, ep)
    gw = sum(x[0] for x in cr.elastic(E))
    w0 = rate_per_path(cr, E, np.array([1.0]), e0, sig, gw, sign_cb, 4)[0]
    x, wq = _leggauss(160)
    out = 0.0
    for inv, al in cr.elastic(E):
        # integrate in ln(s + al): dP = al (1+al) ds / (s+al)^2
        lo, hi = np.log(al), np.log(1 + al)
        y = lo + (x + 1) / 2 * (hi - lo)
        s = np.exp(y) - al
        wy = wq * (hi - lo) / 2 * al * (1 + al) / (s + al)
        w = rate_per_path(cr, E, 1 - 2 * s, e0, sig, gw, sign_cb, 720)
        out += inv * np.sum(wy * (1 - w / w0))
    mu = cr.mu(e0) / abs(cm.nhat()[2]) if absorb else 0.0
    return 1 / (out + mu), out, mu, w0


def series(cr, E0, ls, lmax=200, sign_cb=1.0, loss=False, absorb=True, e0=None, ns=600):
    """path-length model: I(l) = int_0^l exp(-mu' s) sum_l (2l+1)/2 w_l exp(-int nu_l) ds"""
    ls = np.asarray(ls, float)
    W = window(cr, E0, e0, sign_cb, lmax)
    mu_p = cr.mu(W["e0"]) / abs(cm.nhat()[2]) if absorb else 0.0
    nu, _, _ = scatter_coeffs(cr, E0, lmax)
    lm = ls.max()
    s = np.concatenate([[0], np.geomspace(min(1.0, lm / ns), lm, ns)])
    fac = (2 * np.arange(lmax + 1) + 1) / 2
    if not loss:
        phi = np.exp(-np.outer(s, nu + mu_p)) @ (fac * W["wl"])
    else:
        se = cm.path_end(cr, E0)
        if lm > se:
            s = np.unique(np.concatenate([s, [se, se * (1 + 1e-9)]]))
        stab, Etab = cm.csda_table(cr, E0, min(lm, se))
        Es = np.interp(s, stab, Etab)
        knots = np.linspace(Etab[-1], E0, 41)
        wls = np.array([window(cr, k, W["e0"], sign_cb, lmax)["wl"] for k in knots])
        nus = np.array([scatter_coeffs(cr, k, lmax)[0] for k in knots])
        nu_s = np.array([np.interp(Es, knots, nus[:, j]) for j in range(lmax + 1)]).T
        w_s = np.array([np.interp(Es, knots, wls[:, j]) for j in range(lmax + 1)]).T
        cum = np.vstack([np.zeros(lmax + 1),
                         np.cumsum((nu_s[1:] + nu_s[:-1]) / 2 * np.diff(s)[:, None], axis=0)])
        phi = (np.exp(-cum - mu_p * s[:, None]) * w_s) @ fac
        phi[s > se] = 0.0
    # forward value: replace the truncated series at s = 0 by the exact w(0)
    phi[0] = W["w0"]
    I = np.concatenate([[0], np.cumsum((phi[1:] + phi[:-1]) / 2 * np.diff(s))])
    return np.interp(ls, s, I) * SC


def slab(cr, E0, thickness, e_grid=None, sign_cb=1.0, nmu=128, nz=200, loss=True, absorb=True,
         tol=2e-4):
    """deterministic solution in (depth, polar cosine, path length).  The unscattered beam is
    kept analytically; scattered electrons are advected in depth and mixed in Legendre space."""
    ep = cm.e_peak(cr, E0)
    if e_grid is None:
        e_grid = ep + np.arange(-60.0, 21.0, 5.0)
    e_grid = np.asarray(e_grid, float)
    nE = e_grid.size
    mu_a = np.array([cr.mu(e) for e in e_grid]) / abs(cm.nhat()[2]) if absorb else np.zeros(nE)
    nu0 = sum(x[0] for x in cr.elastic(E0))
    x, wq = _leggauss(nmu)
    lmax = nmu - 1
    P = legendre(x, lmax)                               # (l, i)
    fwd = ((2 * np.arange(nmu) + 1) / 2)[:, None] * P    # nodal values from moments
    h = thickness / nz
    zc = (np.arange(nz) + 0.5) * h
    smax = cm.path_end(cr, E0, loss)
    stab, Etab = cm.csda_table(cr, E0, smax)
    if not loss:
        Etab = np.full_like(Etab, E0)
    knots = np.linspace(Etab.min(), E0, 61) if loss else np.array([E0])
    tabs = []
    for k in knots:
        sig = cm.sigma_det(cr, E0, ep)
        gw = sum(q[0] for q in cr.elastic(k))
        mu, wt, _ = fine_mu(700)
        Pf = legendre(mu, lmax)
        wl = np.array([Pf @ (rate_per_path(cr, k, mu, e, sig, gw, sign_cb, 480) * wt) for e in e_grid])
        w_nodes = wl @ fwd                               # (E, i)
        w_beam = np.array([rate_per_path(cr, k, np.array([1.0]), e, sig, gw, sign_cb, 4)[0]
                           for e in e_grid])
        nu, pl, tot = scatter_coeffs(cr, k, lmax)
        tabs.append((w_nodes, w_beam, nu, pl, tot))

    def at(E):
        if len(knots) == 1:
            return tabs[0]
        j = int(np.clip(np.searchsorted(knots, E) - 1, 0, len(knots) - 2))
        a = (E - knots[j]) / (knots[j + 1] - knots[j])
        return tuple((1 - a) * u + a * v for u, v in zip(tabs[j], tabs[j + 1]))

    ds = h / np.ceil(h * nu0 / 0.3)
    # semi-Lagrangian shift in depth for each ordinate, ds fixed
    shift = x * ds / h
    f = np.zeros((nz, nmu))                              # electrons per cell per d(mu)
    unsc = 1.0
    s = 0.0
    out = np.zeros(nE)
    absz = np.exp(-np.outer(zc, mu_a))                   # (z, E)
    idx = np.arange(nz)[:, None] - shift[None, :]
    i0 = np.floor(idx).astype(int)
    a = idx - i0
    cols = np.arange(nmu)[None, :]

    def advect(g):
        pad = np.zeros((nz + 4 + 2 * int(np.ceil(np.abs(shift).max())), nmu))
        off = 2 + int(np.ceil(np.abs(shift).max()))
        pad[off:off + nz] = g
        return (1 - a) * pad[i0 + off, cols] + a * pad[i0 + off + 1, cols]

    step = 0
    while s < smax:
        E = float(np.interp(s + ds / 2, stab, Etab))
        w_nodes, w_beam, nu, pl, tot = at(E)
        half = np.exp(-nu * ds / 2)
        S = (fwd.T @ np.diag(half)) @ (P * wq[None, :])   # nodal -> nodal half step
        f = f @ S.T
        # first collisions during this step feed the scattered distribution
        zb = s + ds / 2
        hit = unsc * (1 - np.exp(-tot * ds))
        if zb < thickness:
            src = fwd.T @ pl
            j = zb / h - 0.5
            j0 = int(np.floor(j))
            aj = j - j0
            for jj, ww in ((j0, 1 - aj), (j0 + 1, aj)):
                f[min(max(jj, 0), nz - 1)] += ww * hit * src
        # yield of scattered electrons (trapezoid in s) and of the unscattered beam
        y_old = np.einsum("zi,ei,ze->e", f * wq[None, :], w_nodes, absz, optimize=True)
        f = advect(f)
        y_new = np.einsum("zi,ei,ze->e", f * wq[None, :], w_nodes, absz, optimize=True)
        out += ds * (y_old + y_new) / 2
        if s < thickness:
            d = min(ds, thickness - s)
            m = s + d / 2
            out += w_beam * np.exp(-mu_a * m) * unsc * np.exp(-tot * d / 2) * d
        f = f @ S.T
        unsc *= np.exp(-tot * ds)
        if zb >= thickness:
            unsc = 0.0
        s += ds
        step += 1
        if step % 25 == 0 and s > thickness:
            left = np.abs(f * wq[None, :]).sum(1) @ absz[:, nE // 2]
            if left * np.max(w_beam) * thickness < tol * max(out.max(), 1e-300):
                break
    return e_grid, out * SC
