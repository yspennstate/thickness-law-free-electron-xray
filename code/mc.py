"""Direct Monte Carlo of the segment model.

Electrons take exponential free flights between elastic collisions, lose energy continuously,
and every straight piece contributes |A|^2 |int_0^T exp(i D t) dt|^2, smoothed with the
detector Gaussian by exact quadrature in the time lag.  No averaging formula is used here.
"""
import numpy as np
import common as cm

GL_X, GL_W = np.polynomial.legendre.leggauss(24)
GL_X = (GL_X + 1) / 2
GL_W = GL_W / 2


def scatter(rng, vhat, alpha):
    M = len(vhat)
    u = rng.random(M)
    s = alpha * u / (1 + alpha - u)               # sin^2(theta/2)
    ct = 1 - 2 * s
    st = 2 * np.sqrt(s * (1 - s))
    ph = 2 * np.pi * rng.random(M)
    x, y, z = vhat[:, 0], vhat[:, 1], vhat[:, 2]
    # orthonormal frame about vhat
    hx = np.where(np.abs(z) < 0.9, 0.0, 1.0)
    hz = 1.0 - hx
    ax = -y * hz
    ay = x * hz - z * hx
    az = y * hx
    nrm = np.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / nrm, ay / nrm, az / nrm
    bx, by, bz = y * az - z * ay, z * ax - x * az, x * ay - y * ax
    cp, sp = np.cos(ph) * st, np.sin(ph) * st
    out = np.empty_like(vhat)
    out[:, 0] = ct * x + cp * ax + sp * bx
    out[:, 1] = ct * y + cp * ay + sp * by
    out[:, 2] = ct * z + cp * az + sp * bz
    out /= np.linalg.norm(out, axis=1)[:, None]
    return out


def run(material, E0, thickness, n_e=20000, seed=1, e_grid=None, sign_cb=1.0, loss=True,
        absorb=True, batch=20000, scat=True, tilt=None, seg_sigma=False):
    """spectral intensity (photons / eV / s / nA into the detector) at the energies e_grid

    tilt = (polar, azimuth) of the c axis in degrees; thickness is measured along the c axis."""
    cr = cm.Crystal(material)
    if tilt is not None:
        th_, ph_ = np.radians(tilt)
        cr.ghat = np.array([np.sin(th_) * np.cos(ph_), np.sin(th_) * np.sin(ph_), np.cos(th_)])
    ep = cm.e_peak(cr, E0) * cr.ghat[2]
    if e_grid is None:
        e_grid = ep + np.arange(-60.0, 21.0, 5.0)
    e_grid = np.asarray(e_grid, float)
    sig = cm.sigma_det(cr, E0, ep)
    mu = np.array([cr.mu(e) for e in e_grid]) if absorb else np.zeros(len(e_grid))
    mu_min = cr.mu(ep) if absorb else 0.0
    nz = cm.nhat() @ cr.ghat
    beta0 = cm.kinematics(E0)[0]
    # path table
    smax = cm.path_end(cr, E0, loss)
    stab, Etab = cm.csda_table(cr, E0, smax)
    if not loss:
        Etab = np.full_like(Etab, E0)
    z_dead = 14.0 * abs(nz) / mu_min if mu_min > 0 else np.inf
    total = np.zeros(len(e_grid))
    total2 = np.zeros(len(e_grid))
    rng = np.random.default_rng(seed)
    nbatch = int(np.ceil(n_e / batch))
    batch = n_e // nbatch
    for _ in range(nbatch):
        per = np.zeros((batch, len(e_grid)))
        ident = np.arange(batch)
        vhat = np.zeros((batch, 3))
        vhat[:, 2] = 1.0
        z = np.zeros(batch)
        s = np.zeros(batch)
        while ident.size:
            E = np.interp(s, stab, Etab)
            el = cr.elastic(E)
            inv = sum(x[0] for x in el)
            free = rng.exponential(1.0 / inv) if scat else np.full(ident.size, 1e12)
            vz = vhat @ cr.ghat                     # z is the depth along the film normal
            with np.errstate(divide="ignore"):
                to_face = np.where(vz > 0, (thickness - z) / np.where(vz > 0, vz, 1),
                                   np.where(vz < 0, z / np.where(vz < 0, -vz, 1), np.inf))
            seg = np.minimum(free, to_face)
            seg = np.minimum(seg, smax - s)
            Em = np.interp(s + seg / 2, stab, Etab)
            zm = z + vz * seg / 2
            om_e, A2 = cm.kernel(cr, vhat, Em, sign_cb)
            beta = cm.kinematics(Em)[0]
            om = om_e / cm.HBAR
            fac = 1 - beta * (vhat @ cm.nhat())
            T = seg / (beta * cm.C_NM)
            pref = cm.ALPHA * om * A2 / (4 * np.pi ** 2 * cm.C_NM ** 2)
            # smoothed |Q|^2 = (2/hbar) int_0^T (T-t) cos(D t') exp(-(sig t')^2/2) dt
            if seg_sigma:                              # detector width with the velocity of each flight
                nh = cm.nhat()
                dn = np.array([nh[2], 0.0, -nh[0]])
                f_obs = 2 * np.sqrt(2 * np.log(2)) / 3 * om_e * beta * np.abs(vhat @ dn) / fac * cm.DTHETA_OBS
                sg = np.hypot(f_obs, np.sqrt(2.52 * om_e + 988)) / (2 * np.sqrt(2 * np.log(2)))
            else:
                sg = np.full(om_e.size, sig)
            rate = sg * fac / cm.HBAR
            tmax = np.minimum(T, 6.0 / rate)
            tq = tmax[:, None] * GL_X[None, :]
            damp = (T[:, None] - tq) * np.exp(-0.5 * (rate[:, None] * tq) ** 2) * GL_W[None, :]
            damp *= (2.0 / cm.HBAR * tmax * pref)[:, None]
            phase_t = fac[:, None] * tq / cm.HBAR
            # only grid points within 6 sigma of the resonance matter
            near = np.abs(om_e - e_grid.mean()) < 6 * sg + 0.5 * np.ptp(e_grid) + 6 * cm.HBAR / np.maximum(T * fac, 1e-20)
            if near.any():
                D = e_grid[None, :] - om_e[near, None]
                val = np.einsum("mq,mqk->mk", damp[near],
                                np.cos(phase_t[near][:, :, None] * D[:, None, :]), optimize=True)
                val *= np.exp(-np.outer(zm[near], mu) / abs(nz))
                per[ident[near]] += val
            z = z + vz * seg
            s = s + seg
            alive = (free < to_face) & (s < smax * 0.999) & (z < z_dead)
            ident, z, s, vhat = ident[alive], z[alive], s[alive], vhat[alive]
            if ident.size:
                Ee = np.interp(s, stab, Etab)
                el = cr.elastic(Ee)
                if len(el) > 1:
                    probs = np.array([x[0] for x in el])
                    probs = probs / probs.sum(0)
                    pick = (rng.random(ident.size) > probs[0]).astype(int)
                    al = np.choose(pick, [x[1] for x in el])
                else:
                    al = el[0][1]
                vhat = scatter(rng, vhat, al)
        total += per.sum(0)
        total2 += (per ** 2).sum(0)
    n = batch * nbatch
    mean = total / n
    err = np.sqrt(np.maximum(total2 / n - mean ** 2, 0) / n)
    scale = cm.OMEGA_DET * cm.E_PER_NA
    return e_grid, mean * scale, err * scale
