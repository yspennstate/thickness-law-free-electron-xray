"""Test of the reduction theorem at constant energy, without absorption.

For the same trajectories compare the sum of the smoothed flight intensities (no averaging
formula) with the path integral of the Voigt-broadened weight, and both with the bound
E[ 2 hbar^2 q(u*) / (sigma^2 (1 - beta u*.n)^2) ; electron leaves the film ].
Also spectra from the Monte Carlo and the transport solver at four thicknesses (with energy loss
and absorption).  Writes data/bound_check.json."""
import json, warnings, numpy as np, common as cm, mc, theory as th
from multiprocessing import Pool
from scipy.special import voigt_profile, wofz
from paths import data
warnings.filterwarnings('ignore')

SC = cm.OMEGA_DET * cm.E_PER_NA


def check(job):
    E0, l, seed = job
    cr = cm.Crystal('graphite')
    rng = np.random.default_rng(seed)
    beta = cm.kinematics(E0)[0]
    v = beta * cm.C_NM
    ep = cm.e_peak(cr, E0)
    sig = cm.sigma_det(cr, E0, ep)
    (inv, al), = cr.elastic(E0)
    n = cm.nhat()
    M = 20000
    ident = np.arange(M)
    vhat = np.tile([0.0, 0.0, 1.0], (M, 1))
    z = np.zeros(M)
    mc_sum, path, bound = np.zeros(M), np.zeros(M), np.zeros(M)
    nflight = 0
    while ident.size and nflight < 200000:
        free = rng.exponential(1.0 / inv, ident.size)
        vz = vhat[:, 2]
        with np.errstate(divide='ignore'):
            face = np.where(vz > 0, (l - z) / np.where(vz > 0, vz, 1),
                            np.where(vz < 0, z / np.where(vz < 0, -vz, 1), np.inf))
        seg = np.minimum(free, face)
        om_e, A2 = cm.kernel(cr, vhat, E0)
        fac = 1 - beta * (vhat @ n)
        q = cm.ALPHA * (om_e / cm.HBAR) * A2 / (4 * np.pi ** 2 * cm.C_NM ** 2 * cm.HBAR)   # per eV, sr, s^2
        T = seg / v
        a = sig * fac / cm.HBAR
        D = (ep - om_e) * fac / cm.HBAR
        # int_0^T (T-t) exp(iDt - a^2 t^2/2) dt in closed form (Faddeeva function)
        E_T = np.exp(-0.5 * (a * T) ** 2 + 1j * D * T)
        I0 = np.sqrt(np.pi / 2) / a * (wofz(D / (a * np.sqrt(2)))
                                       - E_T * wofz((D + 1j * a * a * T) / (a * np.sqrt(2))))
        I1 = (1j * D * I0 - (E_T - 1)) / (a * a)
        val = 2 * q * np.real(T * I0 - I1)
        mc_sum[ident] += val
        hw = cm.HBAR * v * inv / fac
        w = 2 * np.pi * cm.HBAR * q / (v * fac) * voigt_profile(ep - om_e, sig, hw)
        path[ident] += w * seg
        out = free >= face
        bound[ident[out]] += 2 * cm.HBAR ** 2 * q[out] / (sig ** 2 * fac[out] ** 2)
        z = z + vz * seg
        keep = ~out
        ident, z, vhat = ident[keep], z[keep], vhat[keep]
        if ident.size:
            vhat = mc.scatter(rng, vhat, al)
        nflight += 1
    d = mc_sum - path
    return dict(E=E0, l=l, mc=float(mc_sum.mean() * SC), path=float(path.mean() * SC),
                diff=float(d.mean() * SC), err=float(d.std() / np.sqrt(M) * SC),
                bound=float(bound.mean() * SC), left=float(1 - ident.size / M))


def spectra(l):
    cr = cm.Crystal('graphite')
    ep = cm.e_peak(cr, 25.0)
    eg = ep + np.arange(-120.0, 101.0, 4.0)
    e1, m, err = mc.run('graphite', 25.0, l, n_e=20000, e_grid=eg)
    out = th.slab(cr, 25.0, l, e_grid=eg)
    I = out[1] if isinstance(out, tuple) else out
    return dict(l=l, e=eg.tolist(), mc=m.tolist(), slab=np.asarray(I).tolist())


if __name__ == '__main__':
    ls = [3, 6, 12, 25, 50, 100, 200, 400, 800, 1600]
    with Pool(5) as p:
        chk = p.map(check, [(E, l, 11 + i) for E in (25.0, 100.0) for i, l in enumerate(ls)], chunksize=1)
        sp = p.map(spectra, [29.0, 76.0, 150.0, 2000.0], chunksize=1)
    json.dump(dict(check=chk, spectra=sp), open(data('bound_check.json'), 'w'))
    for c in chk:
        print('E %g l %g mc %.5f path %.5f diff %.2e +- %.1e bound %.2e left %.2f rel %.2e' % (
            c['E'], c['l'], c['mc'], c['path'], c['diff'], c['err'], c['bound'], c['left'],
            c['diff'] / c['mc']))
