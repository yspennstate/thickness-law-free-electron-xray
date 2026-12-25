"""Physics of the segment model of free-electron X-ray emission from a layered crystal.

Units: length nm, electron energy keV, photon energy eV, time s.
All inputs are tabulated material data; nothing is fitted.
"""
import numpy as np

C_NM = 2.99792458e17          # nm/s
HBAR = 6.582119569e-16        # eV s
ALPHA = 1 / 137.035999
MC2 = 510.998950              # keV
RE_NM = 2.8179403e-6          # nm
A0 = 0.052917721              # nm
HBARC = 197.3269804           # eV nm
# e^2/(eps0 m_e) in nm^3 s^-2  (= 4 pi r_e c^2)
E2M = 4 * np.pi * RE_NM * C_NM ** 2

THETA_OBS = np.deg2rad(119.0)
DTHETA_OBS = np.deg2rad(16.6)
OMEGA_DET = 0.066             # sr
E_PER_NA = 1e-9 / 1.602176634e-19

# Cromer-Mann coefficients, s = sin(theta)/lambda in 1/Angstrom
CM = {
    "B": ([2.0545, 1.3326, 1.0979, 0.7068], [23.2185, 1.0210, 60.3498, 0.1403], -0.1932),
    "C": ([2.3100, 1.0200, 1.5886, 0.8650], [20.8439, 10.2075, 0.5687, 51.6512], 0.2156),
    "N": ([12.2126, 3.1322, 2.0125, 1.1663], [0.0057, 9.8933, 28.9975, 0.5826], -11.529),
}
Z = {"B": 5, "C": 6, "N": 7}
A = {"B": 10.81, "C": 12.011, "N": 14.007}
J_KEV = {"B": 0.076, "C": 0.078, "N": 0.082}
K_JL = {"B": 0.77, "C": 0.77, "N": 0.78}
# X-ray mass attenuation (cm^2/g) at 1, 1.5, 2, 3 keV (NIST tables)
MU_E = np.array([1000.0, 1500.0, 2000.0, 3000.0])
MU_RHO = {
    "B": np.array([1229.0, 376.6, 159.7, 46.67]),
    "C": np.array([2211.0, 700.2, 302.6, 90.33]),
    "N": np.array([3311.0, 1083.0, 476.9, 145.6]),
}

MATERIALS = {
    # a, c (nm); atoms per hexagonal cell; all atoms scatter in phase into (002)
    "graphite": dict(a=0.2461, c=0.6708, cell={"C": 4}, u2=1.1e-4),
    "hBN": dict(a=0.2504, c=0.6661, cell={"B": 2, "N": 2}, u2=1.1e-4),
}


class Crystal:
    ghat = np.array([0.0, 0.0, 1.0])      # c axis (also the film normal); tilted for experiments

    def __init__(self, name):
        m = MATERIALS[name]
        self.name = name
        self.cell = m["cell"]
        self.V = np.sqrt(3) / 2 * m["a"] ** 2 * m["c"]
        self.G = 2 * np.pi * 2 / m["c"]                     # (002), 1/nm
        s = self.G / (4 * np.pi) / 10.0                     # 1/Angstrom
        dw = np.exp(-0.5 * self.G ** 2 * m["u2"])
        f = {el: sum(a * np.exp(-b * s * s) for a, b in zip(CM[el][0], CM[el][1])) + CM[el][2]
             for el in self.cell}
        self.F = dw * sum(n * f[el] for el, n in self.cell.items())
        self.ZF = dw * sum(n * (Z[el] - f[el]) for el, n in self.cell.items())
        mass = sum(n * A[el] for el, n in self.cell.items())
        self.rho = mass / (self.V * 1e-21 * 6.02214076e23)  # g/cm^3
        self.wfrac = {el: n * A[el] / mass for el, n in self.cell.items()}
        self.ndens = {el: n / self.V for el, n in self.cell.items()}  # atoms/nm^3

    # X-ray attenuation coefficient, 1/nm; power law below 1 keV
    def mu(self, e_ph):
        tot = 0.0
        for el, w in self.wfrac.items():
            x, y = np.log(MU_E), np.log(MU_RHO[el])
            le = np.log(e_ph)
            if le < x[0]:
                val = y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (le - x[0])
            else:
                val = np.interp(le, x, y)
            tot += w * np.exp(val)
        return tot * self.rho * 1e-7

    # Joy-Luo continuous slowing down, keV/nm (positive number)
    def stopping(self, E):
        s = 0.0
        for el, w in self.wfrac.items():
            s = s + w * Z[el] / A[el] * np.log(1.166 * (E + K_JL[el] * J_KEV[el]) / J_KEV[el])
        return 7.85e-3 * self.rho * s / E

    # elastic scattering: screened relativistic Rutherford, Moliere screening
    def elastic(self, E):
        """list of (inverse mean free path [1/nm], screening alpha) for each element"""
        beta, gamma = kinematics(E)
        p = np.sqrt(E * E + 2 * E * MC2)                    # keV/c
        out = []
        for el, n in self.ndens.items():
            a_tf = 0.885 * A0 * Z[el] ** (-1 / 3)
            chi0 = (HBARC * 1e-3) / (p * a_tf)
            chi_a = chi0 * np.sqrt(1.13 + 3.76 * (ALPHA * Z[el] / beta) ** 2)
            al = chi_a ** 2 / 4
            sig = np.pi * Z[el] ** 2 * RE_NM ** 2 * (1 - beta ** 2) / beta ** 4 / (al * (1 + al))
            out.append((n * sig, al))
        return out


def kinematics(E):
    gamma = 1 + E / MC2
    return np.sqrt(1 - 1 / gamma ** 2), gamma


def nhat():
    return np.array([np.sin(THETA_OBS), 0.0, np.cos(THETA_OBS)])


def kernel(cr, vhat, E, sign_cb=+1.0, pxr=1.0):
    """resonant photon energy (eV) and |A/Q|^2 (nm^2/s^2), summed over both polarizations.

    vhat : (M,3) unit velocity vectors, E : (M,) or scalar electron energy in keV.
    sign_cb = +1 adds coherent bremsstrahlung to parametric radiation with the sign fixed by
    the slow-electron limit (total proportional to the bare nuclear charge).
    """
    beta, gamma = kinematics(E)
    v = beta * C_NM
    n = nhat()
    vz = vhat @ cr.ghat
    sg = np.where(vz >= 0, 1.0, -1.0)
    vg = v * cr.G * np.abs(vz)                               # v.g  (g chosen with v.g >= 0)
    vn = vhat @ n
    om = vg / (1 - beta * vn)                                # resonant angular frequency
    k = om / C_NM
    kg = k * (n @ cr.ghat) * cr.G * sg                       # k.g
    e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.cross(n, e1)
    tot = 0.0
    om_s = np.maximum(om, 1e3)                               # guards grazing directions
    for e in (e1, e2):
        ge = cr.G * sg * (e @ cr.ghat)
        ve = v * (vhat @ e)
        # parametric X-ray term, written with chi_g = -(e^2/eps0 m) F / (V om^2)
        P = E2M * cr.F / cr.V * (ge / om_s - ve / C_NM ** 2) / (2 * kg + cr.G ** 2)
        # coherent bremsstrahlung term
        pref = E2M * cr.ZF / (cr.V * cr.G ** 2 * gamma * np.maximum(vg, 1e3))
        kv = k * v * vn
        CB = pref * (ge - vg * ve / C_NM ** 2 + (kg - kv * vg / C_NM ** 2) * ve / np.maximum(vg, 1e3))
        tot = tot + (pxr * P + sign_cb * CB) ** 2
    return HBAR * om, tot


def sigma_det(cr, E, e_ph):
    """Gaussian standard deviation (eV) of the detector response (EDS resolution and the
    spread of observation angle), evaluated for the unscattered beam."""
    beta, _ = kinematics(E)
    dEdth = e_ph * beta * np.sin(THETA_OBS) / (1 - beta * np.cos(THETA_OBS))
    f_obs = 2 * np.sqrt(2 * np.log(2)) / 3 * abs(dEdth) * DTHETA_OBS
    f_eds = np.sqrt(2.52 * e_ph + 988)
    return np.hypot(f_obs, f_eds) / (2 * np.sqrt(2 * np.log(2)))


def e_peak(cr, E):
    beta, _ = kinematics(E)
    return HBARC * cr.G * beta / (1 - beta * np.cos(THETA_OBS))


ECUT = 0.3     # a trajectory ends when the energy has fallen to ECUT * E0


def path_end(cr, E0, loss=True):
    """path length at which a trajectory is ended (keV, m)"""
    smax = 0.9 * E0 / cr.stopping(E0)
    if not loss:
        return smax
    s, E = csda_table(cr, E0, smax)
    hit = np.nonzero(E <= max(1.0, ECUT * E0) * (1 + 1e-9))[0]
    return float(s[hit[0]]) if hit.size else smax


def csda_table(cr, E0, smax, n=4001):
    """electron energy as a function of path length (keV)"""
    s = np.linspace(0, smax, n)
    E = np.empty(n)
    E[0] = E0
    h = s[1] - s[0]
    floor = max(1.0, ECUT * E0)
    for i in range(1, n):
        e = E[i - 1]
        k1 = cr.stopping(e)
        k2 = cr.stopping(max(e - 0.5 * h * k1, floor))
        E[i] = max(e - h * k2, floor)
    return s, E
