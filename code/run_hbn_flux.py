"""Fig. 4a of Zhai et al. with the 10 eV band centred on the emitted peak, both signs.

The paper defines the flux as the integral "within a 10 eV spectral bandwidth centered at the
tunable X-ray peak".  Here the unbroadened segment sum is collected in 1 eV bins around the
resonance e0 of the unslowed electron, and the band is placed
  unslowed : at e0 (control),
  peak     : on the highest bin of the emitted spectrum (3-bin smoothing to locate it),
  best     : where the 10 eV band collects most.

Usage: python3 run_hbn_flux.py WORK/sheets.json OUT.json ELECTRONS
(sheets.json is written by convert_deposit.py)
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import common as cm
import binned_spectrum as spec

LO, HI = -250, 60                       # eV about e0, bin edges at the integers


def spectrum(material, E0, thickness, n_e, seed, sign_cb):
    """photons / s / nA in each 1 eV bin (spec.binned: absorption at the energy of each bin)"""
    cr = cm.Crystal(material)
    e0 = cm.e_peak(cr, E0) * cr.ghat[2]
    return spec.binned(cr, E0, thickness, n_e, seed, sign_cb, e0 + np.arange(LO, HI + 1, 1.0))


def bands(sp):
    """(unslowed, peak, best, peak offset in eV, best centre offset in eV)"""
    unslowed = sp[-5 - LO: 5 - LO].sum()
    sm = np.convolve(sp, np.ones(3) / 3, mode="same")
    i = int(np.argmax(sm))
    w = np.r_[0.5, np.ones(9), 0.5]
    peak = float(w @ sp[i - 5: i + 6])
    roll = np.convolve(sp, np.ones(10), mode="valid")
    j = int(np.argmax(roll))
    return float(unslowed), peak, float(roll[j]), i + LO + 0.5, j + LO + 5.0


def one(job):
    panel, x, thickness, E0, sign, n_e, pub = job
    t0 = time.time()
    sp = spectrum("hBN", E0, thickness, n_e, 1, float(sign))
    u, p, b, ip, jb = bands(sp)
    return dict(panel=panel, x=x, sign=sign, unslowed=u, peak=p, best=b, peak_off=ip, best_off=jb,
                pub=pub, sec=time.time() - t0)


def main(dep, outname, n_e):
    S = json.load(open(dep))
    left = {float(r[0]): float(r[1]) for r in S["fig4a_left.xlsx"][1:] if r[0] and r[1]}
    right = {float(r[0]): float(r[1]) for r in S["fig4a_right.xlsx"][1:] if r[0] and r[1]}
    jobs = []
    for kev in (10, 20, 30, 50, 100, 200, 300):
        for sg in (1, -1):
            jobs.append(("left", kev, 2e6, float(kev), sg, n_e, left[float(kev)]))
    for l in (2e-8, 3e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 1e-5, 1e-4, 2e-3):
        key = min(right, key=lambda t: abs(np.log(t / l)))
        for sg in (1, -1):
            jobs.append(("right", key, key * 1e9, 300.0, sg, n_e, right[key]))
    out = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(one, jobs):
            out.append(r)
            json.dump([{k: v for k, v in q.items() if k != "pub"} for q in out], open(outname, "w"))
            print("%-5s x=%-8.3g sign %+d  deposited/ours: unslowed %.3f  peak %.3f  best %.3f   peak at %+.1f eV, best centre %+.1f eV  [%.0f s]"
                  % (r["panel"], r["x"], r["sign"], r["pub"] / r["unslowed"], r["pub"] / r["peak"],
                     r["pub"] / r["best"], r["peak_off"], r["best_off"], r["sec"]), flush=True)
    print("DONE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
