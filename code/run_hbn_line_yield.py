"""Line yield of a 2 mm h-BN target against beam energy, as an energy-dispersive detector sees it.

The segment sum is collected in 5 eV bins (same transport and seed as run_hbn_flux.py).  Three yields:
  w190  : unbroadened spectrum within +-190 eV of the line,
  f1, f2: spectrum convolved with the detector response, within +-1 and +-2 FWHM of its maximum.

Usage: python3 run_hbn_line_yield.py OUT.json ELECTRONS
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import common as cm
import binned_spectrum as spec_mod

STEP = 5.0


def spectrum(E0, n_e, sign_cb, thickness=2e6, seed=1):
    cr = cm.Crystal("hBN")
    e0 = cm.e_peak(cr, E0) * cr.ghat[2]
    lo = -min(1600.0, STEP * np.floor((e0 - 50) / STEP))
    edges = e0 + np.arange(lo, 1600.0 + STEP, STEP) - STEP / 2
    mid = 0.5 * (edges[1:] + edges[:-1])
    return mid, spec_mod.binned(cr, E0, thickness, n_e, seed, sign_cb, edges), cr, e0


def yields(mid, sp, cr, E0, e0):
    near = np.abs(mid - e0) <= 100          # the (002) line, not the soft tail of scattered flights
    sig = cm.sigma_det(cr, E0, e0)
    fwhm = 2 * np.sqrt(2 * np.log(2)) * sig
    h = int(np.ceil(5 * sig / STEP))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) * STEP / sig) ** 2)
    broad = np.convolve(sp, k / k.sum(), mode="same")
    peak = mid[near][int(np.argmax(broad[near]))]
    out = dict(e_line=float(peak), fwhm=float(fwhm),
               w190=spec_mod.window_sum(mid, sp, float(peak), 190.0))
    for n in (1, 2):
        out["f%d" % n] = float(broad[np.abs(mid - peak) <= n * fwhm].sum())
    return out


def one(job):
    E0, sign, n_e = job
    t0 = time.time()
    mid, sp, cr, e0 = spectrum(E0, n_e, sign)
    r = yields(mid, sp, cr, E0, e0)
    r.update(kev=E0, sign=int(sign), sec=time.time() - t0)
    return r


def main(outname, n_e):
    jobs = [(float(k), float(s), n_e) for k in (10, 20, 30, 40, 50, 75, 100, 125, 150, 200, 300) for s in (1, -1)]
    out = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(one, jobs):
            out.append(r)
            json.dump(out, open(outname, "w"))
            print("E=%-4g sign %+d line %.0f eV fwhm %.0f  w190 %.1f  f1 %.1f  f2 %.1f  [%.0f s]"
                  % (r["kev"], r["sign"], r["e_line"], r["fwhm"], r["w190"], r["f1"], r["f2"], r["sec"]), flush=True)
    print("DONE")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
