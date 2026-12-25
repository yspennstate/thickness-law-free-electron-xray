"""Yield within +-100 and +-190 eV of the emitted peak, the four Fig. 3a samples, both signs.

Tilt angles of Supplementary Table 4 of Zhai et al. (one pair per sample).  The integral over a wide
window does not depend much on the detector width, so it can be compared with the areas of the deposited
(bremsstrahlung subtracted) measured and simulated spectra.

Usage: python3 run_wide_window_yield.py OUT.json ELECTRONS
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import common as cm
import binned_spectrum as spec

TILTS = ((29.0, (9.5, 120)), (76.0, (13.0, 120)), (150.0, (6.5, 180)), (1e6, (9.5, 40)))
STEP = 5.0


def one(job):
    l, tilt, sg, n_e = job
    t0 = time.time()
    cr = cm.Crystal("graphite")
    t_, p_ = np.radians(tilt)
    cr.ghat = np.array([np.sin(t_) * np.cos(p_), np.sin(t_) * np.sin(p_), np.cos(t_)])
    e0 = cm.e_peak(cr, 25.0) * cr.ghat[2]
    lo = -STEP * np.floor((e0 - 450) / STEP)
    edges = e0 + np.arange(lo, 800.0 + STEP, STEP) - STEP / 2
    mid = 0.5 * (edges[1:] + edges[:-1])
    sp = spec.binned(cr, 25.0, l, n_e, 1, float(sg), edges)
    sig = cm.sigma_det(cr, 25.0, e0)
    h = int(np.ceil(5 * sig / STEP))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) * STEP / sig) ** 2)
    broad = np.convolve(sp, k / k.sum(), mode="same")
    near = np.abs(mid - e0) <= 100
    peak = float(mid[near][int(np.argmax(broad[near]))])
    return [dict(l=l, sign=sg, half=half, area=spec.window_sum(mid, sp, peak, half), peak=peak,
                 sec=time.time() - t0) for half in (100.0, 190.0)]


def main(outname, n_e):
    jobs = [(l, tilt, sg, n_e) for l, tilt in TILTS for sg in (1, -1)]
    with Pool(6) as pool:
        res = [r for rows in pool.map(one, jobs, chunksize=1) for r in rows]
    res.sort(key=lambda r: r["half"])
    json.dump(res, open(outname, "w"))
    for r in res:
        print("l=%-8g sign %+d half %.0f area %.5g peak %.0f eV" % (r["l"], r["sign"], r["half"], r["area"], r["peak"]))
    print("DONE")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
