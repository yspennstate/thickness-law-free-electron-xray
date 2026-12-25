"""Effect of evaluating the detector width with the velocity of each flight (graphite, peak intensity).

Usage: python3 run_flight_width.py OUT.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import common as cm
import mc


def one(job):
    E0, l = job
    out = dict(kev=E0, l=l)
    cr = cm.Crystal("graphite")
    ep = cm.e_peak(cr, E0)
    grid = ep + np.arange(-80.0, 41.0, 5.0)
    for name, flag in (("fixed", False), ("flight", True)):
        _, I, err = mc.run("graphite", E0, l, n_e=4000, e_grid=grid, seg_sigma=flag)
        out[name] = float(I.max())
    return out


if __name__ == "__main__":
    jobs = [(e, l) for e in (10.0, 25.0, 70.0, 300.0) for l in (30.0, 100.0, 1000.0, 10000.0, 1e6)]
    with Pool(8) as pool:
        res = pool.map(one, jobs)
    json.dump(res, open(sys.argv[1], "w"))
    for r in res:
        print("E=%-4g l=%-8g flight/fixed %.4f" % (r["kev"], r["l"], r["flight"] / r["fixed"]))
