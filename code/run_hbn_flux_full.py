"""The h-BN flux at every energy and thickness of the deposited Fig. 4a not already computed by
run_hbn_flux.py.  OUT.json receives the earlier rows together with the new ones.

Usage: python3 run_hbn_flux_full.py WORK/sheets.json FIRST.json OUT.json ELECTRONS
"""
import json
import sys
from multiprocessing import Pool

import run_hbn_flux as flux


def main(dep, done, outname, n_e):
    S = json.load(open(dep))
    out = json.load(open(done))
    have = {(r["panel"], round(float(r["x"]), 12), r["sign"]) for r in out}
    jobs = []
    for panel in ("left", "right"):
        for row in S["fig4a_%s.xlsx" % panel][1:]:
            if not (row[0] and row[1]):
                continue
            x, pub = float(row[0]), float(row[1])
            for sg in (1, -1):
                if (panel, round(x, 12), sg) in have:
                    continue
                if panel == "left":
                    jobs.append((panel, x, 2e6, x, sg, n_e, pub))
                else:
                    jobs.append((panel, x, x * 1e9, 300.0, sg, n_e, pub))
    print(len(jobs), "jobs", flush=True)
    with Pool(6) as pool:
        for r in pool.imap_unordered(flux.one, jobs):
            r.pop("pub")
            out.append(r)
            json.dump(out, open(outname, "w"))
    print("DONE", len(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
