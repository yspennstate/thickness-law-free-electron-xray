"""Largest deviation of the series from the Monte Carlo, from the two stored result files."""
import json, numpy as np
from paths import data
curves = {(r['mat'], r['E']): r for r in json.load(open(data('thickness_curves.json'))) if r['var'] == 'sum'}
worst = []
for o in json.load(open(data('series_vs_mc.json'))):
    r = curves[(o['mat'], o['E'])]
    ls = np.array(r['ls']); q = np.array(o['I']) / np.array(r['I']) - 1
    i = int(np.argmax(np.abs(q)))
    big = ls > 30
    worst.append((o['mat'], o['E'], round(float(ls[i]), 1), round(float(q[i]), 3), float(np.abs(q[big]).max()), float(ls[0])))
for w in worst[:6] + worst[18:22]:
    print(w)
print('max dev for l>30 nm over all', max(w[4] for w in worst))
