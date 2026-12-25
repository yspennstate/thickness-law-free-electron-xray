"""Print, from the stored results, the numbers quoted in the text that no figure script prints."""
import json

import numpy as np

from paths import data
from published_values import E, LNM


def load(name):
    with open(data(name)) as f:
        return json.load(f)


print('Monte Carlo standard error at the peak, largest: %.4f' % max(x[2] for x in load('mc_error.json')))

r = load('flight_width.json')
print('detector width per flight instead of fixed, largest change: %.4f'
      % max(abs(x['flight'] / x['fixed'] - 1) for x in r))

r = load('grazing_cutoff.json')
base = {E: np.array(I) for E, muc, I in r['series'] if muc == 1e-6}
print('grazing cut-off, series, largest change from 1e-6: %.5f'
      % max(np.abs(np.array(I) / base[E] - 1).max() for E, muc, I in r['series']))
mc = r['mc']
print('grazing cut-off, Monte Carlo, largest change from no cut-off: %.5f'
      % max(np.abs(np.array(b[1]) / np.array(a[1]) - 1).max() for a, b in zip(mc[0][1], mc[1][1])))

curves = {(x['mat'], x['E'], x['var']): x for x in load('thickness_curves.json')}
q = [curves[m, E, 'diff']['Lfit'] / curves[m, E, v]['Lfit'] for m, E, v in curves if v == 'sum']
print('fitted length, amplitudes subtracted / added: %.3f to %.3f' % (min(q), max(q)))

q = load('series_vs_mc.json')
print('series / Monte Carlo, fitted intensity: %.3f to %.3f; fitted length: %.3f to %.3f'
      % (min(x['Isratio'] for x in q), max(x['Isratio'] for x in q),
         min(x['Lratio'] for x in q), max(x['Lratio'] for x in q)))
for m in ('graphite', 'hBN'):
    r = [LNM[m][i] / curves[m, e, 'sum']['Lfit'] for i, e in enumerate(E)]
    r = [x for x in r if np.isfinite(x)]
    print('%s: published / computed length within 9%% of 1 at %d of %d readable points'
          % (m, sum(abs(x - 1) <= 0.09 for x in r), len(r)))

flux = {(x['panel'], round(float(x['x']), 12), x['sign']): x for x in load('hbn_flux.json')}
energies = sorted({k[1] for k in flux if k[0] == 'left'})
print('h-BN, 2 mm, 10 eV band about the emitted peak (keV, added, subtracted, added/subtracted)')
for kev in energies:
    a, b = flux['left', kev, 1]['peak'], flux['left', kev, -1]['peak']
    print('  %g %.5g %.5g %.2f' % (kev, a, b, a / b))
for s in (1, -1):
    x = flux['left', energies[0], s]
    print('h-BN, %g keV, sign %+d: emitted peak %g eV from the unscattered resonance; band on the peak / band '
          'on the resonance %.2f' % (energies[0], s, x['peak_off'], x['peak'] / x['unslowed']))

y = {(x['kev'], x['sign']): x for x in load('hbn_line_yield.json')}
print('h-BN, 2 mm, line yield (keV, sign, FWHM eV, +-190 eV unbroadened, +-2 FWHM broadened)')
for kev, s in sorted(y):
    x = y[kev, s]
    print('  %g %+d %.0f %.1f %.1f' % (kev, s, x['fwhm'], x['w190'], x['f2']))
for s in (1, -1):
    best = max((e for e, t in y if t == s), key=lambda e: y[e, s]['w190'])
    print('sign %+d: unbroadened yield largest at %g keV; 300 keV / 30 keV %.2f unbroadened, %.2f broadened'
          % (s, best, y[300, s]['w190'] / y[30, s]['w190'], y[300, s]['f2'] / y[30, s]['f2']))
