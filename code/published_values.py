"""Values read from the published figures of Zhai et al., Nat. Commun. 16, 11218 (2025).

Supplementary Fig. 9 was digitised from the raster image embedded in the PDF (marker centres in
pixel rows; reading error about 2 pixels, i.e. 0.03 in I_s and 3 per cent in L).  None marks a
marker hidden behind another. """
import numpy as np

E = np.array([10, 12.5, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300.0])

_n = np.nan
# panel a: tick "1" at row 482, 68.5 rows per unit
_Is_rows = {
    "graphite": [494, 488, 483, 475, 468, 464, 462, 459, 456, 454, 455, 455, 456, 456, 459,
                 463, 466, 470, 474, 478],
    "hBN": [499.5, 494.5, 490.5, 483.5, 477.5, 473.5, 473, 471, 468, 468, 468, 469, 469.5, 471.5, 474.5,
            477.5, 479.5, 483, 485.5, 489.5]}
# panel b: decade 10^-5 m at row 55.5, 153.75 rows per decade
_L_rows = {
    "graphite": [_n, 332.5, 314.5, 286.5, 262.5, 242.5, _n, _n, 196, 179.5, 167, 156.5, 147, 138.75,
                 124, 113.5, 105, 97.5, 86.5, 79.5],
    "hBN": [356, 334.5, 316.5, 289.5, 264.5, 245.5, 233, _n, 198.5, 183.5, 171, 161, 152, 146, 131,
            120, 110.5, 104.5, 93.5, 85.5]}

IS = {m: 1 + (482 - np.array(r, float)) / 68.5 for m, r in _Is_rows.items()}
LNM = {m: 10 ** (-5 - (np.array(r, float) - 55.5) / 153.75) * 1e9 for m, r in _L_rows.items()}
