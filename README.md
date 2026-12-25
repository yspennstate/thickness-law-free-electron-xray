# Electron scattering and the thickness dependence of free-electron X-ray emission from crystalline films

Code and simulated data for the paper by Yitzchak Shmalo, Einstein Institute of Mathematics and the Rachel and Selim
Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel.

Paper: [thickness-law-free-electron-xray.pdf](thickness-law-free-electron-xray.pdf). DOI: [10.5281/zenodo.25630098](https://doi.org/10.5281/zenodo.25630098).

Free electrons crossing a crystalline film emit tunable X rays. Elastic collisions turn the electrons away from the
directions in which they radiate, so the yield saturates with film thickness. In a model of independent straight
flights this is a linear transport problem, which the programs here solve by Monte Carlo, by a deterministic transport
solver and by a Legendre series. The results are compared with the calculations and measurements for graphite and h-BN
published by Zhai et al., Nat. Commun. 16, 11218 (2025), https://doi.org/10.1038/s41467-025-66063-6.

## Contents

- `code/` Python programs: the model, the computations (`run_*.py`), the figures (`figures_*.py`) and the printed
  checks (`report_*.py`)
- `data/` the simulated results, as JSON
- `thickness-law-free-electron-xray.pdf` and `.tex` the paper and its LaTeX source; `figs/` its figures

The model is in three modules: `common.py` (crystal data, emission amplitudes, stopping power, absorption),
`mc.py` (Monte Carlo trajectories) and `theory.py` (transport solver and series). `binned_spectrum.py` collects the
spectrum of the flights in photon-energy bins, with the absorption coefficient of each bin.

## Requirements

Python 3 with numpy, scipy and matplotlib. Tested with Python 3.9.6, numpy 2.0.2, scipy 1.13.1 and matplotlib 3.9.4
on macOS, on a 12-core Apple M6 with 16 GB of memory. The computations start between 4 and 9 worker processes. Run
times below are wall-clock times on that machine.

## Figures from the stored results

Run from the top folder of the repository; the scripts write their figures into `paper/figs/`, which they create. Each command takes a few seconds, except the second, which can take a minute or two.

    python3 code/figures_thickness.py
    python3 code/figures_paths_map_design.py
    python3 code/figures_bound_spectra.py
    python3 code/report_series_deviation.py
    python3 code/report_checks.py

| Figure in the paper | Script | Stored results used |
|---|---|---|
| 1 (geometry) | drawn in the LaTeX source | none |
| 2 (difference and bound), 4 (spectra) | `figures_bound_spectra.py` | `bound_check.json` |
| 3 (thickness), 6 (interaction length), 7 (local exponent), 9 (emission weight), 11a (saturation intensity) | `figures_thickness.py` | `thickness_curves.json`, `local_exponent.json`, `solver_data.json` |
| 5 (paths), 8 (exponent map), 12 (best beam energy) | `figures_paths_map_design.py` | `solver_data.json`, `thickness_curves.json` |
| 10 (deposited data) | `figures_deposit.py` | `hbn_flux.json`, `deposit_graphite.json`, `deposit_sharp_peak.json` |
| 11b (line yields) | `figures_yield.py` | `wide_window_yield.json` |

The paper has no tables apart from the table of notation.

## The deposited data of Zhai et al.

Figures 10 and 11b compare with data deposited by the authors of the article above at
https://doi.org/10.21979/N9/WZAMZ0, under their licence (CC BY-NC 4.0). The data are not included here. Download the
following files into a folder outside the repository, the two-column tables in the tab-delimited format:

    Figure 3a Inset.tab
    Figure 3b Experiment.tab
    Figure 3b Bremsstrahlung.tab
    Figure 3b Theory emission.tab
    Figure 3c.xlsx
    Figure 3d.xlsx
    Figure 4a left panel.xlsx
    Figure 4a right panel.xlsx

Then, with `DOWNLOAD` that folder and `WORK` another folder outside the repository,

    python3 code/convert_deposit.py DOWNLOAD WORK
    python3 code/figures_deposit.py WORK
    python3 code/figures_yield.py WORK

The interaction lengths and saturation intensities read from Supplementary Fig. 9 of the article are in
`code/published_values.py`.

## Recomputing the results

The first seven programs write their results into `data/` and replace the stored files. The others take the output file
as an argument. Run `run_thickness_curves.py` first, since several later programs read its output.

| Command (after `python3 code/`) | Result in `data/` | Used for | Time |
|---|---|---|---|
| `run_thickness_curves.py` | `thickness_curves.json` | thickness curves and interaction lengths | 128 s |
| `run_solver_data.py` | `solver_data.json` | emission weight, paths | 85 s |
| `run_local_exponent.py` | `local_exponent.json` | local exponent | 87 s |
| `run_series_check.py` | `series_vs_mc.json` | series against Monte Carlo | 45 s |
| `run_bound_check.py` | `bound_check.json` | difference and bound, spectra | 48 s |
| `run_grazing_cutoff.py` | `grazing_cutoff.json` | effect of the grazing-angle cut-off | 15 s |
| `run_boundary_length.py graphite,hBN 10,25,30,70,300 30,100,1000,3000,10000,30000,100000,1000000` | `boundary_length.txt` (printed) | the boundary bound as a length of beam path | not timed |
| `run_mc_error.py` | `mc_error.json` | Monte Carlo standard errors | 4 s |
| `run_flight_width.py data/flight_width.json` | `flight_width.json` | detector width per flight | 8 s |
| `run_wide_window_yield.py data/wide_window_yield.json 8000` | `wide_window_yield.json` | yields within a wide window at 25 keV | 15 s |
| `run_hbn_line_yield.py data/hbn_line_yield.json 8000` | `hbn_line_yield.json` | h-BN line yield against beam energy | 14 min |
| `run_deposit_graphite.py WORK/sheets.json data/deposit_graphite.json` | `deposit_graphite.json` | graphite comparison, interaction lengths | 83 s |
| `run_deposit_sharp_peak.py WORK/sheets.json data/deposit_sharp_peak.json` | `deposit_sharp_peak.json` | graphite peak heights at 300 keV and for thick targets | 20 s |
| `run_hbn_flux.py WORK/sheets.json WORK/first.json 20000` | (first part) | h-BN flux, a selection of energies and thicknesses | 4 min |
| `run_hbn_flux_full.py WORK/sheets.json WORK/first.json data/hbn_flux.json 20000` | `hbn_flux.json` | h-BN flux at all deposited points | 8 min |

The last number on a command line is the number of electrons. `report_checks.py` prints, from the stored results, the
numbers quoted in the text that the figure scripts do not print.

## Declarations

Funding, competing interests and the other declarations are at the end of the paper.
