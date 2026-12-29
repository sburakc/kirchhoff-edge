# Kirchhoff edge displacement: code and data for metallic, resistive and impedance edges

Suleyman Burak Celik, Secretariat of Defence Industries (SSB), ORCID [0000-0001-9081-1146](https://orcid.org/0000-0001-9081-1146). Version 1.0.0. DOI: 10.5281/zenodo.25743291.

![Error of the far field with and without the displacement](overview.png)

This archive accompanies the article *When is Kirchhoff diffraction reliable at metallic, resistive and impedance edges? A one-line correction* by S. B. Celik (manuscript, 2026; full reference to be added). Equation, table, figure and section numbers refer to the submitted manuscript.

**What the article shows.** The first-order error of a Kirchhoff diffraction integral around the transmitted direction is removed when each end point of the integral is displaced by one complex length d. The article gives d in closed form for thin metallic, resistive and impedance edges, both polarizations and oblique incidence, and proves |d| ≤ λ/(4π sin²φ0) for every passive edge of these types. On 5033 random slits and strips wider than one wavelength, solved exactly at five angles of incidence, the median error in the transmitted direction falls from 3.56 % to 0.24 %. Reliability thresholds learned on 768 problems declare 65.1 % of the cases of 768 new problems reliable within 30° of the transmitted direction (43.9 % without the displacement), and 0.9 % of these declarations are wrong.

## Try it without installing anything

https://sburakc.github.io/kirchhoff-edge/ solves your own slit or strip exactly in the browser, draws the exact, the Kirchhoff and the displaced far field side by side, shows the 768 test problems and recalculates 36 printed numbers of the article. The same page is stored here as `try_in_browser.html`; it is one file and works without internet.

## Try it in one minute

Python 3 with numpy (the rule) and scipy (exact solvers, tests and tables): `python -m pip install -r requirements.txt`.

    python example.py

computes d for the resistive slit of Fig. 4(b), displaces the ends of the integral and compares the Kirchhoff and the corrected far field with the exact Wiener–Hopf solution (0.1 s). The same in ten lines of your own code:

```python
import numpy as np
import edge_displacement as ed

phi0 = np.radians(60)                    # angle between the incident ray and the screen
z = 0.52 + 0.96j                         # R_e/Z0 of a resistive sheet (Z/Z0 for an impedance screen)
kd = ed.kd(phi0, 'resistive', 'H', z)    # k d of the right edge, eq. (13); the left edge sees pi - phi0
x1, x2 = ed.ends(3.65, phi0, 'resistive', 'H', z, 'slit')         # displaced ends, eq. (24)
psi = np.radians(np.arange(30, 91, 5))                             # observation directions
F_K = ed.far_field(psi, 3.65, phi0, 'resistive', 'H', z, 'slit', corrected=False)   # eq. (4)
F_d = ed.far_field(psi, 3.65, phi0, 'resistive', 'H', z, 'slit')                    # eq. (25)
print(ed.two_fold_estimate(3.65, phi0))  # eq. (27): forward error estimate without the material
```

From the command line, for any edge of Table 1:

    python edge_displacement.py --edge impedance --pol E --z 0.8-0.5j --width 4.2 --phi0 55 --geometry strip

prints k d at both edges, the displaced ends, the first-order correction and its bound (eq. (26)), the two-fold estimate (eq. (27)) and the deviations at which the width is above the safe widths of Table 4.

**Your own problem against the exact solution.**

    python code/exact/compare.py --edge metal --pol H --geometry slit --width 3 --phi0 70 [--second-method]

solves the slit or strip exactly (Wiener–Hopf, a few milliseconds; `--second-method` adds the integral equations) and prints the error of the three Kirchhoff forms without and with the displaced edges at 25 directions.

## Reproduce the article

    python reproduce_tables.py

recomputes Tables 2–4, the numbers of Sections 2–5 and the numbers behind Figs. 2 and 4–7 from the stored records (201 checks, about 4 s). Each line shows where the number appears, the printed value, the value found and PASS or FAIL; the last line counts the checks. The thresholds of Table 4 and Fig. 5 are relearned from the learning set and compared with the frozen file before they are applied to the test set. The output of a complete run is stored in `reproduce_tables_output.txt`.

    python figures/make_figures.py            # Figs. 1-7 from data/ into figures/output/ (matplotlib, about 5 s)
    python tests/test_edge_displacement.py    # 10 tests of the closed form (about 2 s)
    python tests/test_exact_solvers.py        # 5 tests of the exact two-dimensional solvers against the data (about 2 s)
    python tests/test_plates.py               # 5 tests of the three-dimensional codes against the stored runs (about 4 s)

The test functions are plain `test_*` functions without fixtures. `DATA_CARD.md` ends with a table of the computational effort: solutions, problem sizes and the measured times.

## Which file belongs to which part of the article

| Part of the article | Data in `data/` | Script |
|---|---|---|
| Table 1, eqs. (12), (13), (15), (24), (25), (26), (27), (28) | | `edge_displacement.py` |
| Fig. 1(b), near field of a metallic slit | `figures/figure1_near_field.npz` | `code/exact/near_field.py` |
| Fig. 2, current on a 3λ × 3λ plate | `figures/figure2_current.npz` | `code/plates/rooftop_mom.py` |
| Sec. 2.3, Table 2, two exact methods | all sets; `second_method_check.csv` | `code/exact/wiener_hopf.py`, `code/exact/integral_equation.py` |
| Problem sets and their seeds | `*/problems.csv` | `code/sets.py` |
| Sec. 3.2, theorem (random check), Fig. 3 | `figures/figure3_points.csv` | `tests/test_edge_displacement.py`, `reproduce_tables.py` |
| Sec. 3.3, eq. (27), 48 000 cases and the systematic scan | `two_fold/two_fold_cases.csv`, `two_fold/systematic_scan.npz` | `reproduce_tables.py` |
| Sec. 4.1, Table 3 | `forward_set.csv` (6200 problems × 5 angles) | `reproduce_tables.py` |
| Sec. 4.2, Fig. 4 | `learning_set/`, `figure4_far_field.csv` | `reproduce_tables.py` |
| Sec. 4.3, Fig. 5 | `learning_set/`, `test_set/`, `thresholds/learned_thresholds.json`, `earlier_test_set/` | `reproduce_tables.py` |
| Sec. 4.4, Table 4, Fig. 6, Sec. 5 | `metal_scan/metal_scan_summary.npz`, `metal_scan/metal_scan_per_angle.npz`, `metal_scan/metal_wide_angle.csv`, `thresholds/` | `reproduce_tables.py`, `code/extra_scans.py` |
| Sec. 4.5, Fig. 7 | `plates/` | `code/plates/` (three-dimensional codes and the two-dimensional strip), `reproduce_tables.py` |
| Figs. 1–7 | `data/figures/` and the files above | `figures/make_figures.py` |
| Computational effort | `computational_effort.json` | table at the end of `DATA_CARD.md` |

`DATA_CARD.md` explains every file, column, unit and convention.

## How the results are protected against errors

* **Two independent exact methods.** The two-edge Wiener–Hopf solution and the integral equations of the strip current or the aperture field (Nyström and Galerkin methods, no split functions) agree within a median of 8 × 10⁻⁹ w on the 6200 problems of the first set and within 1.4 × 10⁻⁶ of the transmitted amplitude on the far field of 80 further problems.
* **Thresholds fixed before the test.** The thresholds w*(δ) were learned on 768 problems and frozen; the 768 test problems have new materials, new widths and random angles of incidence that are not on the learning grid. `reproduce_tables.py` relearns them and checks that they equal the frozen file.
* **Translated code reproduces the original.** The code was written with Turkish names and comments and translated for this archive. The English Wiener–Hopf solver gives the far fields of the original code within 1.1 × 10⁻¹⁵ of the transmitted amplitude (3072 solutions, two thirds bit for bit); the English integral equations give 77 of the 80 stored check fields bit for bit and the stored transmitted values of 195 sampled problems of the first set within their rounding (7 × 10⁻¹¹). All exact fields of the learning, test and earlier test sets in `data/` were computed with the code of this archive, and the errors derived from them equal the original records within 1.1 × 10⁻¹⁵. The three-dimensional codes reproduce the stored runs bit for bit in the tested cases (metallic 2λ and 3λ squares, resistive and metallic squares of the second code, two-dimensional strips), and the near field of Fig. 1(b) is reproduced exactly. The generators in `code/sets.py` regenerate every stored problem list exactly. Stored records were converted by a script that checks every number for equality with the original.

## Contents

| Path | Content |
|---|---|
| `edge_displacement.py` | the rule: sin θ, ζ, T, P, k d, d, ends, far fields of the three forms, bounds, eq. (27), eq. (28); numpy only |
| `example.py` | the example above with the exact comparison |
| `try_in_browser.html` | the interactive page, one file |
| `overview.png` | the picture above, drawn by `figures/make_figures.py --overview` |
| `reproduce_tables.py`, `reproduce_tables_output.txt` | all checked numbers of the article |
| `tests/` | unit tests of the closed form, the exact solvers and the three-dimensional codes |
| `figures/make_figures.py` | Figs. 1–7 from the stored data (matplotlib) |
| `code/exact/wiener_hopf.py` | first exact method: two-edge Wiener–Hopf far field of slits and strips (numpy) |
| `code/exact/integral_equation.py` | second exact method: integral equations (numpy, scipy) |
| `code/exact/compare.py` | your own slit or strip against the exact solution |
| `code/exact/near_field.py` | near field of a metallic slit (Fig. 1(b)) |
| `code/plates/rooftop_mom.py` | first three-dimensional method of moments: thin metallic plate, rooftop basis, Galerkin, FFT, GMRES |
| `code/plates/mixed_potential.py` | second three-dimensional code: mixed potential, Glisson–Wilton scheme, metallic and resistive plates |
| `code/plates/strip_2d.py` | two-dimensional metallic strip with the basis of the first three-dimensional code |
| `code/extra_scans.py` | scan of 540 resistive sheets and impedance screens (unknown edge, Sec. 4.4) and of metal over all directions (Sec. 5); about 1 min with 8 processes |
| `code/sets.py` | generators of the problem sets from their seeds |
| `data/` | exact fields, problem lists, thresholds, metal scan, two-fold test, plates, figure data, computational effort; see `DATA_CARD.md` |

## Scope and limits

* **First order.** d removes the first-order error around the transmitted direction. The interaction of the two edges is not contained; it grows as the slit becomes narrower (median error 5.7 % between 0.5λ and 1λ, 24.5 % without the displacement). The thresholds and statistics are for w ≥ 1λ.
* **Angles.** The thresholds of Table 4 hold for 45° ≤ φ0 ≤ 90°; they grow for smaller angles (Sec. 5 gives φ0 ≥ 30° for metal). Near the screen (ψ < 10°) the gain is small, and these directions are excluded.
* **Surface waves.** Almost lossless sheets that guide a surface wave (phase of R_e or Z beyond about ±70° in the supporting polarization) are outside eq. (27), and the thresholds of Table 4 do not protect there; use an exact solution. `edge_displacement.py` prints a warning.
* **Unknown edge.** For |δ| ≤ 30° and a phase within ±70°, the largest values of the metal rows of Table 4 can be used (12.1λ for the Kirchhoff integral, 8.5λ with the displaced edge). At a single deviation a resistive sheet can need more than metal.
* **Far directions.** The displaced ends are complex, and one of the two terms can grow as exp(|kd||τ|). For φ0 < 45° use the displaced integral only around the transmitted direction (Sec. 5).
* **Thin screens.** Metallic, resistive (one resistivity) and impedance (equal on both faces) screens of zero thickness. Sheets with independent electric and magnetic resistivities and thick edges are not included. The field reflected by an impedance screen needs a second number.
* **Plates.** The three-dimensional codes treat thin flat plates at normal incidence and give the forward amplitude.
* **Not included:** the per-angle errors of the dense metal scan at the 45 intermediate angles and at 30°–44° (their maxima over the angles are stored, which is what the thresholds use). Fig. 2(a) is drawn as a matplotlib surface; the article renders the same data differently. In Fig. 7 the colours of the curves differ from the article, the data are the same.

## Requirements

Python 3.10 or newer with numpy (≥ 2.0); scipy (≥ 1.14) for the integral equations, the three-dimensional codes, the tests and `reproduce_tables.py`; matplotlib (≥ 3.9) for `figures/make_figures.py`. Tested with Python 3.13, numpy 2.5.4, scipy 1.18.1 and matplotlib 3.11.2 on macOS. `edge_displacement.py` and `code/exact/wiener_hopf.py` need numpy only.

## AI assistance

The scripts were written with the assistance of AI tools and checked by the author's verification protocol. The article contains the AI use statement.

## Licence and citation

The scripts are under the MIT licence (`LICENSE`), the data under CC BY 4.0 (`LICENSE-DATA.md`). Please cite the article and this record (`CITATION.cff`).
