# Data card

## Conventions
* **Units.** Lengths in wavelengths (λ = 1, k = 2π), angles in degrees, time factor exp(jωt).
* **Geometry.** A thin screen on y = 0 with a slit of width w, or the complementary strip; invariant along z. Incident wave u^i = exp[jk(x cos φ0 + y sin φ0)]; φ0 is the angle between the incident ray and the screen (90° = normal incidence). The observation angle behind the screen is ψ, and the deviation from the transmitted direction is δ = ψ − φ0. u = E_z in E polarization and H_z in H polarization.
* **Edges** (`edge`, Table 1 of the article): `metal` (perfect conductor; z ignored, stored as 0), `resistive` (sheet with surface resistivity R_e, z = R_e/Z0), `impedance` (opaque screen with the impedance Z on both faces, z = Z/Z0). All stored materials are passive, Re z ≥ 0. `geometry` is `slit` or `strip`, `polarization` (or `pol`) is `E` or `H`.
* **Normalized far field W.** The exact far field with the plane-wave amplitude 1 − T, the sign and the factor sin φ0 of the geometry and the common distance factor removed, so that the Kirchhoff integral of eq. (4) equals w in the transmitted direction. It is directly comparable with `edge_displacement.far_field()`. `code/exact/wiener_hopf.amplitude_factor()` gives the removed factor b (F = b·W). The relative error of the article is |F_model − W| / |W(δ = 0)|.
* **Directions.** Far fields are stored for δ = −60°, −55°, …, 60° (25 values, `delta_deg`). The article uses ψ ≥ 10°; values with ψ < 10° (grazing directions and the extension to ψ ≤ 0) are diagnostic only, except for the statement about ψ = 5° in Sec. 4.2.
* **Numbers** are stored as written by the programs; CSV files use the shortest decimal representation that reproduces the binary64 value. Complex numbers are split into `_re` and `_im` columns.
* **Exact methods.** `wh`: two-edge Wiener–Hopf solution (`code/exact/wiener_hopf.py`), 26 Gauss nodes unless stated. `ie`: integral equations of the strip current or the aperture field (`code/exact/integral_equation.py`).

## `data/forward_set.csv` (Sec. 2.3, Sec. 4.1, Table 3)
First set: 6200 problems, transmitted direction (δ = 0) at five angles φ0 = 90°, 75°, 60°, 45°, 30°; one row per problem and angle (31 000 rows).

| Column | Meaning |
|---|---|
| `problem_id` | 0–3999 resistive (strip E, strip H, slit E, slit H, 1000 each), 4000–5999 impedance (strip, slit), 6000–6199 metallic strips (E and H alternating) |
| `edge`, `geometry`, `polarization`, `width`, `z_re`, `z_im` | the problem; |R_e/Z0| in [0.02, 3], |Z/Z0| in [0.03, 30], phase in [−90°, 90°], w in [0.5, 20], log-uniform scrambled Sobol points (`code/sets.first_set`) |
| `phi0_deg` | angle of incidence |
| `W_wh_re`, `W_wh_im` | W(δ = 0) by the Wiener–Hopf method (14 nodes, rounded to 10⁻¹⁰) |
| `W_ie_re`, `W_ie_im` | W(δ = 0) by the integral equations (rounded to 10⁻¹⁰); Table 3 uses this column, and the Wiener–Hopf column gives the same printed values |
| `ie_refined` | number of sub-solutions (0–2; an impedance screen combines two) that were repeated with a finer discretization because the two methods differed by more than 2 × 10⁻⁶ w; the value closer to the Wiener–Hopf result was kept (`integral_equation.forward_set_procedure`) |

Impedance screens are stored as E polarization with z = Z/Z0. The H polarization of a screen with Z/Z0 = 1/z gives the same W (Table 1). The metallic values of `W_wh` were computed with R_e = 10⁻⁹ Z0 instead of a perfect conductor; the difference is below 10⁻⁸ w.

## `data/learning_set/` (Table 2, Secs. 4.2–4.4, Figs. 4–6)
768 problems, 64 for each edge, polarization and geometry (`stratum` 0–11), w in [1, 20], seed 20261228 (`code/sets.stratified`).

| File | Content |
|---|---|
| `problems.csv` | `problem_id`, `stratum`, `edge`, `polarization`, `geometry`, `width`, `z_re`, `z_im`, `second_method_check` (1 for the 40 problems also solved by the integral equations) |
| `far_field.npz` | `W` (768 × 10 × 25, complex), `phi0_deg` = 45, 50, …, 90, `delta_deg`, `nodes` = 26. The thresholds use all ten angles; Sec. 4.2 uses 45°, 60° and 90° |

## `data/test_set/` (Sec. 4.3, Fig. 5)
768 new problems (new materials and widths), each with three random angles of incidence between 45° and 90°, seed 20261230 (`code/sets.test_set`).

| File | Content |
|---|---|
| `problems.csv` | as above, without `stratum`; `phi0_1_deg`, `phi0_2_deg`, `phi0_3_deg` |
| `far_field.npz` | `W` (768 × 3 × 25, 26 nodes), `W_60_nodes` (the same with 60 nodes), `phi0_deg` (768 × 3), `delta_deg` |

## `data/earlier_test_set/` (Sec. 4.3, earlier test)
768 further problems at φ0 = 90°, 60°, 45° only, seed 20261229. `problems.csv` and `far_field.npz` (`W` 768 × 3 × 25, `phi0_deg` = 90, 60, 45). `thresholds_earlier.json`: the thresholds of that test, learned from the learning set at 45°, 60° and 90° and frozen before the earlier test set was solved, for the three forms (`form` FK, RS, PO) and both integrals (`integral` Kirchhoff, corrected): `delta_deg`, `phi0_deg_used` (angles with ψ ≥ 10°), `threshold` (λ), `learning_cases`, `learning_failures`.

## `data/second_method_check.csv` (Sec. 2.3)
The 80 problems of the learning and earlier test sets with `second_method_check` = 1: `set`, `problem_id`, `phi0_deg` (90, 60, 45), `delta_deg`, `W_wh_*` (26 nodes) and `W_ie_*` (integral equations), 6000 rows. The largest difference is 1.42 × 10⁻⁶ of |W(δ = 0)|. The `W_ie` values were recomputed with the code of this archive. For 3 of the 80 problems they differ from the original records by up to 1.5 × 10⁻⁷ of |W(0)|; a re-run of the original code gives the stored values bit for bit, and they agree with the Wiener–Hopf field to 1.5 × 10⁻¹⁰. The largest difference over the 80 problems is the same in both.

## `data/thresholds/learned_thresholds.json` (Sec. 4.3, Table 4, Fig. 5)
`delta_deg` and the thresholds w*(δ) (λ, unrounded) of the Fresnel–Kirchhoff integral without (`Kirchhoff`) and with (`corrected`) the displaced edges: the smallest width above which the one-sided 95 % Clopper–Pearson limit of the share of learning problems with an error above 5 % at any of the ten angles with ψ ≥ 10° is at most 5 %. Table 4 rounds them up to 0.1λ.

## `data/thresholds/unknown_edge_scan.csv` (Sec. 4.4)
540 resistive sheets and impedance screens (both polarizations, slit and strip, phases 0, ±25°, ±50°, ±65°, ±70°, 7 or 8 magnitudes in the ranges of Table 2), 68 widths from 8.5λ to 20λ and φ0 = 45°, 47°, 50°, 55°, 60°, 70°, 80°, 90°. `max_error_kirchhoff`: largest error for w ≥ 12.1λ, `max_error_corrected`: largest error for w ≥ 8.5λ, both for |δ| ≤ 30° and ψ ≥ 10°. Written by `code/extra_scans.py`.

## `data/metal_scan/metal_wide_angle.csv` (Sec. 5)
Metallic strip, largest error of the two integrals over ψ = 10°, 11°, …, 170° (`max_error_*`) and over |δ| ≤ 30° (`max_error_30_*`), for w = 7, 7.1, …, 20 and φ0 = 45°, 46°, …, 90° (12 052 rows), followed by two rows for w = 10 and φ0 = 30°. By the Babinet principle the slit has the same errors in the other polarization. Written by `code/extra_scans.py`.

## `data/metal_scan/metal_scan_summary.npz` (Sec. 4.4, Table 4, Fig. 6(a), Sec. 5)
Metal, 841 widths (`width`: 1 to 20 with steps of 0.025, 20.25 to 40 with 0.25), four `cases` (E strip, E slit, H strip, H slit), two `integrals` (Kirchhoff, corrected; Fresnel–Kirchhoff form), 25 deviations. Each array holds the largest relative error over the angles of incidence with ψ ≥ 10°:

| Array | Shape | Angles |
|---|---|---|
| `max_error_45_90` | 4 × 841 × 25 × 2 × 3, float32 | φ0 = 45°, 46°, …, 90° with φ0 ≥ `lower_bounds_45_90` = 45, 50, 60 |
| `max_error_midpoints` | 4 × 841 × 25 × 2, float32 | the 45 intermediate angles 45.5°, 46.5°, …, 89.5° (check of the thresholds) |
| `max_error_30_44` | 4 × 841 × 25 × 2 × 3, float64 | φ0 = `lower_bound`, …, 44° with `lower_bounds_30_44` = 30, 35, 40 (Sec. 5); combine with `max_error_45_90[..., 0]` for φ0 ≥ 30° |

A threshold is the smallest calculated width above which the error never exceeds 5 % (both geometries, both polarizations, all angles), rounded up to 0.1λ; see `safe()` in `reproduce_tables.py`. The errors at 45°–90° are the original single-precision records of the scan; those at 30°–44° were computed for this archive with the same solver. `metal_scan_per_angle.npz` holds the per-angle errors at 45°–90°: `error` (2 × 841 × 46 × 25 × 2, float32; `cases` E strip and H strip, `phi0_deg`, `delta_deg`, `integrals`). By the Babinet principle the E-polarized slit has the same errors as the H-polarized strip and the H-polarized slit those of the E-polarized strip; the original records are identical bit for bit for ψ ≥ 0, so that only the two strips are stored. The per-angle errors at the intermediate angles and at 30°–44° are not stored.

## `data/two_fold/two_fold_cases.csv` (Sec. 3.3)
16 000 random problems with four random angles of incidence between 45° and 90°, w in [1, 20], seed 20261231 (`code/sets.two_fold_set`); one row per problem and angle (64 000 rows). `group` = `phase_within_70` (12 000 problems, 48 000 cases; phase of R_e or Z within ±70°, metal included) or `phase_70_to_90` (4000 problems, 1344 of them metallic; 2656 have a phase beyond ±70°). `W_re`, `W_im`: exact W(δ = 0). `ratio` = |W/w − 1| · 2π w sin²φ0, the total deviation divided by the right-hand side of eq. (26); eq. (27) holds when `ratio` < 2. The values were computed with 26 nodes; the original test used 14 nodes, and the ratios differ by at most 1.1 × 10⁻⁷.

`systematic_scan.npz` (Sec. 3.3, "a separate systematic scan"): `ratio` with the same definition on a grid, shape 8 × 7 × 14 × 2 × 40 × 4: eight material classes (`edge` resistive or impedance, `polarization`, `phase_sign` = sign of the phase of R_e or Z), `phase_deg` = 89.8, 89, 87, 85, 80, 70, 60, `magnitude` = |R_e/Z0| or |Z/Z0| from 0.05 to 3 (14 log-spaced values), `geometry` strip and slit, `width` from 1 to 20 (40 log-spaced values), `phi0_deg` = 45, 60, 75, 90; Wiener–Hopf with 40 nodes. Recomputed for this archive; the largest ratio of every class and phase equals the original record to the two printed decimals.

## `data/figure4_far_field.csv` (Fig. 4)
The two examples of Fig. 4 at φ0 = 60° on a 0.1° grid (δ from −60° to 60°): `example` (`metal_slit_E`, learning problem 101; `resistive_slit_H`, learning problem 477), `width`, `z_re`, `z_im`, `phi0_deg`, `delta_deg`, `W_re`, `W_im`.

## `data/plates/` (Sec. 4.5, Figs. 2 and 7)
| File | Content |
|---|---|
| `metal_plate_runs.csv` | 233 runs of the first three-dimensional method of moments (`code/plates/rooftop_mom.py`; thin perfectly conducting rectangular plate at normal incidence, electric field integral equation, rooftop basis on a uniform grid, Galerkin testing, exact FFT matrix-vector products, GMRES). E^i along y. `wx`: side along x, i.e. the length w⊥ of the sides perpendicular to E^i; `wy`: length w∥ of the sides parallel to E^i (λ). `cells_per_wavelength`, `Nx`, `Ny`, `unknowns`; `ratio` = forward amplitude / physical optics = ∫J_y dS/(2A); `cross_polarized` = magnitude of the cross-polarized forward amplitude; GMRES `gmres_restart`, `matrix_vector_products`, `relative_residual`, `gmres_info` (0 = converged); `solve_time_s`, `total_time_s`; `power_ratio` = scattered/extinguished power (optical theorem, set `power_check`). Sets: `square` (a = 2–8, step 0.125, 24 and 48 cells/λ), `rectangle_2to1` (short side a = 2–5, both orientations), `long_plate` (strip limit), `power_check`, `square_fine_mesh` (12 and 96 cells/λ; with `square` a convergence check of four sizes). ε = 2 ratio(48) − ratio(24) − 1 (Richardson); Fig. 7 shows ε·ka with a the short side |
| `resistive_plate_runs.csv` | 190 runs of the second three-dimensional code (`code/plates/mixed_potential.py`; mixed potential, Glisson–Wilton scheme, E^i along x): `set` = `square`, `E_parallel_long` (E^i along the side 2a), `E_parallel_short`; `r_re`, `r_im` = R_e/Z0 (0 = metallic square of the second code, 30 runs; 160 resistive runs); `a` (short side); `cells_per_wavelength_coarse` (20 for metal, 40 for resistive plates; the fine mesh has twice as many); ε·ka on the coarse and the fine mesh and the linear extrapolation; GMRES iterations |
| `resistive_plate_mesh_check.csv` | 16 resistive cases repeated with 80 and 160 cells per wavelength; the difference of the extrapolated values is below 0.008 |
| `strip_2d_forward.csv` | two-dimensional metallic strip at normal incidence (`code/plates/strip_2d.py`, Galerkin method, Richardson extrapolation from 48 and 96 cells/λ), forward amplitude / physical optics for E and H, w = 1–10 (step 0.125) |
| `strip_2d_fine.csv` | the same solver, ε = ratio − 1, w = 2–10 with steps of 1/24 (`width_times_24`); the dashed lines of Fig. 7(a)–(c) |

## `data/figures/` (Figs. 1–3)
| File | Content |
|---|---|
| `figure1_near_field.npz` | Fig. 1(b): total field `Hz` = H_z/H^i multiplied by the constant phase factor −j (complex, 240 × 281, y by x) of a metallic slit, H polarization, `width` = 3, `phi0_deg` = 60, on the grid `x` (−3.5 to 3.5) and `y` (−4.5 to 1.5 without y = 0). The slit lies between x = −1.5 and 1.5 on y = 0; the wave comes from y > 0, and y < 0 is the transmitted side. Computed by the Babinet principle from the current of the complementary strip (`code/exact/near_field.py`) |
| `figure2_current.npz` | Fig. 2: current of the 3λ × 3λ metallic plate at normal incidence, 48 cells per wavelength (`cell` = 1/48), 41 184 unknowns. `Jx` (143 × 144) at x = i·cell, y at cell centres; `Jy` (144 × 143) at x at cell centres, y = j·cell; `J_PO` = 2 (physical optics current for E^i = 1, η = 1); `ratio` = forward amplitude / physical optics. Recomputed with `code/plates/rooftop_mom.py`; the ratio equals the stored run bit for bit |
| `figure3_points.csv` | Fig. 3: 3000 random resistive sheets and 3000 random impedance screens (seed 20261229; |R_e/Z0| in [0.02, 3], |Z/Z0| in [0.03, 30], phase in [−90°, 90°]); `material_id`, `edge`, `z_re`, `z_im`, `polarization`, `phi0_deg` (90, 45, 135), `kd_re`, `kd_im` = k d of eq. (13) |

## `data/computational_effort.json`
The numbers of the table below: `machine`, `recorded` (times stored with the runs) and `sampled` (measured when this archive was prepared).

## Problem lists and seeds
`code/sets.py` regenerates every list from its seed (verified with numpy 2.5.4 and scipy 1.18.1; other scipy versions may scramble the Sobol points differently, and the stored lists are authoritative).

## Computational effort
The run records do not name the computer. The records that store the process settings (learning set, earlier test set) show macOS, and no record indicates another machine. The computer used when this archive was prepared is an Apple Mac Studio (Mac17,14, Apple M5 Max, 18 cores: 6 in performance level 0 and 12 in level 1, 36 GiB). "Recorded" times were stored with the runs. Where no time was stored, the time per problem was measured on a sample with the code of this archive (one process, one thread, other jobs running on the computer); no total is given for these sets. WH: Wiener–Hopf method (6 × n Gauss nodes along the cut for each of the two coupled functions, plus surface-wave poles); IE: integral equations.

| Set | Solutions | Size of one solution | Time | Kind |
|---|---|---|---|---|
| First set (Table 3) | 6200 problems × 5 angles, both methods; 8200 IE systems, 517 repeated on a finer discretization | IE: median 66, largest 2340 unknowns; WH: n = 14 | IE 1867 s CPU, WH 161 s CPU in total | recorded |
| Learning set at 45°, 60°, 90° (Sec. 4.2) | 768 problems × 3 angles × 25 directions (WH with n = 14 and 26); 40 problems also by IE | n = 26 | 53.5 s wall in total; 0.0228 s per problem, 0.924 s with IE | recorded |
| Earlier test set | 768 × 3 × 25 (WH with n = 14 and 26); 40 also by IE | n = 26 | 128.4 s wall in total; 0.0488 s per problem, 2.32 s with IE | recorded |
| Learning set at ten angles (thresholds) | 768 × 10 × 25 | n = 26 | 0.005 s per problem | sample of 100 problems |
| Test set (Sec. 4.3) | 768 × 3 × 25, with n = 26 and 60 | n = 26, 60 | 0.018 s per problem (both n) | sample of 100 problems |
| Second method, far field (80 problems) | 80 × 3 × 25 | IE | 0.0437 s per problem | sample of 10 problems |
| Metal, dense scan (Table 4) | 3364 problems × 46 angles × 25 directions, and 45 intermediate angles | n = 26, closed-form split functions | 0.0012 s per problem (46 angles) | sample of 160 problems |
| Two-fold estimate (Sec. 3.3) | 16 000 problems × 4 angles | n = 26 | 0.0039 s per problem | sample of 200 problems |
| Systematic scan (Sec. 3.3) | 62 720 problems × 4 angles | n = 40 | 0.0084 s per problem | sample of 200 problems |
| Metallic plates, first 3D code (Sec. 4.5) | 233 runs, 118610 GMRES matrix-vector products | median 48951, largest 294144 unknowns | 3307 s wall in total, longest run 440 s (two processes with two threads) | recorded |
| Fig. 2 current | 1 | 41184 unknowns, 400 GMRES products | 2.54 s | recorded |
| Metallic squares, second 3D code | 30 squares, 2 meshes each | up to 76 440 unknowns | 0.7722 s for a = 2λ | sample of 1 problem |
| Resistive plates, second 3D code | 160 plates, 2 meshes each | up to 306 544 unknowns | 1.74 s per plate (a = 2, 3, 4λ: 0.6, 1.5, 3.1 s) | sample of 3 problems |
| Mesh check (80 and 160 cells/λ) | 16 plates, 2 meshes each | up to 408 640 unknowns | 3.88 s for the square a = 2λ (204 160 unknowns) | sample of 1 problem |
| Fig. 1(b) near field | 67440 field points | 408 Nystrom nodes (current), 48 points per panel (field) | 41.4 s | recorded |
