"""Tests of the three-dimensional codes in code/plates against the stored runs (about 6 s).

Run with  python tests/test_plates.py  (numpy and scipy)."""
import csv
import os
import sys
import time

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(HERE, 'code', 'plates'))
import rooftop_mom
import mixed_potential
import strip_2d

DATA = os.path.join(HERE, 'data', 'plates')


def _rows(name):
    with open(os.path.join(DATA, name)) as fh:
        return list(csv.DictReader(fh))


def test_rooftop_metal_square():
    """2 lambda square, 24 cells per wavelength, and the 1 lambda square of the power check."""
    for s, wx, cells in (('square', '2.0', '24'), ('power_check', '1.0', '20')):
        r = [x for x in _rows('metal_plate_runs.csv') if x['set'] == s and x['wx'] == wx and x['wy'] == wx and x['cells_per_wavelength'] == cells][0]
        out, L, x = rooftop_mom.run(float(wx), float(wx), int(cells), restart=int(r['gmres_restart']), power=s == 'power_check')
        stored = complex(float(r['ratio_re']), float(r['ratio_im']))
        assert abs(out['ratio'] - stored) < 1e-10, (s, out['ratio'], stored)
        assert out['unknowns'] == int(r['unknowns'])
        if s == 'power_check':
            assert abs(out['power_ratio'] - float(r['power_ratio'])) < 1e-9


def test_mixed_potential_resistive_and_metal():
    """Coarse mesh of the resistive square R_e = Z0/2, a = 2 lambda (40 cells per wavelength), and of the
    metallic square of the second code (20 cells per wavelength)."""
    R = _rows('resistive_plate_runs.csv')
    for rr in ('0.5', '0.0'):
        r = [x for x in R if x['set'] == 'square' and x['r_re'] == rr and x['r_im'] == '0.0' and x['a'] == '2.0'][0]
        cells = int(r['cells_per_wavelength_coarse'])
        n = round(2.0 * cells)
        e, info, it = mixed_potential.solve(2.0, 2.0, n, n, complex(float(rr), 0))
        val = e * 2 * 3.141592653589793 * 2.0
        stored = complex(float(r['eps_ka_coarse_re']), float(r['eps_ka_coarse_im']))
        assert info == 0 and it == int(r['iterations_coarse']), (it, r['iterations_coarse'])
        assert abs(val - stored) < 1e-9, (rr, val, stored)


def test_mixed_potential_extrapolated():
    """Both meshes and the extrapolation of the resistive square R_e = Z0/2, a = 2 lambda (40 and 80 cells per wavelength)."""
    r = [x for x in _rows('resistive_plate_runs.csv') if x['set'] == 'square' and x['r_re'] == '0.5' and x['r_im'] == '0.0' and x['a'] == '2.0'][0]
    o = mixed_potential.eps_ka('square', 2.0, 0.5, int(r['cells_per_wavelength_coarse']))
    stored = complex(float(r['eps_ka_extrapolated_re']), float(r['eps_ka_extrapolated_im']))
    assert abs(o['extrapolated'] - stored) < 1e-9 and o['iterations'] == [int(r['iterations_coarse']), int(r['iterations_fine'])]


def test_figure2_current():
    """The current of Fig. 2 (3 lambda square, 48 cells per wavelength, 41 184 unknowns) and the stored forward ratio."""
    import numpy as np
    z = np.load(os.path.join(HERE, 'data', 'figures', 'figure2_current.npz'))
    out, L, x = rooftop_mom.run(3.0, 3.0, 48, restart=200, maxiter=40)
    Jx, Jy = L.split(x)
    r = [q for q in _rows('metal_plate_runs.csv') if q['set'] == 'square' and q['wx'] == '3.0' and q['cells_per_wavelength'] == '48'][0]
    assert out['unknowns'] == 41184 and abs(out['ratio'] - complex(float(r['ratio_re']), float(r['ratio_im']))) < 1e-10
    assert np.max(abs(Jy - z['Jy'])) < 1e-9 and np.max(abs(Jx - z['Jx'])) < 1e-9


def test_strip_2d():
    """Two-dimensional strip of width 1 and 2 lambda (Richardson from 48 and 96 cells per wavelength)."""
    for r in _rows('strip_2d_forward.csv')[:9:8]:
        for pol in 'EH':
            v = strip_2d.strip_extrapolated(float(r['width']), pol)[0]
            assert abs(v - complex(float(r['ratio_%s_re' % pol]), float(r['ratio_%s_im' % pol]))) < 1e-10, (r['width'], pol)


if __name__ == '__main__':
    names = [n for n in sorted(globals()) if n.startswith('test_')]
    for n in names:
        t = time.time()
        globals()[n]()
        print('PASS', n, '(%.1f s)' % (time.time() - t))
    print('%d tests passed' % len(names))
