"""Tests of the exact solvers in code/exact against the stored data and against each other.

Run with  python tests/test_exact_solvers.py  (numpy and scipy, a few seconds)."""
import csv
import os
import sys
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'code', 'exact'))
sys.path.insert(0, os.path.join(HERE, 'code'))
import wiener_hopf as wh
import integral_equation as ie
import sets

DATA = os.path.join(HERE, 'data')


def _problems(path):
    with open(os.path.join(DATA, path)) as fh:
        rows = list(csv.DictReader(fh))
    return [dict(edge=r['edge'], pol=r['polarization'], geometry=r['geometry'], width=float(r['width']),
                 z=complex(float(r['z_re']), float(r['z_im'])), **({'phi0_deg': [float(r['phi0_%d_deg' % j]) for j in (1, 2, 3)]}
                                                                   if 'phi0_1_deg' in r else {})) for r in rows]


def test_wiener_hopf_reproduces_test_set():
    """One problem of each of the 12 strata of the test set, all 25 directions, 26 nodes."""
    P = _problems('test_set/problems.csv')
    z = np.load(os.path.join(DATA, 'test_set', 'far_field.npz'))
    for i in range(0, 768, 64):
        W = wh.far_field(P[i], P[i]['phi0_deg'])
        assert np.max(abs(W - z['W'][i]) / abs(z['W'][i][:, [12]])) < 1e-12, i


def test_second_method_agrees():
    """Integral equations against Wiener-Hopf for four problems (25 directions, 3 angles)."""
    cases = [dict(edge='metal', pol='H', geometry='slit', width=2.3),
             dict(edge='resistive', pol='E', geometry='strip', width=2.7, z=0.4 + 0.3j),
             dict(edge='resistive', pol='H', geometry='slit', width=1.9, z=0.6 - 0.2j),
             dict(edge='impedance', pol='E', geometry='strip', width=2.2, z=1.5 - 0.8j)]
    for p in cases:
        a = wh.far_field(p, [90, 60, 45])
        b = ie.far_field(p, [90, 60, 45])
        psi = np.array([90, 60, 45])[:, None] + wh.DELTA
        assert np.max((abs(a - b) / abs(a[:, [12]]))[psi >= 10]) < 1e-5, p


def test_forward_set_sample():
    """Wiener-Hopf (14 nodes) and the integral equations against the stored first set (transmitted direction)."""
    with open(os.path.join(DATA, 'forward_set.csv')) as fh:
        rows = list(csv.DictReader(fh))
    for pid in (5, 1234, 2501, 3777, 4100, 5099, 6101):
        r = rows[5 * pid:5 * pid + 5]
        p = dict(edge=r[0]['edge'], pol=r[0]['polarization'], geometry=r[0]['geometry'], width=float(r[0]['width']),
                 z=complex(float(r[0]['z_re']), float(r[0]['z_im'])))
        fd = [float(x['phi0_deg']) for x in r]
        Wwh = np.array([complex(float(x['W_wh_re']), float(x['W_wh_im'])) for x in r])
        Wie = np.array([complex(float(x['W_ie_re']), float(x['W_ie_im'])) for x in r])
        tol = 2e-8 if p['edge'] == 'metal' else 2e-9          # the stored metal values used R_e = 1e-9 Z0
        assert np.max(abs(wh.far_field(p, fd, [0.], nodes=14)[:, 0] - Wwh)) < tol * p['width'], pid
        if p['width'] < 8:                                     # stored values are rounded to 1e-10
            assert np.max(abs(ie.forward_set_procedure(p, fd) - Wie)) < 2e-10, pid


def test_set_generators():
    """The generators of code/sets.py give the stored test set (requires the same scipy version)."""
    P = _problems('test_set/problems.csv')
    G = sets.test_set()
    same = sum(g['width'] == p['width'] and g['z'] == p['z'] and g['phi0_deg'] == p['phi0_deg'] for g, p in zip(G, P))
    import scipy
    if scipy.__version__ == '1.18.1':
        assert same == len(P)
    elif same != len(P):
        print('note: scipy %s scrambles the Sobol points differently; %d of %d problems equal (the stored list is authoritative)' % (scipy.__version__, same, len(P)))


def test_near_field_rows():
    """Three rows of the near field of Fig. 1(b) recomputed with code/exact/near_field.py."""
    import near_field
    z = np.load(os.path.join(DATA, 'figures', 'figure1_near_field.npz'))
    F = near_field.slit_field(float(z['width']), float(z['phi0_deg']))
    rows = [0, 119, 239]
    X, Y = np.meshgrid(z['x'], z['y'][rows])
    assert np.max(abs(F(X, Y) - z['Hz'][rows])) < 1e-10


if __name__ == '__main__':
    names = [n for n in sorted(globals()) if n.startswith('test_')]
    for n in names:
        globals()[n]()
        print('PASS', n)
    print('%d tests passed' % len(names))
