"""Unit tests of edge_displacement.py.

Run with  python tests/test_edge_displacement.py  (numpy and scipy).
scipy is used only for the independent quadratures of equations (8) and (10)."""
import os
import sys
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import edge_displacement as ed

pi = np.pi
RNG = np.random.default_rng(20261229)


def _quad_c(fun, a, b):
    re = quad(lambda u: fun(u).real, a, b, limit=400, epsabs=1e-14, epsrel=1e-12)[0]
    im = quad(lambda u: fun(u).imag, a, b, limit=400, epsabs=1e-14, epsrel=1e-12)[0]
    return re + 1j * im


def Lambda_quad(phi0, s):
    """Equation (10) by quadrature, substitution s' = cosh(u)."""
    c = np.cos(phi0)
    return _quad_c(lambda u: np.arctan(s / np.sinh(u)) * np.sinh(u) / (np.cosh(u) + c) ** 2 / pi, 0, 60)


def G_difference(s, t, tau):
    """G(t) - G(t + tau) of equation (8) by quadrature."""
    return _quad_c(lambda u: np.arctan(s / np.sinh(u)) * np.sinh(u)
                   * (1 / (np.cosh(u) - t) - 1 / (np.cosh(u) - t - tau)) / pi, 1e-12, 40)


def R_ratio(tau, phi0, s, ze):
    """Equation (9) with the Fresnel-Kirchhoff factor B of equation (5)."""
    t = -np.cos(phi0)
    cpsi = np.cos(phi0) - tau
    B = (np.sin(phi0) + np.sqrt(1 - cpsi ** 2)) / (2 * np.sin(phi0))
    return np.exp(G_difference(s, t, tau)) / B * (ze + (1 - ze) * np.sqrt((1 + t + tau) / (1 + t)))


def test_metal():
    """Equation (14): kd = +j/(2 sin^2 phi0) in E and -j/(2 sin^2 phi0) in H, all three forms at 90 deg."""
    for f in np.radians([30, 45, 60, 75, 90, 120, 150]):
        assert abs(ed.kd(f, 'metal', 'E') - 1j / (2 * np.sin(f) ** 2)) < 1e-14
        assert abs(ed.kd(f, 'metal', 'H') + 1j / (2 * np.sin(f) ** 2)) < 1e-14
        assert abs(abs(ed.displacement(f, 'metal', 'E')) - ed.displacement_bound(f)) < 1e-15
    for form in ed.FORMS:
        assert abs(ed.kd(pi / 2, 'metal', 'E', form=form) - 0.5j) < 1e-15


def test_resistive_square():
    """Equation (29): R_e = Z0/2 gives eps ka = (4/pi - 1) j = 0.273j to first order."""
    kdE = ed.kd(pi / 2, 'resistive', 'E', 0.5, 'PO')
    kdH = ed.kd(pi / 2, 'resistive', 'H', 0.5, 'PO')
    first_order = -2 * (kdE + kdH)
    assert abs(first_order - (4 / pi - 1) * 1j) < 1e-14
    assert abs(first_order - 0.273j) < 5e-4
    a = 300.0       # the product form of equation (28) tends to the first-order value
    assert abs(ed.plate_deviation(a, a, 'resistive', 0.5) * ed.k * a - first_order) < 1e-3
    assert abs(ed.plate_deviation(a, 2 * a, 'metal') * ed.k * a - 0.5j) < 1e-3   # E^i parallel to the short side
    assert abs(ed.plate_deviation(2 * a, a, 'metal') * ed.k * a + 0.5j) < 1e-3   # E^i parallel to the long side


def test_absorbing_screen():
    """Z = Z0 at normal incidence: kd = -0.068j, seven times smaller than metal; zero at sin(theta) = 1.341."""
    for pol in 'EH':
        v = ed.kd(pi / 2, 'impedance', pol, 1.0)
        assert abs(v - 0.5j * (0.5 - 2 / pi)) < 1e-14
        assert abs(v - (-0.068j)) < 5e-4 and abs(v.real) < 1e-15
        assert abs(0.5 / abs(v) - 7.32) < 0.01
    # kd(pi/2) = j(zeta - P)/2 with zeta = s/(s+1); the zero of Im(kd) for real s = sin(theta)
    lo, hi = 1.05, 2.0
    g = lambda s: ed.kd(pi / 2, 'impedance', 'H', s).imag
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g(lo) * g(mid) > 0 else (lo, mid)
    assert abs(lo - 1.341) < 5e-4


def test_P_limits_and_closed_form():
    """Equation (12) against equation (11) with Lambda by quadrature; limits 1 and 0; 2/pi."""
    assert abs(ed.P(1.0, 0) - 1) < 1e-15 and ed.P(1.0, np.inf) == 0
    assert abs(ed.P(1.0, 1e-8) - 1) < 1e-7 and abs(ed.P(1.0, 1e8)) < 1e-6
    assert abs(ed.P(pi / 2, 1.0) - 2 / pi) < 1e-14
    for _ in range(25):
        f = RNG.uniform(0.15, pi - 0.15)
        s = 10 ** RNG.uniform(-1.5, 1.5) * np.exp(1j * RNG.uniform(-pi / 2, pi / 2) * 0.98)
        assert abs(ed.P(f, s) - (1 - 2 * (1 + np.cos(f)) * Lambda_quad(f, s))) < 1e-10


def test_removable_points():
    """theta = phi0 and theta = pi - phi0: finite value, continuous and equal to the quadrature."""
    for f in (0.3, 0.7, 1.2, pi / 2, 2.0, 2.6):
        s = np.sin(f) + 0j                         # theta = phi0 (phi0 < pi/2) or pi - phi0 (phi0 > pi/2)
        v = ed.P(f, s)
        assert np.isfinite(v)
        assert abs(v - (1 - 2 * (1 + np.cos(f)) * Lambda_quad(f, s))) < 1e-10
        for eps in (1e-3, 1e-5, 1e-7):
            assert abs(ed.P(f, s * (1 + eps)) - v) < 2 * eps
        assert abs(ed.P(f + 1e-9, s) - v) < 1e-7      # just outside the tolerance of the circle average
    # complex theta = phi0 cannot occur for real phi0, but nearby complex materials are smooth
    f = 1.0
    a, b = ed.P(f, np.sin(f) * (1 + 2e-5j)), ed.P(f, np.sin(f) * (1 - 2e-5j))
    assert abs(a - b) < 1e-4
    # kd and the far field are finite there
    z = 1 / (2 * np.sin(np.radians(60)))            # resistive E: sin(theta) = 1/(2z) = sin(60 deg)
    assert np.isfinite(ed.kd(np.radians(60), 'resistive', 'E', z))
    assert np.all(np.isfinite(ed.far_field(np.radians([50, 60, 70]), 4.0, np.radians(60), 'resistive', 'E', z)))


def test_R_derivative():
    """Equation (7): kd = -j dR/dtau at tau = 0, with R from equation (9) by quadrature."""
    cases = [('resistive', 'E', 0.4 + 0.3j, 60), ('resistive', 'H', 0.7 - 0.2j, 75),
             ('impedance', 'E', 1.5 - 0.8j, 50), ('impedance', 'H', 0.6 + 0.5j, 90),
             ('resistive', 'H', 0.05 + 0.6j, 110)]
    h = 1e-4
    for edge, pol, z, fd in cases:
        f = np.radians(fd)
        s = ed.sin_theta(edge, pol, z)
        ze = ed.zeta(f, edge, pol, z)
        dR = (R_ratio(h, f, s, ze) - R_ratio(-h, f, s, ze)) / (2 * h)
        assert abs(R_ratio(0.0, f, s, ze) - 1) < 1e-12
        assert abs(-1j * dR - ed.kd(f, edge, pol, z)) < 1e-6, (edge, pol, z, fd)


def test_bound_random():
    """Theorem: |d| never exceeds lambda/(4 pi sin^2 phi0) for passive edges; RS and PO bounds."""
    worst = dict(FK=0.0, RS=0.0, PO=0.0)
    for i in range(20000):
        f = RNG.uniform(0.05, pi - 0.05)
        edge = ('resistive', 'impedance')[i % 2]
        pol = 'EH'[(i // 2) % 2]
        z = 10 ** RNG.uniform(-3, 3) * np.exp(1j * RNG.uniform(-pi / 2, pi / 2))
        c, s2 = np.cos(f), np.sin(f) ** 2
        worst['FK'] = max(worst['FK'], abs(ed.kd(f, edge, pol, z)) * 2 * s2)
        worst['RS'] = max(worst['RS'], abs(ed.kd(f, edge, pol, z, 'RS')) * 2 * (1 - abs(c)))
        worst['PO'] = max(worst['PO'], abs(ed.kd(f, edge, pol, z, 'PO')) * 2 * (1 + c))
    assert all(v <= 1 + 1e-12 for v in worst.values()), worst
    assert worst['FK'] > 0.99                     # the bound is approached by nearly perfect conductors


def test_forms_and_limits():
    """Three forms agree at normal incidence; transparent sheet: d_PO -> 0; equations (26) and (27)."""
    for edge, pol, z in (('resistive', 'E', 0.3 + 0.1j), ('impedance', 'H', 2 - 1j)):
        v = [ed.kd(pi / 2, edge, pol, z, form) for form in ed.FORMS]
        assert max(abs(v[0] - v[1]), abs(v[0] - v[2])) < 1e-15
    for pol in 'EH':
        z = 1e6                            # E: sin(theta) = 1/(2z) -> 0;  H: sin(theta) = 2z -> inf
        assert abs(ed.kd(1.0, 'resistive', pol, z, 'PO')) < 1e-5
    assert abs(1 / (2 * pi * 0.05) - 3.18) < 0.01 and abs(ed.first_order_bound(3.2, pi / 2) - 0.0497) < 1e-3
    assert abs(ed.first_order_bound(16, pi / 2) - 0.00995) < 1e-4
    assert abs(ed.two_fold_estimate(6.4, pi / 2) - 0.0497) < 1e-3


def test_far_field():
    """Equation (25): F_d = x2 - x1 in the transmitted direction; F_K = w; first-order expansion."""
    f = np.radians(60)
    for geo in ('slit', 'strip'):
        x1, x2 = ed.ends(5.0, f, 'impedance', 'E', 0.8 + 0.3j, geo)
        assert abs(ed.far_field(f, 5.0, f, 'impedance', 'E', 0.8 + 0.3j, geo) - (x2 - x1)) < 1e-14
        assert abs(ed.far_field(f, 5.0, f, 'impedance', 'E', 0.8 + 0.3j, geo, corrected=False) - 5.0) < 1e-14
    psi = np.radians([20, 30, 45, 55, 65, 80, 100])
    F = ed.far_field(psi, 7.0, f, 'metal', 'H', geometry='slit')
    tau = np.cos(f) - np.cos(psi)
    x1, x2 = ed.ends(7.0, f, 'metal', 'H', geometry='slit')
    direct = ed.obliquity(psi, f, 'metal', 'H') * (np.exp(1j * ed.k * tau * x2) - np.exp(1j * ed.k * tau * x1)) / (1j * ed.k * tau)
    assert np.max(abs(F - direct)) < 1e-12


def test_assess():
    r = ed.assess(6.0, 90, 'metal', 'E')
    assert r['safe_deviations_corrected'] == [-20, -10, 0, 10, 20, 30]
    assert 0 not in r['safe_deviations_kirchhoff']          # 6 lambda < 8.0 lambda
    r = ed.assess(2.0, 70, 'metal', 'H')
    assert r['safe_deviations_corrected'] == []


if __name__ == '__main__':
    names = [n for n in sorted(globals()) if n.startswith('test_')]
    for n in names:
        globals()[n]()
        print('PASS', n)
    print('%d tests passed' % len(names))
