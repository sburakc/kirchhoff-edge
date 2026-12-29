"""Exact far field of a slit or a strip by the Wiener-Hopf technique with two edges.

First exact method of the article (Section 2.3).  The slit (Q = 1/K) or the strip
(Q = K) of width w lies on y = 0 between x = 0 and x = w.  The two edges are coupled
by a pair of integral equations along the branch cut of the spectrum, which is
deformed into a straight line; the equations are collocated at Gauss nodes
(26 by default, `nodes`).  A surface-wave pole of 1/K above the cut is included
as a discrete node.  The split function K+ is the closed-form half-plane factor
(equation (8) integrated along a path of angles), so that no numerical
factorization is needed.

Units: lambda = 1, k = 2 pi, Z0 = 1, time factor exp(j omega t).
Materials as in Table 1 of the article; the impedance screen is the weighted sum of
an E-polarized and an H-polarized resistive sheet (opaque combination).

Normalization: far_field() returns W(phi0, delta) with the plane-wave amplitude
(1 - T), the factor sin(phi0) of the strip and the common distance factor removed,
so that the Kirchhoff integral equals w in the transmitted direction (delta = 0).
The relative error used in the article is |F_model - W| / |W(delta = 0)|.

Only numpy is needed.  Example:

    from wiener_hopf import far_field
    W = far_field(dict(edge='resistive', pol='H', geometry='slit', width=3.654,
                       z=0.524+0.962j), phi0_deg=[60.0])
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

pi = np.pi
k = 2 * pi
DELTA = np.arange(-60, 61, 5)          # deviations delta = psi - phi0 (degrees) of the stored data
CUT = 1j * np.exp(-0.5j)               # direction of the deformed cut: 0.5 rad from the vertical
_XG, _WG = leggauss(40)                # quadrature of ln K+ along the path of angles


def half_plane_P(eta, f, radius=0.02):
    """Derivative term of ln K+ along the path of angles (unnormalized form of equation (12))."""
    f = np.asarray(f, complex)
    c0 = np.cos(f)
    c = np.cos(eta)
    near = np.minimum(abs(c0 + c), abs(c0 - c)) < 1e-5
    if near.any():                     # removable points: mean over a small circle
        o = np.empty(f.shape, complex)
        o[~near] = half_plane_P(eta, f[~near], radius) if (~near).any() else 0
        o[near] = np.mean([half_plane_P(eta, f[near] + radius * np.exp(1j * np.pi * (2 * m + 1) / 16), 1.3 * radius) for m in range(16)], 0)
        return o
    A = np.sin(eta) * f / np.sin(f)
    c0 = np.cos(f)
    c = np.cos(eta)
    return ((A - np.pi + eta) / (c0 + c) + (A - eta) / (c0 - c)) / (2 * np.pi)


class Sheet:
    """Resistive sheet with Zs = R_e/Z0 in E or H polarization; strip or slit."""

    def __init__(self, pol, Zs, slit=False):
        self.pol, self.Zs, self.slit = pol, complex(Zs), slit
        self.s = 1 / (2 * self.Zs) if pol == 'E' else 2 * self.Zs        # sin(theta), Table 1
        self.eta = complex(np.arcsin(complex(self.s)))
        self.cut = CUT
        if not slit:                   # direction of the cut: farthest from the poles of 1/K on both sheets
            b = np.sqrt(1 - self.s ** 2 + 0j)
            poles = [z + 1 for z in (b, -b)]

            def distance(t):
                y = 1j * np.exp(-1j * t)
                return min(abs((p / y).imag) if (p / y).real > 0 else abs(p) for p in poles)
            tt = np.linspace(-.75, .75, 31)
            self.cut = 1j * np.exp(-1j * max(tt, key=distance))

    def kernel(self, g):
        return self.Zs + (1 / (2 * g) if self.pol == 'E' else g / 2)

    def log_split(self, a):
        """ln K+(a) for complex a = -cos(f); straight path in f from pi/2."""
        a = np.atleast_1d(np.asarray(a, complex))
        f = np.pi - np.arccos(a)
        r = 0
        for m in range(4):
            t = (m + (_XG + 1) / 2) / 4
            z = np.pi / 2 + (f[:, None] - np.pi / 2) * t
            integrand = half_plane_P(self.eta, z) + (1 / (2 * (1 + np.cos(z))) if self.pol == 'E' else 0)
            r = r + (integrand * np.sin(z) * _WG / 8).sum(1)
        return 0.5 * np.log(self.kernel(1.)) + r * (f - np.pi / 2)

    def Q_plus(self, a):
        return np.exp((-1 if self.slit else 1) * self.log_split(a))

    def inv_Q(self, g):
        K = self.kernel(g)
        return K if self.slit else 1 / K

    def g_on_cut(self, x):
        """g(x) on the cut -1 + cut * t, with g(0) = 1."""
        c = np.sqrt(-self.cut + 0j)

        def r(z):
            return c * np.sqrt(-(1 + z) / self.cut + 0j)
        return r(x) * np.sqrt(1 - x + 0j) * np.sign((r(0j)).real)

    def poles(self):
        """Poles of 1/Q (surface waves) in the upper half plane of the cut sheet."""
        if self.slit:
            return []
        b = np.sqrt(1 - self.s ** 2 + 0j)
        return [x for x in (-b, b) if x.imag > -1e-14 and abs(self.g_on_cut(x) + self.s) < 1e-7 * (1 + abs(self.s))
                and not (x.imag < 1e-14 and x.real > 0)]

    def pole_residue(self, x):
        """Residue of 1/K at x = -beta: 1/K'(x)."""
        g = -self.s
        dg = -x / g
        dK = (-1 / (2 * g * g) if self.pol == 'E' else 0.5) * dg
        return 1 / dK

    def nodes(self, w, xt, wt):
        """Nodes xi_i and weights W_i such that sum W_i F(xi_i)/(xi_i - a) represents the
        cut integral (1/2 pi j) and the pole; W contains exp(j xi k w) Q+(xi) and the jump."""
        kw = k * w
        tm = np.sqrt(38 / kw / self.cut.imag)
        ed = tm * np.array([0, .01, .04, .12, .3, .6, 1.])
        tau = ((ed[:-1] + ed[1:]) / 2)[:, None] + ((ed[1:] - ed[:-1]) / 2)[:, None] * xt
        t = tau.ravel() ** 2
        dt = ((((ed[1:] - ed[:-1]) / 2)[:, None] * wt) * 2 * tau).ravel()
        xi = -1 + self.cut * t
        gR = np.sqrt(1 - xi * xi)
        jump = self.inv_Q(gR) - self.inv_Q(-gR)
        W = np.exp(1j * xi * kw) * self.Q_plus(xi) * jump * self.cut * dt / (2j * np.pi)
        q = self.poles()
        for x in q:
            xi = np.r_[xi, x]
            W = np.r_[W, np.exp(1j * x * kw) * self.Q_plus(x)[0] * self.pole_residue(x)]
        return xi, W, q


class PEC(Sheet):
    """Perfectly conducting strip: exact split factors instead of Zs -> 0."""

    def __init__(self, pol):
        self.pol = pol
        self.slit = False
        self.Zs = 0.
        self.cut = 1j

    def Q_plus(self, x):
        a = np.sqrt(1. - np.asarray(x) + 0j)
        return (1 / a if self.pol == 'E' else a) / np.sqrt(2.)

    def poles(self):
        return []


class Directions:
    """Angles of incidence phi0 (degrees) and observation psi = phi0 + delta."""

    def __init__(self, phi0_deg, delta_deg=DELTA):
        fd = np.atleast_1d(np.asarray(phi0_deg, float))
        self.dd = np.asarray(delta_deg, float)
        self.pd = fd[:, None] + self.dd
        self.f = np.deg2rad(fd)
        self.s = np.sin(self.f)[:, None]
        self.c = np.cos(self.f)[:, None]
        self.t = np.sin(np.deg2rad(self.pd))
        self.g = abs(self.t)
        self.v = np.cos(np.deg2rad(self.pd))
        zero = np.where(self.dd == 0)[0]
        self.forward = int(zero[0]) if len(zero) else None
        if self.forward is not None:
            self.v[:, self.forward] = self.c[:, 0]
        self.tau = self.c - self.v
        self.side = np.where(self.pd < 0, -1., 1.)
        self.vv, iy = np.unique(self.v.ravel(), return_inverse=True)
        self.iy = iy.reshape(self.v.shape)


def _integrate(L, w, D, xt, wt):
    x, W, poles = L.nodes(w, xt, wt)
    n = len(x)
    Q = L.Q_plus(x)
    A = L.Q_plus(D.c[:, 0])[:, None]
    B = L.Q_plus(-D.c[:, 0])[:, None]
    phase = np.exp(1j * k * w * D.c)
    Dm = Q[:, None] * W[None, :] / (x[:, None] + x[None, :])
    bm = 1j * Q / ((D.c - x) * A)
    bn = -1j * phase * Q / ((D.c + x) * B)
    # the block system splits into (I - D) and (I + D) for the sum and the difference
    plus = np.linalg.solve(np.eye(n) - Dm, (bm + bn).T).T
    minus = np.linalg.solve(np.eye(n) + Dm, (bm - bn).T).T
    M, N = (plus + minus) / 2, (plus - minus) / 2
    residual = np.max(abs(M - bm - N @ Dm.T)) / np.max(abs(bm))
    assert residual < 1e-10, residual
    TL = (N * W) @ (1 / (x[:, None] + D.vv[None, :]))
    TR = (M * W) @ (1 / (x[:, None] - D.vv[None, :]))
    left = np.take_along_axis(TL, D.iy, axis=1)
    right = np.take_along_axis(TR, D.iy, axis=1)
    qm = L.Q_plus(-D.vv)[D.iy]
    qp = L.Q_plus(np.where(D.vv == 1, 0., D.vv))[D.iy]
    if L.slit:
        a, b = qp, qm
    else:
        a, b = A * B / qm, A * B / qp
        b = np.where(D.v == 1, 0, b)
    z = np.exp(-.5j * k * w * D.tau)
    P = 1j / np.where(D.tau == 0, 1., D.tau)
    out = z * (a * (P / A + left) + np.exp(-1j * k * w * D.v) * b * (-phase * P / B + right)) / k
    if D.forward is not None:          # analytic limit at the transmitted direction
        if isinstance(L, PEC):
            d = (1 if L.pol == 'E' else -1) * 1j / (k * D.s ** 2)
        else:
            def h(u):
                return half_plane_P(L.eta, u) + (1 / (2 * (1 + np.cos(u))) if L.pol == 'E' else 0)
            d = ((1 if not L.slit else -1) * 1j / k * (h(D.f) + h(pi - D.f)))[:, None]
        j = D.forward
        out[:, j] = (w - d[:, 0] + (A[:, 0] * left[:, j] + B[:, 0] * right[:, j] / phase[:, 0]) / k)
    if L.slit:
        out[D.g == 0] = 0.             # finite R and the limit psi -> 0+
    if L.pol == 'H':
        out *= D.t / D.s
    return out


def _sheet(pol, slit, w, r, D, xt, wt):
    if r == 0:                         # metal; the slit follows from the strip by the Babinet principle
        if slit:
            return D.side * _integrate(PEC('H' if pol == 'E' else 'E'), w, D, xt, wt)
        return _integrate(PEC(pol), w, D, xt, wt)
    return _integrate(Sheet(pol, r, slit), w, D, xt, wt)


def far_field(problem, phi0_deg, delta_deg=DELTA, nodes=26):
    """Normalized exact far field W[i, j] for phi0_deg[i] and delta_deg[j].

    problem: dict with 'edge' ('metal', 'resistive', 'impedance'), 'pol' ('E', 'H'),
    'geometry' ('slit', 'strip'), 'width' (wavelengths) and 'z' (R_e/Z0 or Z/Z0; ignored for metal).
    Only psi >= 10 deg is used in the article; psi <= 0 returns the diagnostic extension.
    """
    D = Directions(phi0_deg, delta_deg)
    xt, wt = leggauss(nodes)
    edge, pol, slit, w = problem['edge'], problem['pol'], problem['geometry'] == 'slit', float(problem['width'])
    z = 0j if edge == 'metal' else complex(problem['z'])
    if edge != 'impedance':
        return _sheet(pol, slit, w, z, D, xt, wt)
    ze = z if pol == 'E' else 1 / z    # H polarization with Z equals E polarization with Z0^2/Z
    return (_sheet('E', slit, w, ze / 2, D, xt, wt) + ze * D.s * _sheet('H', slit, w, .5 / ze, D, xt, wt)) / (1 + ze * D.s)


def amplitude_factor(problem, phi0_deg):
    """Factor b with F = b * W: amplitude 1 - T of the resistive sheet and the sign and sin(phi0) of the geometry."""
    D = Directions(phi0_deg, [0.])
    b = (1 if problem['geometry'] == 'slit' else -1) * D.s
    if problem['edge'] == 'resistive':
        z = complex(problem['z'])
        b = b / (1 + 2 * z * D.s) if problem['pol'] == 'E' else b * D.s / (D.s + 2 * z)
    return b[:, 0]


if __name__ == '__main__':
    p = dict(edge='resistive', pol='H', geometry='slit', width=3.654, z=0.524 + 0.962j)
    W = far_field(p, [60.0])
    print('resistive slit, H, w = 3.654, z = 0.524+0.962j, phi0 = 60 deg')
    for d, v in zip(DELTA, W[0]):
        print('delta %+4d deg   W = %+.6f%+.6fj' % (d, v.real, v.imag))
