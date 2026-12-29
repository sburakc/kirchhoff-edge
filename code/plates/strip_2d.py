"""Two-dimensional reference of the first three-dimensional code: infinitely long thin metallic strip at normal
incidence, exp(+j omega t), lambda = 1 (data/plates/strip_2d_forward.csv and strip_2d_fine.csv, dashed lines of
Fig. 7(a)-(c)).

Galerkin method on a uniform grid with the same basis functions as rooftop_mom.py: pulses for E polarization
(field along the edge), triangles with the charge term for H polarization (current across the strip).
ratio = forward amplitude / physical optics = total current / (2 w).  The grid error is O(cell size), and two
grids (48 and 96 cells per wavelength) are extrapolated linearly.  Needs numpy and scipy.

    python strip_2d.py --width 3
"""
import numpy as np
from scipy.special import hankel2
from scipy.linalg import solve, toeplitz

WAVENUMBER = 2 * np.pi


def _gl01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def _B(s):
    s = np.abs(s)
    return np.where(s <= 1, 2 / 3 - s**2 + s**3 / 2, np.where(s <= 2, (2 - s)**3 / 6, 0.0))


def _Lam(s):
    return np.maximum(0.0, 1 - np.abs(s))


def table(f, half, k, D, P, ng=16, ngs=40):
    """T(p) = D^2 int f(s-p) G(D|s|) ds, G = H0^(2)(k rho)/(4j), p = 0..P-1; the cell touching the origin uses s = t^5."""
    x, w = _gl01(ng)
    t, wt = _gl01(ngs)
    ni = P + half + 1
    s = np.arange(ni)[:, None] + x[None, :]
    ws = np.broadcast_to(w, s.shape).copy()
    g = hankel2(0, k * D * s) / 4j
    s0 = t**5
    w0 = 5 * t**4 * wt
    g0 = hankel2(0, k * D * s0) / 4j
    T = np.zeros(P, complex)
    for p in range(P):
        tot = 0
        for i in range(max(0, p - half), p + half):
            if i == 0:
                tot += np.sum(w0 * g0 * (f(s0 - p) + f(s0 + p)))
            else:
                tot += np.sum(ws[i] * g[i] * (f(s[i] - p) + f(s[i] + p)))
        for i in range(0, max(0, half - p)):          # remaining cells of the reflected part when p - half < 0
            if i < max(0, p - half) or i >= p + half:
                tot += np.sum((w0 * g0 * f(s0 + p)) if i == 0 else (ws[i] * g[i] * f(s[i] + p)))
        T[p] = D**2 * tot
    return T


def strip(w, N, pol, k=WAVENUMBER):
    """Forward amplitude / physical optics of a strip of width w with N cells."""
    D = w / N
    if pol == 'E':
        Pt = table(_Lam, 1, k, D, N)
        Z = 1j * k * toeplitz(Pt, Pt)
        J = solve(Z, np.full(N, D, complex), assume_a='sym')
    else:
        Pt = table(_Lam, 1, k, D, N + 2)
        At = table(_B, 2, k, D, N)
        n = N - 1
        p = np.arange(n)
        Q = (2 * Pt[p] - Pt[p + 1] - Pt[np.abs(p - 1)]) / D**2
        zc = 1j * k * At[:n] + Q / (1j * k)
        Z = toeplitz(zc, zc)
        J = solve(Z, np.full(n, D, complex), assume_a='sym')
    return J.sum() * D / (2 * w)


def strip_extrapolated(w, pol, cells=(48, 96)):
    """Linear extrapolation from two grids; returns (extrapolated, fine, coarse)."""
    r1 = strip(w, int(round(w * cells[0])), pol)
    r2 = strip(w, int(round(w * cells[1])), pol)
    return 2 * r2 - r1, r2, r1


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(description='Forward amplitude of a thin metallic strip at normal incidence.')
    a.add_argument('--width', type=float, required=True)
    r = a.parse_args()
    for pol in 'EH':
        v = strip_extrapolated(r.width, pol)[0]
        print('w = %g, %s polarization: forward / physical optics = %.8f%+.8fj, (ratio - 1) k w = %.5f%+.5fj' % (
            r.width, pol, v.real, v.imag, ((v - 1) * WAVENUMBER * r.width).real, ((v - 1) * WAVENUMBER * r.width).imag))
