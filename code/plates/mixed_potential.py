"""Second three-dimensional code (Section 4.5, Fig. 7(d), data/plates/resistive_plate_runs.csv).

Written independently of rooftop_mom.py.  Thin flat plate at normal incidence, exp(+j omega t), lambda = 1,
eta = 1, incident field E = x^.  Mixed-potential integral equation in the Glisson-Wilton scheme: currents are
edge pulses, charges cell pulses, testing along lines between cell centres.  The static part of the kernel
is integrated in closed form, the rest with 6 x 6 Gauss points.  FFT matrix-vector products, GMRES without
preconditioner.  A resistive sheet adds R_e J to the tangential field (r = R_e/Z0; r = 0 is metal).

Output: eps = (sum of the current) / (sum of the physical optics current) - 1, and eps k a with a the short side.
Each case is solved with c and 2c cells per wavelength and extrapolated linearly: eps_ka = 2 eps_ka(2c) - eps_ka(c).
The stored runs used c = 20 for metal and c = 40 for resistive plates (mesh check: c = 80).

Needs numpy and scipy.  Example (resistive square, R_e = Z0/2, a = 2 lambda, about 5 s):

    python mixed_potential.py --shape square --a 2 --r 0.5 --cells 40
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

k = 2 * np.pi
eta = 1.0
gx, gw = np.polynomial.legendre.leggauss(6)


def psi(X, Y, dx, dy):
    """Integral of the free-space Green function over a cell of size dx x dy centred at distance (X, Y)."""
    def f(x, y):
        return x * np.arcsinh(y / np.abs(x)) + y * np.arcsinh(x / np.abs(y))
    xs = [X - dx / 2, X + dx / 2]
    ys = [Y - dy / 2, Y + dy / 2]
    s = (f(xs[1], ys[1]) - f(xs[0], ys[1]) - f(xs[1], ys[0]) + f(xs[0], ys[0])).astype(complex)
    for i in range(6):
        for j in range(6):
            R = np.hypot(X - gx[i] * dx / 2, Y - gx[j] * dy / 2)
            s += gw[i] * gw[j] * dx * dy / 4 * (np.exp(-1j * k * R) - 1) / R
    return s / (4 * np.pi)


def solve(Lx, Ly, nx, ny, r=0.0):
    """Plate Lx x Ly (wavelengths) with nx x ny cells and r = R_e/Z0.  Returns (eps, GMRES info, iterations)."""
    r = complex(r)
    dx, dy = Lx / nx, Ly / ny
    Mx, My = 2 * nx, 2 * ny
    ix = np.minimum(np.arange(Mx), Mx - np.arange(Mx))
    iy = np.minimum(np.arange(My), My - np.arange(My))
    K = np.fft.fft2(psi(*np.meshgrid(ix * dx, iy * dy, indexing='ij'), dx, dy))

    def G(q):
        Q = np.zeros((Mx, My), complex)
        Q[:q.shape[0], :q.shape[1]] = q
        return np.fft.ifft2(np.fft.fft2(Q) * K)[:q.shape[0], :q.shape[1]]
    n1 = (nx - 1) * ny
    n = n1 + nx * (ny - 1)

    def A(v):
        Jx = v[:n1].reshape(nx - 1, ny)
        Jy = v[n1:].reshape(nx, ny - 1)
        d = np.zeros((nx, ny), complex)
        d[:-1] += Jx / dx
        d[1:] -= Jx / dx
        d[:, :-1] += Jy / dy
        d[:, 1:] -= Jy / dy
        P = 1j * eta / k * G(d)                       # Phi = (j eta/k) int div J g
        ex = 1j * k * eta * G(Jx) + (P[1:] - P[:-1]) / dx + r * Jx
        ey = 1j * k * eta * G(Jy) + (P[:, 1:] - P[:, :-1]) / dy + r * Jy
        return np.concatenate([ex.ravel(), ey.ravel()])
    b = np.zeros(n, complex)
    b[:n1] = 1
    it = [0]

    def count(_):
        it[0] += 1
    x, info = gmres(LinearOperator((n, n), A, dtype=complex), b, rtol=1e-6, restart=400, maxiter=5, callback=count, callback_type='pr_norm')
    return x[:n1].sum() * dx * dy * eta * (1 + 2 * r) / (2 * Lx * Ly) - 1, info, it[0]


def eps_ka(shape, a, r=0.0, cells=40):
    """shape: 'square' (a x a), 'E_parallel_long' (E along the side 2a), 'E_parallel_short' (E along a, plate a x 2a).
    Returns dict with eps k a on the meshes c and 2c and the extrapolated value."""
    Lx, Ly = {'square': (a, a), 'E_parallel_long': (2 * a, a), 'E_parallel_short': (a, 2 * a)}[shape]
    e, it, info = [], [], []
    for q in (cells, 2 * cells):
        n = round(a * q)
        z = solve(Lx, Ly, round(Lx / a) * n, round(Ly / a) * n, r)
        e.append(z[0] * k * a)
        info.append(z[1])
        it.append(z[2])
    return dict(coarse=e[0], fine=e[1], extrapolated=2 * e[1] - e[0], iterations=it, gmres_info=info)


if __name__ == '__main__':
    import argparse
    import time
    p = argparse.ArgumentParser(description='Forward amplitude of a thin metallic or resistive plate at normal incidence (E along x).')
    p.add_argument('--shape', choices=('square', 'E_parallel_long', 'E_parallel_short'), default='square')
    p.add_argument('--a', type=float, required=True, help='short side (wavelengths)')
    p.add_argument('--r', type=complex, default=0j, help='R_e/Z0 (0 = metal)')
    p.add_argument('--cells', type=int, default=40, help='cells per wavelength of the coarse mesh')
    q = p.parse_args()
    t = time.time()
    o = eps_ka(q.shape, q.a, q.r, q.cells)
    print('%s, a = %g, r = %s: eps k a = %.4f%+.4fj (c = %d), %.4f%+.4fj (2c), extrapolated %.4f%+.4fj; %.1f s' % (
        q.shape, q.a, q.r, o['coarse'].real, o['coarse'].imag, q.cells, o['fine'].real, o['fine'].imag,
        o['extrapolated'].real, o['extrapolated'].imag, time.time() - t))
