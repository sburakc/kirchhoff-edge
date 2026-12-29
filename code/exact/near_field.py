"""Near field of a slit in a thin metallic screen, H polarization (Fig. 1(b), data/figures/figure1_near_field.npz).

H_z is parallel to the edges and dH_z/dn = 0 on the screen.  By the Babinet principle the slit follows from the
complementary metallic strip in E polarization, whose current is computed with strip_E of integral_equation.py
(graded panels, Nystrom method).  The scattered field of the strip is u_s = -(k/4) sum H0^(2)(kR) J dx'.
For the slit, u = -u_s behind the screen (y < 0) and u = u_inc + u_refl + u_s in front of it (y > 0).
The current is moved by Lagrange interpolation to 48 Gauss points per panel for the near field.

Units lambda = 1, exp(j omega t); the slit occupies -w/2 < x < w/2 on y = 0, the incident wave comes from
y > 0 at the angle phi0 with the screen.  The map of Fig. 1(b): w = 3, phi0 = 60 deg, 281 x 240 points
(about 40 s):

    python near_field.py --map
"""
import os
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hankel2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import integral_equation as ie

k = 2 * np.pi


def slit_field(w, phi0_deg, nq=48):
    """Returns a function field(X, Y) of the total field H_z/H^i of the slit (centred at x = 0)."""
    f0 = np.deg2rad(phi0_deg)
    c0, s0 = np.cos(f0), np.sin(f0)
    A, info, xn, ww, J = ie.strip_E(w, 0.0, [f0])
    J = J[:, 0]
    e = ie.panels(w)
    p = 12
    xg, _ = leggauss(p)
    Wb = ie._barycentric_weights(xg)
    ug, uw = leggauss(nq)
    xs, ws, Js = [], [], []
    for j in range(len(e) - 1):
        a_, b_ = e[j], e[j + 1]
        L = ie._lagrange(xg, Wb, ug)
        xs.append((a_ + b_) / 2 + (b_ - a_) / 2 * ug)
        ws.append((b_ - a_) / 2 * uw)
        Js.append(L @ J[j * p:(j + 1) * p])
    xs, ws, Js = map(np.concatenate, (xs, ws, Js))

    def us(X, Y, block=4000):
        X = np.asarray(X).ravel()
        Y = np.asarray(Y).ravel()
        out = np.empty(X.size, complex)
        for i in range(0, X.size, block):
            R = np.hypot(X[i:i + block, None] - xs[None, :], Y[i:i + block, None])
            out[i:i + block] = -(k / 4) * (hankel2(0, k * R) * (ws * Js)).sum(1)
        return out

    def field(X, Y):
        """X, Y with the slit centred at x = 0."""
        X = np.asarray(X, float) + w / 2
        Y = np.asarray(Y, float)
        S = us(X, Y).reshape(X.shape)
        incident_and_reflected = np.exp(1j * k * (X * c0 + Y * s0)) + np.exp(1j * k * (X * c0 - Y * s0))
        return np.where(Y < 0, -S, incident_and_reflected + S)
    return field


def figure1_grid():
    """The grid of Fig. 1(b): x from -3.5 to 3.5 (281 points), y from -4.5 to 1.5 without y = 0 (240 points)."""
    x = np.linspace(-3.5, 3.5, 281) + 1.5
    y = np.linspace(-4.5, 1.5, 241)
    return x - 1.5, y[np.abs(y) > 1e-9]


if __name__ == '__main__':
    import argparse
    import time
    a = argparse.ArgumentParser(description='Near field of a metallic slit, H polarization.')
    a.add_argument('--map', action='store_true', help='recompute the map of Fig. 1(b) and compare it with the stored one')
    a.add_argument('--rows', type=int, default=3, help='without --map: number of rows of the stored map to recompute')
    r = a.parse_args()
    data = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'figures', 'figure1_near_field.npz'))
    t = time.time()
    F = slit_field(float(data['width']), float(data['phi0_deg']))
    x, y = data['x'], data['y']
    rows = np.arange(len(y)) if r.map else np.linspace(0, len(y) - 1, r.rows).astype(int)
    X, Y = np.meshgrid(x, y[rows])
    U = F(X, Y)
    print('%d rows of %d points, %.1f s; largest difference from the stored map %.1e' % (len(rows), len(x), time.time() - t, abs(U - data['Hz'][rows]).max()))
