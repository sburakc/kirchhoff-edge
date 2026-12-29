"""Second exact method of the article: integral equations of the strip current or of the
aperture field, solved directly with the Nystrom and Galerkin methods (Section 2.3).

No split function of the Wiener-Hopf method and no displacement d is used here.

* strip, E polarization: Nystrom method with panels graded towards the edges and a
  split logarithmic kernel; the current J_z at Gauss nodes (strip_E);
* strip, H polarization: Galerkin method with the basis sqrt(1 - t^2) U_n(t) and the
  spectral form of the kernel (strip_H);
* slit in a resistive sheet: Galerkin methods in the spectral domain with spherical
  Bessel (E) and Bessel (H) basis functions (slit_E, slit_H);
* slit in a perfectly conducting screen: Chebyshev Nystrom-Galerkin method with the
  logarithmic part of the kernel separated (MetalSlits); the metallic strip follows by
  the Babinet principle with the other polarization.

Units: lambda = 1, k = 2 pi, Z0 = 1, exp(j omega t).  The strip or slit occupies
0 < x < w on y = 0 (MetalSlits: centred at x0).  Results use the normalization of
wiener_hopf.far_field (Kirchhoff integral = w in the transmitted direction).

Needs numpy and scipy.  Example:

    from integral_equation import forward_effective_width, far_field
    p = dict(edge='impedance', pol='E', geometry='strip', width=4.2, z=0.8-0.5j)
    forward_effective_width(p, [90, 60])        # transmitted direction only
    far_field(p, [60])                           # 25 deviations, -60..60 deg
"""
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hankel2, jv, yv, spherical_jn

k = 2 * np.pi
DELTA = np.arange(-60, 61, 5)


# ---------------------------------------------------------------- strip, E polarization
def panels(w, segments_per_wavelength=2, ng=14, ratio=0.25):
    """Panel ends on [0, w], geometrically graded towards both edges."""
    m = max(2, int(np.ceil(w * segments_per_wavelength)))
    inner = np.linspace(0, w, m + 1)
    h = inner[1]
    g = h * ratio ** np.arange(ng, 0, -1)
    return np.concatenate([[0], g, inner[1:-1], w - g[::-1], [w]])


def _barycentric_weights(x):
    n = len(x)
    return np.array([1 / np.prod(x[i] - np.delete(x, i)) for i in range(n)])


def _lagrange(x, W, t):
    D = t[:, None] - x[None, :]
    z = np.abs(D) < 1e-15
    D[z] = 1
    L = W / D
    L = L / L.sum(1, keepdims=True)
    r = z.any(1)
    L[r] = z[r].astype(float)
    return L


def strip_E(w, Zs, phi0s, p=12, **panel_options):
    """Resistive strip (Zs = R_e/Z0, 0 for metal), E polarization.  Returns the forward
    amplitude A, info, the nodes x, the weights ww and the currents (one column per angle)."""
    t0 = time.process_time()
    e = panels(w, **panel_options)
    xg, wg = leggauss(p)
    W = _barycentric_weights(xg)
    sg, sw = leggauss(24)
    a, b = e[:-1], e[1:]
    X = ((a + b) / 2)[:, None] + ((b - a) / 2)[:, None] * xg
    WW = ((b - a) / 2)[:, None] * wg
    x = X.ravel()
    ww = WW.ravel()
    N = len(x)
    R = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(R, 1)
    M = (k / 4) * hankel2(0, k * R) * ww
    # near panels: integral split at the target point, s^3 substitution
    u = (sg + 1) / 2
    uw = sw / 2
    q = 3
    s = u ** q
    ds = q * u ** (q - 1) * uw
    for j in range(len(a)):
        L = b[j] - a[j]
        near = np.where((x > a[j] - 1.0 * L - 1e-300) & (x < b[j] + 1.0 * L))[0]
        for i in near:
            c = min(max(x[i], a[j]), b[j])
            pts = []
            wts = []
            if c > a[j]:
                pts.append(c - (c - a[j]) * s)
                wts.append((c - a[j]) * ds)
            if c < b[j]:
                pts.append(c + (b[j] - c) * s)
                wts.append((b[j] - c) * ds)
            pt = np.concatenate(pts)
            wt = np.concatenate(wts)
            Lg = _lagrange(xg, W, (2 * pt - a[j] - b[j]) / L)
            r = np.abs(x[i] - pt)
            r[r < 1e-300] = 1e-300
            M[i, j * p:(j + 1) * p] = (k / 4) * (hankel2(0, k * r) * wt) @ Lg
    M[np.diag_indices(N)] += Zs
    phi0s = np.atleast_1d(phi0s)
    c0 = np.cos(phi0s)
    B = np.exp(1j * k * x[:, None] * c0[None, :])
    Jc = np.linalg.solve(M, B)
    A = (ww[:, None] * Jc * np.conj(B)).sum(0)
    return A, dict(N=N, cpu=time.process_time() - t0), x, ww, Jc


# ---------------------------------------------------------------- strip, H polarization
def strip_H(w, Zs, phi0s, M=None):
    """Resistive strip, H polarization: J_x = sqrt(1 - t^2) sum a_n U_n(t), t = 2x/w - 1.
    Returns the forward amplitude, info and the coefficients."""
    t0 = time.process_time()
    a = w / 2
    n = M or int(20 + 2.2 * k * a)
    n += n % 2
    ka = k * a
    order = np.arange(1, n + 1)
    # [0, ka]: xi = ka sin(u); [ka, inf): xi = ka + s^2 removes the root singularity
    ug, uw = leggauss(int(60 + 2 * ka))
    u = (ug + 1) * np.pi / 4
    uw = uw * np.pi / 4
    xi = ka * np.sin(u)
    g1 = ka * np.cos(u) + 1j * xi
    w1 = uw * ka * np.cos(u)
    vmax = np.arcsinh(max(40 * 1.0, 4e3 / ka))
    nv = int(400 + 6 * ka * np.sinh(vmax) / np.pi)
    nv = min(nv, 24000)
    npan = max(8, nv // 16)
    smax = np.sqrt(ka * (np.cosh(vmax) - 1))
    vg, vw = leggauss(16)
    se = np.linspace(0, smax, npan + 1)
    s = ((se[:-1] + se[1:]) / 2)[:, None] + ((se[1:] - se[:-1]) / 2)[:, None] * vg
    sw = ((se[1:] - se[:-1]) / 2)[:, None] * vw
    s = s.ravel()
    sw = sw.ravel()
    xi2 = ka + s * s
    g2 = -1j * (np.sqrt(xi2 * xi2 - ka * ka) - xi2)       # the asymptote -j|xi| is subtracted
    w2 = sw * 2 * s
    XI = np.concatenate([xi, xi2])
    G = np.concatenate([g1, g2])
    WT = np.concatenate([w1, w2])
    Jm = np.array([jv(o, XI) for o in order]) / XI
    I = 2 * (Jm * (G * WT)) @ Jm.T
    # analytic integral of the subtracted asymptote (operations kept in the original order)
    I += -1j * np.diag(1.0 / order)
    m = order[:, None]
    nn = order[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        off = (2 / np.pi) * np.sin((m - nn) * np.pi / 2) / (m * m - nn * nn)
    off[np.arange(n), np.arange(n)] = 1 / (2.0 * order)
    I += 1j * np.diag(1.0 / order)
    I += -1j * 2 * off
    parity = ((m - nn) % 2 == 0)
    I = np.where(parity, I, 0)
    pref = (np.pi * order)[:, None] * (np.pi * order)[None, :] * (1j ** ((order - 1)[None, :])) * ((-1j) ** ((order - 1)[:, None]))
    S = pref * I / (2 * np.pi) / (2 * k)
    # mass matrix: a int (1 - t^2) U_m U_n dt
    tg, tw = leggauss(n + 8)
    th = np.arccos(tg)
    U = np.sin(order[:, None] * th)
    Mm = a * (U * tw) @ U.T
    phi0s = np.atleast_1d(phi0s)
    c0 = np.cos(phi0s)
    z = ka * c0
    ph = np.array([np.where(np.abs(z) < 1e-9, 0.5 * (o == 1), jv(o, z) / np.where(np.abs(z) < 1e-9, 1, z)) for o in order])
    phat = a * np.pi * order[:, None] * (1j ** ((order - 1)[:, None])) * ph
    A = Zs * Mm + S
    rhs = np.sin(phi0s) * phat
    c = np.linalg.solve(A, rhs)
    amp = (c * np.conj(phat)).sum(0)
    return amp, dict(N=n, cpu=time.process_time() - t0), c


# ---------------------------------------------------------------- slits in a resistive sheet
def _bessel(n, X):
    """J_0..J_{n-1}(X), X > 0: downward recursion for X > n/3, direct evaluation otherwise."""
    J = np.empty((n, len(X)))
    b = X > max(n / 3, 1.)
    if (~b).any():
        J[:, ~b] = np.array([jv(q, X[~b]) for q in range(n)])
    x = X[b]
    u = np.array(jv(n - 1, x))
    v = np.array(jv(n - 2, x))
    A = np.empty((n, len(x)))
    A[n - 1] = u
    A[n - 2] = v
    for q in range(n - 2, 0, -1):
        A[q - 1] = 2 * q / x * A[q] - A[q + 1]
    J[:, b] = A
    return J


def _spectral_grid(ka, L, s=0, ng=20, npan=None):
    ug, uw = leggauss(int(80 + 2 * ka))
    u = (ug + 1) * np.pi / 4
    uw = uw * np.pi / 4
    vg, vw = leggauss(ng)
    se = np.linspace(0, np.sqrt(L), (npan or int(L / 10)) + 1)
    sp = np.sqrt(ka * np.sqrt(1 - s * s + 0j) - ka + 0j)          # position of the surface-wave pole
    if s and complex(s).imag > 0 and abs(sp.imag) < .3 and 0 < abs(sp.real) < se[-1]:
        e = np.r_[0, .5 * 4. ** -np.arange(0, 14)]
        se = np.unique(np.clip(np.r_[se, abs(sp.real) + e, abs(sp.real) - e], 0, se[-1]))
    h = (se[1:] - se[:-1]) / 2
    S = (((se[:-1] + se[1:]) / 2)[:, None] + h[:, None] * vg).ravel()
    W = (h[:, None] * vw).ravel()
    return u, uw, S, W


def slit_E(w, Zs, phi0s, n=None, L=None):
    """Slit in a resistive sheet (Zs = R_e/Z0 > 0), E polarization.  Returns (coefficients, forward value)."""
    a = w / 2
    ka = k * a
    n = n or int(16 + 1.6 * ka)
    s = 1 / (2 * Zs)
    L = L or max(3000., 1.5 * n * n)
    u, uw, S, W = _spectral_grid(ka, L, s)
    x1 = ka * np.sin(u)
    X = np.r_[x1, ka + S * S]
    g = np.r_[np.cos(u), -1j * S * np.sqrt(X[len(u):] + ka) / ka]
    wt = np.r_[uw * ka * np.cos(u), W * 2 * S]
    j = np.empty((n, len(X)))
    b = X > max(n / 2, 2.)
    if (~b).any():
        j[:, ~b] = np.array([spherical_jn(m, X[~b]) for m in range(n)])
    x = X[b]
    A = np.empty((n, len(x)))
    A[n - 1] = spherical_jn(n - 1, x)
    A[n - 2] = spherical_jn(n - 2, x)
    for q in range(n - 2, 0, -1):
        A[q - 1] = (2 * q + 1) / x * A[q] - A[q + 1]
    j[:, b] = A
    m = np.arange(n)
    D = m[:, None] - m[None, :]
    f = s / (g + s)
    I = 2 * ((j * (f.real * wt)) @ j.T + 1j * ((j * (f.imag * wt)) @ j.T))
    Lm = ka + L
    c = s * ka
    T = 1 / Lm + (1j / c) * (1j * np.pi / 2 - np.log(Lm) + np.log(c - 1j * Lm)) if abs(c) > 1e-3 * Lm else 1j * c / (2 * Lm ** 2)
    I = np.where(D % 2 == 0, I + T * np.cos(D * np.pi / 2), 0)
    Gm = (1j ** m)[None, :] * ((-1j) ** m)[:, None] * 4 * a * I / (2 * np.pi)
    M = np.diag(2 * a / (2 * m + 1.)) - Gm
    phi0s = np.atleast_1d(phi0s)
    z = ka * np.cos(phi0s)
    K = Zs + 1 / (2 * np.sin(phi0s))
    ph = 2 * a * np.array([(1j ** q) * spherical_jn(q, z) for q in range(n)])
    c_ = np.linalg.solve(M, -Zs * ph / K)
    return c_, -(c_ * np.conj(ph)).sum(0)


def slit_H(w, Zs, phi0s, n=None, L=None):
    """Slit in a resistive sheet, H polarization.  Returns (coefficients, forward value)."""
    a = w / 2
    ka = k * a
    n = n or int(18 + 1.8 * ka)
    m = np.arange(n)
    s = 2 * Zs
    L = L or max(3000., 2. * n * n)
    u, uw, S, W = _spectral_grid(ka, L, s)
    X = np.r_[ka * np.sin(u), ka + S * S]
    g = np.r_[np.cos(u), -1j * S * np.sqrt(X[len(u):] + ka) / ka]
    wt = np.r_[uw * ka * np.cos(u), W * 2 * S]
    j = _bessel(n, X)
    f = 2 / (g + s)
    I = 2 * ((j * (f.real * wt)) @ j.T + 1j * ((j * (f.imag * wt)) @ j.T))
    D = m[:, None] - m[None, :]
    Lm = ka + L
    T = 2 / (np.pi * s) * (-np.log(-1j / ka) - np.log(Lm) + np.log(s - 1j * Lm / ka)) if abs(s) * ka > 1e-3 * Lm else 2j * ka / (np.pi * Lm) - s * ka ** 2 / (np.pi * Lm ** 2)
    I = np.where(D % 2 == 0, I + 2 * T * np.cos(D * np.pi / 2), 0)
    M = (1j ** m)[None, :] * ((-1j) ** m)[:, None] * (np.pi * a) ** 2 * I / a / (2 * np.pi)
    phi0s = np.atleast_1d(phi0s)
    K = Zs + np.sin(phi0s) / 2
    ph = np.pi * a * np.array([(1j ** q) * jv(q, ka * np.cos(phi0s)) for q in m])
    c = np.linalg.solve(M, -ph)
    return c, -(c * np.conj(ph)).sum(0) / K


# ---------------------------------------------------------------- slits in a metallic screen
def _log_weights(N):
    th = (2 * np.arange(N) + 1) * np.pi / (2 * N)
    t = np.cos(th)
    n = np.arange(1, N)
    C = np.cos(np.outer(n, th))
    W = (np.pi / N) * (-np.log(2) - 2 * (C.T / n) @ C)          # int ln|t - t'| f / sqrt dt'
    return t, W


def _S_block(x0i, ai, x0j, aj, N):
    """S_pq = int int T_p T_q / (sqrt sqrt) (1/2) H0(k|x - x'|) dt dt' as a point matrix."""
    t, W = _log_weights(N)
    w = np.pi / N
    if x0i == x0j:
        d = ai * np.abs(t[:, None] - t[None, :])
        J = jv(0, k * d)
        with np.errstate(divide='ignore', invalid='ignore'):
            Yr = yv(0, k * d) - (2 / np.pi) * J * np.log(np.abs(t[:, None] - t[None, :]))
        np.fill_diagonal(Yr, (2 / np.pi) * (np.euler_gamma + np.log(k * ai / 2)))
        return w * (0.5 * (J * w - 1j * (Yr * w + (2 / np.pi) * J * W)))
    d = np.abs(x0i + ai * t[:, None] - x0j - aj * t[None, :])
    return w * w * 0.5 * hankel2(0, k * d)


class MetalSlits:
    """One or several coplanar slits in a perfectly conducting screen (exact solution).
    The screen is along x, y points behind it.  Incident wave exp[-jk(x s + y c)],
    s = sin(theta), c = cos(theta), theta measured from the normal."""

    def __init__(self, centres, widths, pol, N=40, M=None):
        self.x0 = np.atleast_1d(np.asarray(centres, float))
        self.a = np.broadcast_to(np.asarray(widths, float) / 2, self.x0.shape)
        self.pol = pol
        self.N = N
        self.M = M = M or N // 2
        th = (2 * np.arange(N) + 1) * np.pi / (2 * N)
        self.t = np.cos(th)
        T = np.cos(np.outer(np.arange(M + 3), th))
        self.T = T
        n = np.arange(M)
        self.B = T[:M] if pol == 'H' else (T[:M] - T[2:M + 2]) / 2      # basis times sqrt, without the 1/sqrt weight
        self.dB = -(n + 1)[:, None] * T[1:M + 1]
        m = len(self.x0)
        A = np.zeros((m * M, m * M), complex)
        for i in range(m):
            for j in range(m):
                S = _S_block(self.x0[i], self.a[i], self.x0[j], self.a[j], N)
                if pol == 'H':
                    b = self.a[i] * self.a[j] * self.B @ S @ self.B.T
                else:
                    b = self.a[i] * self.a[j] * k * k * self.B @ S @ self.B.T - self.dB @ S @ self.dB.T
                A[i * M:(i + 1) * M, j * M:(j + 1) * M] = b
        self.A = A

    def solve(self, theta):
        w = np.pi / self.N
        si, c = np.sin(theta), np.cos(theta)
        r = []
        for x0, a in zip(self.x0, self.a):
            x = x0 + a * self.t
            ui = np.exp(-1j * k * si * x)
            r.append(a * w * self.B @ ((k * c * ui) if self.pol == 'E' else (-1j * ui)))
        c_ = np.linalg.solve(self.A, np.concatenate(r))
        self.coef = c_.reshape(len(self.x0), self.M)
        self.f = self.coef @ self.B
        return self.coef

    def far(self, sa):
        """Far amplitude: E polarization E^(k sa), H polarization V^."""
        w = np.pi / self.N
        o = 0
        for x0, a, f in zip(self.x0, self.a, self.f):
            o = o + np.exp(1j * k * np.outer(np.atleast_1d(sa), x0 + a * self.t)) @ (a * w * f)
        return o


# ---------------------------------------------------------------- forward amplitude (first set)
def _effective_width(pol, slit, w, Zs, f0, refine=1):
    """Forward effective width (wavelengths) of a resistive sheet; refine = 2 is a finer discretization."""
    s0 = np.sin(f0)
    if slit:
        n0 = int(16 + 1.6 * np.pi * w) if pol == 'E' else int(18 + 1.8 * np.pi * w)
        n = n0 if refine == 1 else int(1.3 * n0) + 8
        return (slit_E(w, Zs, f0, n) if pol == 'E' else slit_H(w, Zs, f0, n))[1]
    if pol == 'E':
        b = abs(np.sqrt(1 - (1 / (2 * Zs)) ** 2 + 0j)) if Zs else 1
        ns = min(max(2, .7 * b), 2000 / 12 / w)
        A = strip_E(w, Zs, f0, segments_per_wavelength=ns * (1.6 if refine == 2 else 1))[0]
        return A * (Zs + 1 / (2 * s0))
    n0 = int(20 + 2.2 * np.pi * w)
    n0 += n0 % 2
    A = strip_H(w, Zs, f0, n0 if refine == 1 else n0 + 2 * int(.2 * n0 + 8))[0]
    return A * (Zs + s0 / 2) / s0


def forward_effective_width(problem, phi0_deg, refine=1):
    """Exact forward value W(delta = 0) for the angles phi0_deg (strips in metal, resistive
    sheets and impedance screens; slits in resistive sheets and impedance screens).
    refine = 2 repeats the calculation with a finer discretization."""
    f0 = np.radians(np.atleast_1d(np.asarray(phi0_deg, float)))
    edge, pol, slit, w = problem['edge'], problem['pol'], problem['geometry'] == 'slit', float(problem['width'])
    if edge == 'metal':
        if slit:
            raise ValueError('use far_field() for metallic slits')
        return _effective_width(pol, False, w, 0, f0, refine)
    z = complex(problem['z'])
    if edge == 'resistive':
        return _effective_width(pol, slit, w, z, f0, refine)
    ze = z if pol == 'E' else 1 / z
    we = 1 / (1 + ze * np.sin(f0))
    return we * _effective_width('E', slit, w, ze / 2, f0, refine) + (1 - we) * _effective_width('H', slit, w, 1 / (2 * ze), f0, refine)


def forward_set_procedure(problem, phi0_deg):
    """Procedure of the stored first set (data/forward_set.csv, column W_ie): each resistive sub-solution
    (an impedance screen has two) is compared with the Wiener-Hopf value (14 nodes); if they differ by more
    than 2e-6 w, the sub-solution is repeated with refine = 2 and the value closer to Wiener-Hopf is kept."""
    import wiener_hopf as wh
    f0 = np.radians(np.atleast_1d(np.asarray(phi0_deg, float)))
    w = float(problem['width'])

    def one(q):
        a = forward_effective_width(q, phi0_deg)
        b = wh.far_field(q, phi0_deg, [0.], nodes=14)[:, 0]
        if abs(a - b).max() > 2e-6 * w:
            a2 = forward_effective_width(q, phi0_deg, refine=2)
            if abs(a2 - b).max() < abs(a - b).max():
                a = a2
        return a
    if problem['edge'] != 'impedance':
        return one(problem)
    z = complex(problem['z'])
    ze = z if problem['pol'] == 'E' else 1 / z
    we = 1 / (1 + ze * np.sin(f0))
    sub = [one(dict(edge='resistive', pol=pol, geometry=problem['geometry'], width=w, z=Zs)) for pol, Zs in (('E', ze / 2), ('H', 1 / (2 * ze)))]
    return we * sub[0] + (1 - we) * sub[1]


# ---------------------------------------------------------------- far field (80 check problems)
def far_field(problem, phi0_deg, delta_deg=DELTA):
    """Normalized far field W[i, j] at phi0_deg[i] + delta_deg[j] by the integral equations."""
    fd = np.atleast_1d(np.asarray(phi0_deg, float))
    dd = np.asarray(delta_deg, float)
    pi = np.pi
    f = fd * pi / 180
    si = np.sin(f)[:, None]
    psi = f[:, None] + dd * pi / 180
    obs = np.cos(psi)
    so = np.sin(psi)
    so[abs(so) < 1e-12] = 0
    sign = np.where(so < 0., -1., 1.)
    ix = list(dd).index(0)

    def metal(w, pol, slit):
        pp = pol if slit else ('H' if pol == 'E' else 'E')            # Babinet for the strip
        Y = MetalSlits([0.], w, pp, N=int(110 + 5 * pi * w))
        out = []
        for i, u in enumerate(f):
            Y.solve(u - pi / 2)
            amp = Y.far(-obs[i])
            if pp == 'E':
                proj = abs(so[i]) if slit else so[i]
                out.append(amp * proj / si[i])
            else:
                out.append(amp * (sign[i] if slit else 1) / (-1j * k * si[i]))
        return np.array(out)

    def sheet(w, pol, slit, r):
        a = w / 2
        z = pi * w * obs
        if not slit:
            if pol == 'E':
                eta = abs(np.sqrt(1 - (1 / (2 * r)) ** 2 + 0j))
                seg = min(max(2., .7 * eta), 2000 / 12 / w)
                A, i, x, ww, J = strip_E(w, r, f, segments_per_wavelength=seg)
                F = np.stack([(np.exp(-1j * k * np.outer(obs[i], x)) @ (ww * J[:, i])) for i in range(len(f))])
                F *= np.exp(1j * k * a * (obs - np.cos(f)[:, None]))      # centre of the phase reference
                fac = r + 1 / (2 * si)
            else:
                A, i, C = strip_H(w, r, f)
                n = np.arange(1, len(C) + 1)[:, None, None]
                q = jv(n, z) / np.where(abs(z) < 1e-10, 1, z)
                q = np.where(abs(z) < 1e-10, .5 * (n == 1), q)
                F = np.sum(C[:, :, None] * (a * pi * n * (-1j) ** (n - 1) * q), axis=0)
                fac = (r + si / 2) * so / si ** 2
            assert np.max(abs(A - F[:, ix])) < 1e-9
            return F * fac
        if pol == 'E':
            C, A = slit_E(w, r, f)
            n = np.arange(len(C))[:, None, None]
            P = 2 * a * (-1j) ** n * spherical_jn(n, abs(z)) * np.where(z < 0, (-1.) ** n, 1.)   # j_n(-x) = (-1)^n j_n(x)
            fac = (r + 1 / (2 * si)) * 2 * abs(so) / (1 + 2 * r * abs(so))
        else:
            C, A = slit_H(w, r, f)
            n = np.arange(len(C))[:, None, None]
            P = pi * a * (-1j) ** n * jv(n, z)
            fac = (so / si) / (r + abs(so) / 2)
        F = -np.sum(C[:, :, None] * P, axis=0) * fac
        assert np.max(abs(A - F[:, ix])) < 1e-9
        return F

    edge, pol, slit, w = problem['edge'], problem['pol'], problem['geometry'] == 'slit', float(problem['width'])
    if edge == 'metal':
        return metal(w, pol, slit)
    z = complex(problem['z'])
    if edge == 'resistive':
        return sheet(w, pol, slit, z)
    q = 1 / z if pol == 'E' else z
    e = sheet(w, 'E', slit, .5 / q)
    h = sheet(w, 'H', slit, .5 * q)
    return (q * e + si * h) / (q + si)


if __name__ == '__main__':
    p = dict(edge='impedance', pol='E', geometry='strip', width=4.2, z=0.8 - 0.5j)
    print('forward value at 90 and 60 deg:', forward_effective_width(p, [90, 60]))
    print('far field at 60 deg, delta = 0:', far_field(p, [60])[0, 12])
