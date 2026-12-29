"""First three-dimensional method of moments (Section 4.5, Fig. 2, data/plates/metal_plate_runs.csv).

Thin perfectly conducting rectangular plate in free space at normal incidence, exp(+j omega t),
lambda = 1 (k = 2 pi), eta = 1.  Electric field integral equation with rooftop basis functions on a
uniform grid and Galerkin testing.  The matrix elements depend only on index differences, so that the
matrix-vector product is done exactly with FFTs; the system is solved with GMRES and a circulant
(infinite-plane) preconditioner.

Plate: 0 < x < Nx*D, 0 < y < Ny*D, z = 0.  Incident field E = y^ exp(-jkz).
Output: ratio = forward amplitude / physical optics = int J_y dS / (2A).

Kernel integrals: the cross-correlation of two basis functions reduces the fourfold integral to a twofold one,
  P(p,q)   = D^4 int int Lam(s-p) Lam(t-q) G(D sqrt(s^2+t^2)) ds dt   (pulse-pulse, charge)
  Axx(p,q) = D^4 int int B(s-p)   Lam(t-q) G ds dt                    (x rooftop - x rooftop)
  Ayy(p,q) = D^4 int int Lam(s-p) B(t-q)   G ds dt
with the triangle Lam and the cubic B-spline B = Lam * Lam.  The cell touching the origin is integrated
with a Duffy transformation, the others with Gauss-Legendre rules.

Needs numpy and scipy.  Example (2 lambda square, 24 cells per wavelength, about 0.2 s):

    python rooftop_mom.py --wx 2 --wy 2 --cells 24
"""
import time
import numpy as np
import scipy.fft as sfft
import scipy.sparse.linalg as spla

WAVENUMBER = 2 * np.pi


def _gl01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def _B(s):
    s = np.abs(s)
    return np.where(s <= 1, 2 / 3 - s**2 + s**3 / 2, np.where(s <= 2, (2 - s)**3 / 6, 0.0))


def _Lam(s):
    return np.maximum(0.0, 1 - np.abs(s))


def _G(R, k):
    return np.exp(-1j * k * R) / (4 * np.pi * R)


def cell_integrals(k, D, ni, nj, ng=10, ngs=20):
    """C[name][d,e,i,j] = int_0^1 int_0^1 w1_d(sig) w2_e(tau) G(D sqrt((i+sig)^2+(j+tau)^2)) dsig dtau.
    BL: w1 = B(d+sig), d=-2..1; w2 = Lam(e+tau), e=-1..0.   LB: w1 = Lam, w2 = B.   LL: both Lam."""
    x, w = _gl01(ng)
    Bt = np.array([_B(d + x) for d in (-2, -1, 0, 1)])
    Lt = np.array([_Lam(e + x) for e in (-1, 0)])
    C = {'BL': np.zeros((4, 2, ni, nj), complex), 'LB': np.zeros((2, 4, ni, nj), complex),
         'LL': np.zeros((2, 2, ni, nj), complex)}
    tj = (np.arange(nj)[:, None] + x[None, :])
    block = max(1, int(4e6 // (nj * ng * ng)))
    for i0 in range(0, ni, block):
        ii = np.arange(i0, min(ni, i0 + block))
        si = ii[:, None] + x[None, :]
        R = D * np.sqrt(si[:, None, :, None]**2 + tj[None, :, None, :]**2)
        if i0 == 0:
            R[0, 0] = 1.0                                    # singular cell, treated below
        g = _G(R, k) * (w[:, None] * w[None, :])
        C['BL'][:, :, ii, :] = np.einsum('ijmn,dm,en->deij', g, Bt, Lt, optimize=True)
        C['LB'][:, :, ii, :] = np.einsum('ijmn,dm,en->deij', g, Lt, Bt, optimize=True)
        C['LL'][:, :, ii, :] = np.einsum('ijmn,dm,en->deij', g, Lt, Lt, optimize=True)
    # singular cell (0, 0): Duffy.  Triangle 1: sig = u, tau = u v; triangle 2: sig = u v, tau = u.  Jacobian u.
    u, wu = _gl01(ngs)
    U, V = np.meshgrid(u, u, indexing='ij')
    W = wu[:, None] * wu[None, :]
    gu = np.exp(-1j * k * D * U * np.sqrt(1 + V**2)) / (4 * np.pi * D * np.sqrt(1 + V**2))   # = G * u
    for name, f1, n1, f2, n2 in (('BL', _B, (-2, -1, 0, 1), _Lam, (-1, 0)), ('LB', _Lam, (-1, 0), _B, (-2, -1, 0, 1)),
                                 ('LL', _Lam, (-1, 0), _Lam, (-1, 0))):
        for a, d in enumerate(n1):
            for b, e in enumerate(n2):
                t1 = np.sum(W * gu * f1(d + U) * f2(e + U * V))
                t2 = np.sum(W * gu * f1(d + U * V) * f2(e + U))
                C[name][a, b, 0, 0] = t1 + t2
    return C


def _fold(Cde, n1, n2, P, Q):
    """K(p,q) = sum (with reflections) Cde[d,e][i,j], p = 0..P-1, q = 0..Q-1; n1, n2: piece indices."""
    K = np.zeros((P, Q), complex)
    ni, nj = Cde.shape[2:]
    p = np.arange(P)
    q = np.arange(Q)
    for a, d in enumerate(n1):
        xs = []
        i = p + d
        m = (i >= 0) & (i < ni)
        xs.append((m, i))
        i2 = d - p                                           # reflection: B(s+p)
        m2 = (i2 >= 0) & (i2 < ni)
        xs.append((m2, i2))
        for b, e in enumerate(n2):
            ys = []
            j = q + e
            mj = (j >= 0) & (j < nj)
            ys.append((mj, j))
            j2 = e - q
            mj2 = (j2 >= 0) & (j2 < nj)
            ys.append((mj2, j2))
            for (mx, ix) in xs:
                if not mx.any():
                    continue
                for (my, jy) in ys:
                    if not my.any():
                        continue
                    K[np.ix_(p[mx], q[my])] += Cde[a, b][np.ix_(ix[mx], jy[my])]
    return K


def kernel_tables(k, D, Nx, Ny, ng=10, ngs=20):
    C = cell_integrals(k, D, Nx + 3, Ny + 3, ng, ngs)
    P = D**4 * _fold(C['LL'], (-1, 0), (-1, 0), Nx + 1, Ny + 1)
    Axx = D**4 * _fold(C['BL'], (-2, -1, 0, 1), (-1, 0), Nx + 1, Ny + 1)
    Ayy = D**4 * _fold(C['LB'], (-1, 0), (-2, -1, 0, 1), Nx + 1, Ny + 1)
    return P, Axx, Ayy


class Plate:
    def __init__(self, Nx, Ny, D, k=WAVENUMBER, ng=10, ngs=20, workers=2):
        self.Nx, self.Ny, self.D, self.k, self.workers = Nx, Ny, D, k, workers
        t = time.time()
        P, Axx, Ayy = kernel_tables(k, D, Nx, Ny, ng, ngs)
        self.P, self.Axx, self.Ayy = P, Axx, Ayy
        self.Lx, self.Ly = sfft.next_fast_len(2 * Nx), sfft.next_fast_len(2 * Ny)
        self.hP = self._wrap(P)
        self.hAxx = self._wrap(Axx)
        self.hAyy = self._wrap(Ayy)
        self.nx = (Nx - 1) * Ny
        self.ny = Nx * (Ny - 1)
        self.n = self.nx + self.ny
        self.t_kernel = time.time() - t
        self.count = 0

    def _wrap(self, K):
        Lx, Ly, Nx, Ny = self.Lx, self.Ly, self.Nx, self.Ny
        Kw = np.zeros((Lx, Ly), complex)
        p = np.arange(-(Nx - 1), Nx)
        q = np.arange(-(Ny - 1), Ny)
        Kw[np.ix_(p % Lx, q % Ly)] = K[np.ix_(np.abs(p), np.abs(q))]
        return sfft.fft2(Kw, workers=self.workers)

    def _convolve(self, hK, X, shape):
        Y = sfft.ifft2(hK * sfft.fft2(X, s=(self.Lx, self.Ly), workers=self.workers), workers=self.workers)
        return Y[:shape[0], :shape[1]]

    def split(self, v):
        """Currents J_x ((Nx-1) x Ny, at the vertical cell edges) and J_y (Nx x (Ny-1))."""
        return v[:self.nx].reshape(self.Nx - 1, self.Ny), v[self.nx:].reshape(self.Nx, self.Ny - 1)

    def matvec(self, v):
        """Z v with Z = j k A + (1/(j k)) Div^T P Div (eta = 1)."""
        self.count += 1
        Nx, Ny, D, k = self.Nx, self.Ny, self.D, self.k
        Jx, Jy = self.split(np.asarray(v, complex))
        div = np.zeros((Nx, Ny), complex)
        div[1:, :] += Jx
        div[:-1, :] -= Jx
        div[:, 1:] += Jy
        div[:, :-1] -= Jy
        div *= -1.0 / D                        # div[c] = (a_{c+1} - a_c)/D
        S = self._convolve(self.hP, div, (Nx, Ny))
        ox = 1j * k * self._convolve(self.hAxx, Jx, (Nx - 1, Ny)) + (S[:-1, :] - S[1:, :]) / (1j * k * D)
        oy = 1j * k * self._convolve(self.hAyy, Jy, (Nx, Ny - 1)) + (S[:, :-1] - S[:, 1:]) / (1j * k * D)
        return np.concatenate([ox.ravel(), oy.ravel()])

    def rhs(self):
        """Normal incidence, E = y^: V_m = int f_m . E^i dS."""
        b = np.zeros(self.n, complex)
        b[self.nx:] = self.D**2
        return b

    def ratio(self, v):
        """Forward amplitude / physical optics = int J_y dS / (2A), and the same for J_x (cross polarization)."""
        Jx, Jy = self.split(v)
        A = self.Nx * self.Ny * self.D**2
        return Jy.sum() * self.D**2 / (2 * A), Jx.sum() * self.D**2 / (2 * A)

    def setup_preconditioner(self, floor=1e-3):
        Lx, Ly, D, k = self.Lx, self.Ly, self.D, self.k
        ax = 2 * np.pi * sfft.fftfreq(Lx)[:, None]
        ay = 2 * np.pi * sfft.fftfreq(Ly)[None, :]
        dx = (np.exp(1j * ax) - 1) / D
        dy = (np.exp(1j * ay) - 1) / D
        tx = (np.exp(-1j * ax) - 1) / D
        ty = (np.exp(-1j * ay) - 1) / D
        c = 1 / (1j * k)
        Zxx = 1j * k * self.hAxx + c * tx * self.hP * dx
        Zxy = c * tx * self.hP * dy
        Zyx = c * ty * self.hP * dx
        Zyy = 1j * k * self.hAyy + c * ty * self.hP * dy
        det = Zxx * Zyy - Zxy * Zyx
        scale = np.abs(Zxx) * np.abs(Zyy) + np.abs(Zxy) * np.abs(Zyx)
        small = np.abs(det) < floor * scale
        det = np.where(small, floor * scale * np.exp(1j * np.angle(det + 1e-300)), det)
        self.Mi = (Zyy / det, -Zxy / det, -Zyx / det, Zxx / det)
        self.n_small = int(small.sum())

    def precondition(self, v):
        Nx, Ny, Lx, Ly = self.Nx, self.Ny, self.Lx, self.Ly
        Jx, Jy = self.split(np.asarray(v, complex))
        X = np.zeros((Lx, Ly), complex)
        Y = np.zeros((Lx, Ly), complex)
        X[1:Nx, :Ny] = Jx
        Y[:Nx, 1:Ny] = Jy
        hX = sfft.fft2(X, workers=self.workers)
        hY = sfft.fft2(Y, workers=self.workers)
        a, b, c, d = self.Mi
        oX = sfft.ifft2(a * hX + b * hY, workers=self.workers)[1:Nx, :Ny]
        oY = sfft.ifft2(c * hX + d * hY, workers=self.workers)[:Nx, 1:Ny]
        return np.concatenate([oX.ravel(), oY.ravel()])

    def solve(self, rtol=1e-7, restart=200, maxiter=40, preconditioner=True, x0=None):
        b = self.rhs()
        A = spla.LinearOperator((self.n, self.n), matvec=self.matvec, dtype=complex)
        M = None
        if preconditioner:
            self.setup_preconditioner()
            M = spla.LinearOperator((self.n, self.n), matvec=self.precondition, dtype=complex)
        self.count = 0
        t = time.time()
        x, info = spla.gmres(A, b, x0=x0, rtol=rtol, atol=0.0, restart=restart, maxiter=maxiter, M=M)
        residual = np.linalg.norm(self.matvec(x) - b) / np.linalg.norm(b)
        return x, dict(info=int(info), matrix_vector_products=self.count - 1, relative_residual=float(residual), solve_time_s=time.time() - t)

    def power_balance(self, v, nth=None, nph=None):
        """P_scattered / P_extinguished; P_ext = Re(int J_y dS)/2, P_sca = (k^2/(32 pi^2)) int (|N_th|^2+|N_ph|^2) dOmega."""
        Nx, Ny, D, k = self.Nx, self.Ny, self.D, self.k
        Jx, Jy = self.split(v)
        size = max(Nx, Ny) * D
        nth = nth or int(2 * k * size / np.pi + 24)
        nph = nph or 2 * int(2 * k * size / np.pi + 24)
        mu, wmu = _gl01(nth)                        # mu = cos(theta), upper half space (times 2 by symmetry)
        ph = 2 * np.pi * (np.arange(nph) + 0.5) / nph
        MU, PH = np.meshgrid(mu, ph, indexing='ij')
        ST = np.sqrt(1 - MU**2)
        kx = (k * ST * np.cos(PH)).ravel()
        ky = (k * ST * np.sin(PH)).ravel()
        xn = np.arange(1, Nx) * D
        xc = (np.arange(Nx) + 0.5) * D
        yn = np.arange(1, Ny) * D
        yc = (np.arange(Ny) + 0.5) * D

        def snc(t):
            return np.sinc(t / np.pi)
        Nxh = np.einsum('dm,mn,dn->d', np.exp(1j * np.outer(kx, xn)), Jx, np.exp(1j * np.outer(ky, yc)), optimize=True)
        Nxh *= D**2 * snc(kx * D / 2)**2 * snc(ky * D / 2)
        Nyh = np.einsum('dm,mn,dn->d', np.exp(1j * np.outer(kx, xc)), Jy, np.exp(1j * np.outer(ky, yn)), optimize=True)
        Nyh *= D**2 * snc(kx * D / 2) * snc(ky * D / 2)**2
        cp, sp, ct = np.cos(PH).ravel(), np.sin(PH).ravel(), MU.ravel()
        Nth = ct * (cp * Nxh + sp * Nyh)
        Nph = -sp * Nxh + cp * Nyh
        I = (np.abs(Nth)**2 + np.abs(Nph)**2).reshape(nth, nph)
        integral = 2 * np.sum(wmu[:, None] * I) * (2 * np.pi / nph)
        Psca = k**2 / (32 * np.pi**2) * integral
        Pext = 0.5 * np.real(Jy.sum() * D**2)
        return Psca / Pext, Psca, Pext


def run(wx, wy, cells, rtol=1e-7, maxiter=30, restart=None, power=False, workers=2):
    """One plate of the stored runs: wx, wy in wavelengths, cells per wavelength.
    restart = max(60, min(700, 2.4e9/(16 n))) with n = 2 Nx Ny, as in the stored runs."""
    Nx, Ny = int(round(wx * cells)), int(round(wy * cells))
    restart = restart or int(max(60, min(700, 2.4e9 / (16 * 2 * Nx * Ny))))
    t = time.time()
    L = Plate(Nx, Ny, 1.0 / cells, workers=workers)
    x, info = L.solve(rtol=rtol, restart=restart, maxiter=maxiter)
    r, rx = L.ratio(x)
    out = dict(wx=wx, wy=wy, cells_per_wavelength=cells, Nx=Nx, Ny=Ny, unknowns=L.n, ratio=complex(r), cross_polarized=float(abs(rx)),
               gmres_restart=restart, total_time_s=time.time() - t, **info)
    if power:
        out['power_ratio'] = float(L.power_balance(x)[0])
    return out, L, x


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(description='Forward amplitude of a thin metallic plate at normal incidence (E along y).')
    a.add_argument('--wx', type=float, required=True, help='side along x = length of the sides perpendicular to E (wavelengths)')
    a.add_argument('--wy', type=float, required=True, help='side along y = length of the sides parallel to E (wavelengths)')
    a.add_argument('--cells', type=int, default=24, help='cells per wavelength')
    r = a.parse_args()
    out, L, x = run(r.wx, r.wy, r.cells)
    print('%g x %g lambda, %d cells per wavelength, %d unknowns' % (r.wx, r.wy, r.cells, out['unknowns']))
    print('forward amplitude / physical optics = %.10f%+.10fj (cross-polarized %.1e)' % (out['ratio'].real, out['ratio'].imag, out['cross_polarized']))
    print('GMRES: %d matrix-vector products, residual %.1e, %.2f s' % (out['matrix_vector_products'], out['relative_residual'], out['total_time_s']))
