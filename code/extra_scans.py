"""Two extra scans of the article with the Wiener-Hopf solver of this archive.

1. Unknown edge (Sec. 4.4): 540 resistive sheets and impedance screens with a phase within
   +-70 deg; largest error of the Kirchhoff integral for w >= 12.1 and of the displaced
   integral for w >= 8.5 within |delta| <= 30 deg -> data/thresholds/unknown_edge_scan.csv
2. Metal over all directions psi = 10..170 deg (Sec. 5) -> data/metal_scan/metal_wide_angle.csv

Usage: python code/extra_scans.py [processes]      (about 1 min with 8 processes)
"""
import csv, os, sys
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(HERE, 'exact')]
from multiprocessing import Pool
import numpy as np
import edge_displacement as ed
import wiener_hopf as wh

DELTA = np.arange(-30, 31, 5.)
PHI0 = [45., 47., 50., 55., 60., 70., 80., 90.]
WIDTHS = np.r_[np.arange(8.5, 14.01, .1), np.arange(14.5, 20.1, .5)]


def model(width, phi0, delta, edge, pol, z, geometry, corrected):
    f = np.radians(phi0)
    kirchhoff = ed.far_field(f, width, f, edge, pol, z, geometry=geometry, corrected=False)
    return ed.far_field(f + np.radians(delta), width, f, edge, pol, z, geometry=geometry, corrected=corrected) / kirchhoff * width


def unknown_edge(a):
    edge, pol, geometry, z = a
    out = [0., 0.]
    for w in WIDTHS:
        W = wh.far_field(dict(edge=edge, pol=pol, geometry=geometry, width=w, z=z), PHI0, DELTA)
        for Wf, f in zip(W, PHI0):
            ok = f + DELTA >= 10
            for c, limit in ((0, 12.1), (1, 8.5)):
                if w >= limit - 1e-9:
                    e = 100 * np.abs(model(w, f, DELTA, edge, pol, z, geometry, bool(c)) - Wf) / abs(Wf[6])
                    out[c] = max(out[c], float(e[ok].max()))
    return [edge, pol, geometry, z.real, z.imag] + out


def metal(a):
    w, f, pol = a
    d = np.arange(10, 171, 1.) - f
    W = wh.far_field(dict(edge='metal', pol=pol, geometry='strip', width=w, z=None), [f], d)[0]
    near = np.abs(d) <= 30
    e = [100 * np.abs(model(w, f, d, 'metal', pol, None, 'strip', c) - W) / abs(W[d == 0][0]) for c in (False, True)]
    return [w, f, pol, e[0].max(), e[1].max(), e[0][near].max(), e[1][near].max()]


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    J = [(edge, pol, g, complex(m * np.exp(1j * np.radians(p)))) for edge in ('resistive', 'impedance') for pol in 'EH' for g in ('slit', 'strip')
         for p in (-70, -65, -50, -25, 0, 25, 50, 65, 70) for m in (np.geomspace(.02, 3, 7) if edge == 'resistive' else np.geomspace(.03, 30, 8))]
    M = [(round(float(w), 1), float(f), pol) for w in np.arange(7, 20.01, .1) for f in range(45, 91) for pol in 'EH'] + [(10., 30., 'E'), (10., 30., 'H')]
    with Pool(n) as p:
        A = p.map(unknown_edge, J, chunksize=2); B = p.map(metal, M, chunksize=8)
    for path, head, rows in (('thresholds/unknown_edge_scan.csv', 'edge polarization geometry z_re z_im max_error_kirchhoff max_error_corrected', A),
                             ('metal_scan/metal_wide_angle.csv', 'width phi0_deg polarization max_error_kirchhoff max_error_corrected max_error_30_kirchhoff max_error_30_corrected', B)):
        with open(os.path.join(ROOT, 'data', path), 'w', newline='') as fh:
            c = csv.writer(fh, lineterminator='\n'); c.writerow(head.split())
            c.writerows([['%.10g' % v if isinstance(v, float) else v for v in r] for r in rows])
    print('unknown edge: Kirchhoff (w >= 12.1) %.2f %%, displaced (w >= 8.5) %.2f %%' % (max(r[5] for r in A), max(r[6] for r in A)))
    print('metal, all directions: %d cases, displaced edge worse in %d' % (len(B) - 2, sum(r[4] > r[3] for r in B[:-2])))
