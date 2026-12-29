"""Ten-line example: displace the ends of a Kirchhoff integral and compare with the exact solution."""
import os, sys
import numpy as np
import edge_displacement as ed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code', 'exact'))
from wiener_hopf import far_field as exact

w, phi0_deg, edge, pol, z, geo = 3.65, 60.0, 'resistive', 'H', 0.52 + 0.96j, 'slit'   # Fig. 4(b) of the article
phi0 = np.radians(phi0_deg)
print('k d(phi0) = %s,  k d(pi - phi0) = %s' % (np.round(ed.kd(phi0, edge, pol, z), 5), np.round(ed.kd(np.pi - phi0, edge, pol, z), 5)))
print('displaced ends x1, x2 =', np.round(ed.ends(w, phi0, edge, pol, z, geo), 5), 'wavelengths')
print('two-fold estimate of the forward error, eq. (27): %.3f' % ed.two_fold_estimate(w, phi0))
delta = np.arange(-30, 31, 10)
psi = np.radians(phi0_deg + delta)
F_K = ed.far_field(psi, w, phi0, edge, pol, z, geo, corrected=False)       # eq. (4)
F_d = ed.far_field(psi, w, phi0, edge, pol, z, geo)                        # eq. (25)
W = exact(dict(edge=edge, pol=pol, geometry=geo, width=w, z=z), [phi0_deg], delta)[0]   # Wiener-Hopf
print('\ndelta (deg)   |W|/w    error Kirchhoff   error corrected')
for d, a, b, c in zip(delta, W, F_K, F_d):
    print('%+5d      %7.4f   %9.2f %%        %7.2f %%' % (d, abs(a) / w, 100 * abs(b - a) / abs(W[3]), 100 * abs(c - a) / abs(W[3])))
