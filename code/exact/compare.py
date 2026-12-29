"""Compare the Kirchhoff integral and its corrected form with the exact solution for your own slit or strip.

    python code/exact/compare.py --edge impedance --pol E --geometry strip --width 4.2 --z 0.8-0.5j --phi0 55
    python code/exact/compare.py --edge metal --pol H --geometry slit --width 3 --phi0 70 --second-method

Prints, for delta = psi - phi0 from -60 to 60 deg, the normalized exact field W (Wiener-Hopf),
the errors |F - W| / |W(delta = 0)| of the three forms without and with the displaced edges and,
with --second-method, the difference between the two exact methods.  Directions with psi < 10 deg
are marked; the article uses psi >= 10 deg.
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import wiener_hopf as wh
import edge_displacement as ed

a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
a.add_argument('--edge', choices=ed.EDGES, required=True)
a.add_argument('--pol', choices=('E', 'H'), required=True)
a.add_argument('--geometry', choices=('slit', 'strip'), required=True)
a.add_argument('--width', type=float, required=True, help='width in wavelengths')
a.add_argument('--z', type=complex, default=0j, help='R_e/Z0 (resistive) or Z/Z0 (impedance)')
a.add_argument('--phi0', type=float, required=True, help='angle between the incident ray and the screen (deg)')
a.add_argument('--nodes', type=int, default=26, help='Gauss nodes of the Wiener-Hopf method')
a.add_argument('--second-method', action='store_true', help='also solve the integral equations (slower)')
r = a.parse_args()
p = dict(edge=r.edge, pol=r.pol, geometry=r.geometry, width=r.width, z=r.z)
z = None if r.edge == 'metal' else r.z
t = time.time()
W = wh.far_field(p, [r.phi0], nodes=r.nodes)[0]
tw = time.time() - t
f = np.radians(r.phi0)
psi = np.radians(r.phi0 + wh.DELTA)
den = abs(W[12])
E = {(form, c): abs(ed.far_field(psi, r.width, f, r.edge, r.pol, z, r.geometry, form, c) - W) / den
     for form in ed.FORMS for c in (False, True)}
if r.second_method:
    import integral_equation as ie
    t = time.time()
    V = ie.far_field(p, [r.phi0])[0]
    ti = time.time() - t
print('%s %s, %s polarization, w = %g lambda, phi0 = %g deg%s' % (r.edge, r.geometry, r.pol, r.width, r.phi0,
      '' if z is None else ', z = %s' % z))
print('k d(phi0) = %.5f%+.5fj, k d(pi - phi0) = %.5f%+.5fj; Wiener-Hopf %.3f s' % (
    *(lambda v: (v.real, v.imag))(complex(ed.kd(f, r.edge, r.pol, z))), *(lambda v: (v.real, v.imag))(complex(ed.kd(np.pi - f, r.edge, r.pol, z))), tw))
head = ' delta   psi      |W|/w   ' + '   '.join('%s raw  %s cor' % (q, q) for q in ed.FORMS) + ('   |W_ie - W|' if r.second_method else '')
print(head)
for j, d in enumerate(wh.DELTA):
    line = '%+5d %6.1f%s %8.4f  ' % (d, r.phi0 + d, ' ' if r.phi0 + d >= 10 else '*', abs(W[j]) / r.width)
    line += '  '.join('%6.2f%% %6.2f%%' % (100 * E[(q, False)][j], 100 * E[(q, True)][j]) for q in ed.FORMS)
    if r.second_method:
        line += '   %.1e' % (abs(V[j] - W[j]) / den)
    print(line)
m = (r.phi0 + wh.DELTA >= 10) & (abs(wh.DELTA) <= 30)
print('largest FK error for |delta| <= 30 and psi >= 10: Kirchhoff %.2f %%, corrected %.2f %%' % (
    100 * E[('FK', False)][m].max(), 100 * E[('FK', True)][m].max()))
if r.second_method:
    print('second method: %.2f s, largest difference %.1e of |W(0)|' % (ti, (abs(V - W) / den).max()))
