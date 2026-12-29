"""Complex edge displacement for Kirchhoff diffraction integrals at thin edges.

The Kirchhoff integral of a slit or a strip does not contain the material of
the edge.  Its first-order error around the transmitted direction is removed
when each end point of the integral is displaced by the complex length d of
equation (13) of the article.  This module evaluates d, the corrected far
field, eq. (25), the bound of the theorem, eq. (16), and the two-fold estimate, eq. (27).

Only numpy is needed.  Conventions of the article:

* time factor exp(j omega t); lengths in wavelengths (lambda = 1, k = 2 pi);
* incident wave u^i = exp[jk(x cos(phi0) + y sin(phi0))], 0 < phi0 < pi, the
  screen lies on y = 0; phi0 = pi/2 is normal incidence;
* observation angle psi behind the screen, deviation delta = psi - phi0;
* u = E_z in E polarization and H_z in H polarization;
* edges (Table 1):  'metal' (perfect conductor),
                     'resistive' (sheet with surface resistivity R_e, z = R_e/Z0),
                     'impedance' (opaque screen with impedance Z on both faces, z = Z/Z0).
  A passive edge has Re(z) >= 0.

Quick start::

    import numpy as np, edge_displacement as ed
    phi0 = np.radians(60)
    ed.kd(phi0, 'resistive', 'H', z=0.52 + 0.96j)        # k d of the right edge
    ed.ends(3.65, phi0, 'resistive', 'H', z=0.52 + 0.96j)  # displaced ends of a slit
    ed.assess(3.65, 60, 'resistive', 'H', z=0.52 + 0.96j)  # report (angle in degrees)

Command line::

    python edge_displacement.py --edge resistive --pol H --z 0.52+0.96j --width 3.65 --phi0 60
"""
import numpy as np

__version__ = '1.0.0'
pi = np.pi
k = 2 * pi                      # wavenumber for lambda = 1
EDGES = ('metal', 'resistive', 'impedance')
FORMS = ('FK', 'RS', 'PO')      # Fresnel-Kirchhoff, first Rayleigh-Sommerfeld, physical optics

# Table 4 of the article: safe width w*/lambda for an error below 5 % at the deviation
# delta, valid for 45 deg <= phi0 <= 90 deg and w >= 1 lambda (values rounded up).
SAFE_WIDTH_DELTAS = (-30, -20, -10, 0, 10, 20, 30)
SAFE_WIDTH = {
    ('metal', 'Kirchhoff'): (12.1, 6.2, 8.6, 8.0, 5.6, 4.6, 5.0),
    ('metal', 'corrected'): (8.5, 5.6, 3.3, 3.0, 2.7, 3.6, 3.2),
    ('all', 'Kirchhoff'): (11.7, 5.9, 7.9, 6.3, 2.6, 4.1, 4.5),
    ('all', 'corrected'): (6.4, 4.9, 2.5, 2.3, 2.0, 2.8, 2.5),
}


def _check(edge, pol, z):
    if edge not in EDGES:
        raise ValueError('edge must be one of %s' % (EDGES,))
    if pol not in ('E', 'H'):
        raise ValueError("pol must be 'E' or 'H'")
    if edge != 'metal':
        if z is None:
            raise ValueError('z (R_e/Z0 or Z/Z0) is needed for edge %r' % edge)
        if np.any(np.real(z) < 0):
            raise ValueError('the edge is active: Re(z) < 0')


def sin_theta(edge, pol, z=None):
    """The material number sin(theta) of Table 1 (inf for metal in E, 0 for metal in H)."""
    _check(edge, pol, z)
    if edge == 'metal':
        return np.inf if pol == 'E' else 0.0
    z = np.asarray(z, complex)
    if edge == 'resistive':
        return 1 / (2 * z) if pol == 'E' else 2 * z
    return 1 / z if pol == 'E' else z


def zeta(phi0, edge, pol, z=None):
    """Weight zeta of Table 1 (share of the z-directed current in the transmitted direction)."""
    _check(edge, pol, z)
    if edge != 'impedance':
        v = 1.0 if pol == 'E' else 0.0
        return np.full(np.shape(phi0), v) if np.ndim(phi0) else v
    s = sin_theta(edge, pol, z)
    return s / (s + np.sin(phi0))


def transmission(phi0, edge, pol, z=None):
    """Transmission coefficient T of the uniform screen (Table 1)."""
    _check(edge, pol, z)
    if edge != 'resistive':
        return 0.0 * np.asarray(phi0, float)
    s, s0 = sin_theta(edge, pol, z), np.sin(phi0)
    return s0 / (s0 + s) if pol == 'E' else s / (s0 + s)


def _P_formula(phi0, th, s):
    c, ct = np.cos(phi0), np.cos(th)
    num = (pi / 2 - th) * ct - pi / 2 * c + phi0 * (np.cos(phi0) / np.sin(phi0)) * s
    return 2 * (1 + c) / pi * num / (ct ** 2 - c ** 2)


def P(phi0, s):
    """Equation (12): P(phi0, theta) with s = sin(theta), Re(s) >= 0.

    P = 1 for s = 0 and P -> 0 for |s| -> inf.  The removable points theta = phi0
    and theta = pi - phi0 are evaluated as the mean of P over a small circle
    around phi0 in the complex plane (mean value property of analytic functions).
    """
    phi0, s = np.broadcast_arrays(np.asarray(phi0, float), np.asarray(s, complex))
    out = np.empty(phi0.shape, complex)
    zero = s == 0
    infinite = ~np.isfinite(s)
    rest = ~(zero | infinite)
    out[zero] = 1.0
    out[infinite] = 0.0
    if rest.any():
        f, q = phi0[rest], s[rest]
        th = np.arcsin(q)                       # principal branch: 0 <= Re(theta) <= pi/2 for Re(s) >= 0
        c, ct = np.cos(f), np.cos(th)
        near = np.minimum(abs(c - ct), abs(c + ct)) < 1e-4
        with np.errstate(divide='ignore', invalid='ignore'):
            val = _P_formula(f.astype(complex), th, q)
        if near.any():
            fn, tn, qn = f[near], th[near], q[near]
            r = np.minimum(0.02, np.minimum(fn, pi - fn) / 4)
            ring = np.exp(1j * pi * (2 * np.arange(32) + 1) / 32)
            pts = fn[:, None] + r[:, None] * ring[None, :]
            val[near] = _P_formula(pts, tn[:, None], qn[:, None]).mean(axis=1)
        out[rest] = val
    return out if out.ndim else complex(out)


def kd(phi0, edge, pol, z=None, form='FK'):
    """k d of one edge for the incidence angle phi0 (radians).

    form 'FK': equation (13) (Fresnel-Kirchhoff integral, the default);
    'RS': first Rayleigh-Sommerfeld integral and 'PO': physical optics, equation (15).
    The edge is the right end of a slit (screen on x > w/2).  The left end of the
    same slit sees the angle pi - phi0.
    """
    _check(edge, pol, z)
    phi0 = np.asarray(phi0, float)
    c, s2 = np.cos(phi0), np.sin(phi0) ** 2
    if edge == 'metal':
        Pv, ze = (0.0, 1.0) if pol == 'E' else (1.0, 0.0)
    else:
        Pv = P(phi0, sin_theta(edge, pol, z))
        ze = zeta(phi0, edge, pol, z)
    if form == 'FK':
        return 1j / (2 * s2) * ((1 + c) * ze - (1 - c) * Pv - c)
    if form == 'RS':
        return 1j / (2 * s2) * ((1 + c) * ze - (1 - c) * Pv)
    if form == 'PO':
        return 1j * (ze - Pv) / (2 * (1 + c))
    raise ValueError('form must be one of %s' % (FORMS,))


def displacement(phi0, edge, pol, z=None, form='FK'):
    """Displacement d of one edge in wavelengths (d = kd / 2 pi)."""
    return kd(phi0, edge, pol, z, form) / k


def displacement_bound(phi0):
    """Bound of the theorem, equation (16): |d| <= lambda / (4 pi sin^2 phi0), in wavelengths."""
    return 1 / (4 * pi * np.sin(phi0) ** 2)


def ends(width, phi0, edge, pol, z=None, geometry='slit', form='FK'):
    """Displaced ends (x1, x2) of the corrected integral in wavelengths, equation (24).

    slit:  x1 = -w/2 - d(pi - phi0),  x2 = w/2 + d(phi0)
    strip: x1 = -w/2 + d(phi0),       x2 = w/2 - d(pi - phi0)
    """
    d_right = displacement(phi0, edge, pol, z, form)
    d_left = displacement(pi - np.asarray(phi0, float), edge, pol, z, form)
    if geometry == 'slit':
        return -width / 2 - d_left, width / 2 + d_right
    if geometry == 'strip':
        return -width / 2 + d_right, width / 2 - d_left
    raise ValueError("geometry must be 'slit' or 'strip'")


def obliquity(psi, phi0, edge, pol, z=None, form='FK'):
    """Factor B(psi) of the three forms; equation (5) for 'FK'."""
    psi, phi0 = np.asarray(psi, float), np.asarray(phi0, float)
    sp, s0 = np.sin(psi), np.sin(phi0)
    if form == 'FK':
        return (s0 + sp) / (2 * s0)
    if form == 'RS':
        return sp / s0
    if form == 'PO':
        _check(edge, pol, z)
        if edge == 'impedance':
            s = sin_theta(edge, pol, z)
            return (s + sp) / (s + s0)
        return np.ones_like(sp) if pol == 'E' else sp / s0
    raise ValueError('form must be one of %s' % (FORMS,))


def far_field(psi, width, phi0, edge, pol, z=None, geometry='slit', form='FK', corrected=True):
    """Kirchhoff far field F_K (equation (4)) or the corrected field F_d (equation (25)).

    psi: observation angle(s) behind the screen (radians); phi0: incidence angle (radians).
    The common factor and the amplitude 1 - T are omitted, so that F_K = w in the
    transmitted direction psi = phi0.  The exact fields of data/ use the same normalization.
    """
    psi = np.asarray(psi, float)
    phi0 = np.asarray(phi0, float)
    if corrected:
        x1, x2 = ends(width, phi0, edge, pol, z, geometry, form)
    else:
        x1, x2 = -width / 2 + 0j, width / 2 + 0j
    tau = np.cos(phi0) - np.cos(psi)
    tau = np.where(abs(psi - phi0) == 0, 0.0, tau)
    W, centre = x2 - x1, (x1 + x2) / 2
    B = obliquity(psi, phi0, edge, pol, z, form)
    return B * W * np.sinc(tau * W) * np.exp(1j * k * tau * centre)


def first_order_bound(width, phi0):
    """Right-hand side of equation (26): |d(phi0) + d(pi - phi0)| / w <= lambda / (2 pi w sin^2 phi0)."""
    return 1 / (2 * pi * width * np.sin(phi0) ** 2)


def two_fold_estimate(width, phi0):
    """Equation (27): |F/F_K - 1| < lambda / (pi w sin^2 phi0) in the transmitted direction.

    Tested for w >= 1 lambda, 45 deg <= phi0 <= 90 deg and |arg(R_e)| or |arg(Z)| <= 70 deg
    (metal included).  It does not hold for almost lossless sheets that guide a surface wave.
    """
    return 1 / (pi * width * np.sin(phi0) ** 2)


def first_order_correction(width, phi0, edge, pol, z=None, geometry='slit', form='FK'):
    """Relative first-order correction F_d/F_K - 1 in the transmitted direction."""
    x1, x2 = ends(width, phi0, edge, pol, z, geometry, form)
    return (x2 - x1) / width - 1


def plate_deviation(w_par, w_perp, edge='metal', z=None):
    """Equation (28): deviation eps = F/F_PO - 1 of the forward amplitude of a thin
    plate at normal incidence.  w_par: length of the sides parallel to E^i (they act in
    E polarization); w_perp: length of the sides perpendicular to E^i.  Physical optics
    form, both pairs of edges displaced.  edge: 'metal' or 'resistive' (z = R_e/Z0)."""
    if edge not in ('metal', 'resistive'):
        raise ValueError("plate_deviation supports 'metal' and 'resistive'")
    dE = displacement(pi / 2, edge, 'E', z, 'PO')
    dH = displacement(pi / 2, edge, 'H', z, 'PO')
    return (1 - 2 * dE / w_perp) * (1 - 2 * dH / w_par) - 1


def safe_width(delta_deg, edge, integral='corrected'):
    """Safe width of Table 4 (lambda) for 45 <= phi0 <= 90 deg, or None if delta is not tabulated."""
    key = ('metal' if edge == 'metal' else 'all', integral)
    if delta_deg not in SAFE_WIDTH_DELTAS:
        return None
    return SAFE_WIDTH[key][SAFE_WIDTH_DELTAS.index(delta_deg)]


def assess(width, phi0_deg, edge, pol, z=None, geometry='slit', tolerance=0.05):
    """Three steps of the Discussion for one slit or strip; phi0 in degrees.  Returns a dict."""
    f = np.radians(phi0_deg)
    out = dict(width=width, phi0_deg=phi0_deg, edge=edge, pol=pol, z=z, geometry=geometry)
    out['kd_right'] = complex(kd(f, edge, pol, z))
    out['kd_left'] = complex(kd(pi - f, edge, pol, z))
    x1, x2 = ends(width, f, edge, pol, z, geometry)
    out['ends'] = (complex(x1), complex(x2))
    out['first_order_correction'] = complex(first_order_correction(width, f, edge, pol, z, geometry))
    out['first_order_bound'] = float(first_order_bound(width, f))
    out['two_fold_estimate'] = float(two_fold_estimate(width, f))
    if edge != 'metal':
        phase = np.degrees(np.angle(complex(z)))
        out['two_fold_estimate_tested'] = bool(abs(phase) <= 70)
        out['surface_wave'] = bool(phase > 70 if pol == 'H' else phase < -70)      # side of the phase that supports a surface wave
    else:
        out['two_fold_estimate_tested'] = True
        out['surface_wave'] = False
    out['kirchhoff_sufficient_forward'] = bool(out['two_fold_estimate_tested'] and out['two_fold_estimate'] < tolerance)
    if 45 <= phi0_deg <= 90 and width >= 1:
        out['safe_deviations_corrected'] = [d for d in SAFE_WIDTH_DELTAS if width >= safe_width(d, edge, 'corrected')]
        out['safe_deviations_kirchhoff'] = [d for d in SAFE_WIDTH_DELTAS if width >= safe_width(d, edge, 'Kirchhoff')]
    return out


def _report(r):
    lines = ['%s %s, %s polarization, w = %g lambda, phi0 = %g deg%s' % (
        r['edge'], r['geometry'], r['pol'], r['width'], r['phi0_deg'], '' if r['z'] is None else ', z = %s' % r['z']),
        'k d(phi0)      = %+.5f%+.5fj   (right edge)' % (r['kd_right'].real, r['kd_right'].imag),
        'k d(pi - phi0) = %+.5f%+.5fj   (left edge)' % (r['kd_left'].real, r['kd_left'].imag),
        'displaced ends x1 = %s, x2 = %s (wavelengths)' % tuple('%+.5f%+.5fj' % (v.real, v.imag) for v in r['ends']),
        'first-order correction F_d/F_K - 1 = %+.4f%+.4fj (bound %.4f, eq. (26))' % (
            r['first_order_correction'].real, r['first_order_correction'].imag, r['first_order_bound']),
        'two-fold estimate of |F/F_K - 1| (eq. (27)) = %.4f%s' % (
            r['two_fold_estimate'], '' if r['two_fold_estimate_tested'] else '  [not tested for |phase| > 70 deg]')]
    if 'safe_deviations_corrected' in r:
        lines.append('deviations of Table 4 where the width is safe: Kirchhoff %s, corrected %s' % (
            r['safe_deviations_kirchhoff'] or 'none', r['safe_deviations_corrected'] or 'none'))
    if r['surface_wave']:
        lines.append('WARNING: this almost lossless edge can guide a surface wave; the widths of Table 4 do not protect here, use an exact solution (Sec. 5)')
    return '\n'.join(lines)


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(description='Complex edge displacement of a Kirchhoff integral.')
    a.add_argument('--edge', choices=EDGES, required=True)
    a.add_argument('--pol', choices=('E', 'H'), required=True)
    a.add_argument('--z', type=complex, default=None, help='R_e/Z0 (resistive) or Z/Z0 (impedance), e.g. 0.5+0.2j')
    a.add_argument('--width', type=float, required=True, help='width in wavelengths')
    a.add_argument('--phi0', type=float, required=True, help='angle between incident ray and screen (deg)')
    a.add_argument('--geometry', choices=('slit', 'strip'), default='slit')
    r = a.parse_args()
    print(_report(assess(r.width, r.phi0, r.edge, r.pol, r.z, r.geometry)))
