"""Recompute the numbers of the article from the stored data and compare them with the printed values.

    python reproduce_tables.py

Needs numpy and scipy (a few seconds).  Every line shows where the number appears, the printed value,
the value found and PASS or FAIL.  A printed value passes when the found value rounds to it at the
printed precision ('rounded up' where the article says so); inequalities are checked as stated.
The last line counts the checks.  The exact fields are read from data/; only the surface-wave
example of Section 3.3 is solved anew with code/exact/wiener_hopf.py (a few milliseconds).
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'code', 'exact'))
import edge_displacement as ed
import wiener_hopf as wh

DATA = os.path.join(HERE, 'data')
DELTA = np.arange(-60, 61, 5)
R = []


def show(where, printed, found, ok):
    R.append(ok)
    print('%-4s %-66s printed %-14s found %s' % ('PASS' if ok else 'FAIL', where, printed, found))


def rounds(where, printed, value, up=False):
    """printed is the string of the article; value is compared at its precision."""
    p = printed.lstrip('+')
    nd = len(p.split('.')[1]) if '.' in p else 0
    if up:
        v = math.ceil(value * 10 ** nd - 1e-9) / 10 ** nd
    else:
        v = round(value, nd)
    show(where, printed, ('%.' + str(nd + 2) + 'f') % value, abs(v - float(p)) < 10 ** -(nd + 3))


def sig(where, printed, value):
    """scientific notation, e.g. printed '8e-9' or '1.7e-6'."""
    m, e = printed.split('e')
    nd = len(m.split('.')[1]) if '.' in m else 0
    v = float(('%.' + str(nd) + 'e') % value)
    show(where, printed, '%.3e' % value, abs(v - float(printed)) <= 1e-3 * abs(float(printed)))


def equal(where, printed, value):
    show(where, str(printed), str(value), value == printed)


def holds(where, statement, value, ok):
    show(where, statement, value, bool(ok))


def read_csv(path):
    with open(os.path.join(DATA, path)) as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def num(a):
    return a.astype(float)


def model(psi_deg, phi0_deg, p, form='FK', corrected=True):
    z = None if p['edge'] == 'metal' else p['z']
    return ed.far_field(np.radians(psi_deg), p['width'], np.radians(phi0_deg), p['edge'], p['pol'], z, p['geometry'], form, corrected)


def problems(path):
    c = read_csv(path)
    out = []
    for i in range(len(c['problem_id'])):
        p = dict(edge=c['edge'][i], pol=c['polarization'][i], geometry=c['geometry'][i], width=float(c['width'][i]),
                 z=complex(float(c['z_re'][i]), float(c['z_im'][i])))
        if 'phi0_1_deg' in c:
            p['phi0_deg'] = [float(c['phi0_%d_deg' % j][i]) for j in (1, 2, 3)]
        if 'second_method_check' in c:
            p['check'] = c['second_method_check'][i] == '1'
        out.append(p)
    return out


def errors(P, W, phi0):
    """Relative errors e[problem, angle, delta, version] of the Fresnel-Kirchhoff integral (0 raw, 1 corrected)."""
    E = np.empty(W.shape + (2,))
    for i, p in enumerate(P):
        for a in range(W.shape[1]):
            f = phi0[i][a] if np.ndim(phi0) == 2 else phi0[a]
            for v in (0, 1):
                E[i, a, :, v] = abs(model(f + DELTA, f, p, 'FK', bool(v)) - W[i, a]) / abs(W[i, a, 12])
    return E


t_start = time.time()
print('Reproduction of the numbers of the article from data/ (edge_displacement %s)\n' % ed.__version__)

# ------------------------------------------------------------------ Section 3: closed form
print('--- Section 3: closed-form displacement and bound')
pi = np.pi
mx = max(abs(ed.kd(f, 'metal', 'E') * 2 * np.sin(f) ** 2 - 1j) + abs(ed.kd(f, 'metal', 'H') * 2 * np.sin(f) ** 2 + 1j) for f in np.radians([30, 45, 60, 90, 135]))
holds('Eq. (14): d = +-j lambda/(4 pi sin^2 phi0), upper sign E', 'exact', '%.1e' % mx, mx < 1e-13)
rounds('Sec. 3.1: P = 2/pi for sin(theta) = 1 at normal incidence', '0.6366', ed.P(pi / 2, 1.0).real)
sq = -2 * (ed.kd(pi / 2, 'resistive', 'E', 0.5, 'PO') + ed.kd(pi / 2, 'resistive', 'H', 0.5, 'PO'))
rounds('Eq. (29): eps ka for R_e = Z0/2, (4/pi - 1) j', '0.273', sq.imag)
v = ed.kd(pi / 2, 'impedance', 'E', 1.0)
rounds('Sec. 3.4: kd for Z = Z0 at normal incidence (imaginary part)', '-0.068', v.imag)
holds('Sec. 3.4: seven times smaller than for metal', 'about 7', '%.2f' % (0.5 / abs(v)), 6.5 <= 0.5 / abs(v) < 7.5)
lo, hi = 1.05, 2.0
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if ed.kd(pi / 2, 'impedance', 'H', lo).imag * ed.kd(pi / 2, 'impedance', 'H', mid).imag > 0 else (lo, mid)
rounds('Sec. 3.4: the displacement vanishes for sin(theta)', '1.341', lo)
rounds('Eq. (26): correction below 5 % for w >= (normal incidence)', '3.2', 1 / (2 * pi * 0.05), up=True)
rounds('Eq. (26): correction below 1 % for w >=', '16', 1 / (2 * pi * 0.01), up=True)
rounds('Eq. (27): 5 % at normal incidence for w =', '6.4', 1 / (pi * 0.05), up=True)
rng = np.random.default_rng(1)
worst = 0
for i in range(20000):
    f = rng.uniform(0.05, pi - 0.05)
    z = 10 ** rng.uniform(-3, 3) * np.exp(1j * rng.uniform(-pi / 2, pi / 2))
    worst = max(worst, abs(ed.kd(f, ('resistive', 'impedance')[i % 2], 'EH'[(i // 2) % 2], z)) * 2 * np.sin(f) ** 2)
holds('Theorem: |d| <= lambda/(4 pi sin^2 phi0), 20000 random passive edges', '|d|/bound <= 1', '%.6f' % worst, worst <= 1 + 1e-12)

gq = []
from scipy.integrate import quad
for r_ in (0.5, 0.2 + 0.5j, 0.1, 1.7 - 0.4j):
    g = 1 / (2 * r_)                                       # sin(theta_E); sin(theta_H) = 2 r = 1/g
    f_ = lambda mu, part: (lambda v: v.real if part == 0 else v.imag)(mu / (1 + (1 + mu) + np.sqrt(1 + mu) * (g + 1 / g)) / (pi * np.sqrt(mu) * (1 + mu)))
    I = quad(f_, 0, np.inf, args=(0,), limit=400)[0] + 1j * quad(f_, 0, np.inf, args=(1,), limit=400)[0]
    gq.append(abs(I - (ed.P(pi / 2, g) + ed.P(pi / 2, 1 / g) - 1)))
holds('Eq. (30): integral form = P(pi/2, theta_E) + P(pi/2, theta_H) - 1 (quadrature, 4 sheets)', 'equal', '%.1e' % max(gq), max(gq) < 1e-7)
rr = 10 ** rng.uniform(-3, 3, 20000) * np.exp(1j * rng.uniform(-pi / 2, pi / 2, 20000))
nc = (ed.P(np.full(rr.shape, pi / 2), 1 / (2 * rr)) + ed.P(np.full(rr.shape, pi / 2), 2 * rr) - 1).real
holds('Sec. 4.5: Re[P(theta_E) + P(theta_H) - 1] > 0 for passive resistive squares (20000 random)', '> 0', '%.2e' % nc.min(), nc.min() > 0)

# ------------------------------------------------------------------ Section 2.3 and Table 2
print('\n--- Section 2.3 and Table 2: exact calculations')
FS = read_csv('forward_set.csv')
pid = FS['problem_id'].astype(int)
n_prob = len(np.unique(pid))
equal('Table 2: problems of the first set', 6200, n_prob)
first = FS['phi0_deg'] == '90'
equal('Sec. 2.3: resistive / impedance / metallic problems', '4000/2000/200', '%d/%d/%d' % tuple((FS['edge'][first] == e).sum() for e in ('resistive', 'impedance', 'metal')))
w_all = num(FS['width'])
holds('Sec. 2.3: widths of the first set between 0.5 and 20 lambda', '[0.5, 20]', '[%.4f, %.4f]' % (w_all.min(), w_all.max()), w_all.min() >= 0.5 and w_all.max() <= 20)
Wwh = num(FS['W_wh_re']) + 1j * num(FS['W_wh_im'])
Wie = num(FS['W_ie_re']) + 1j * num(FS['W_ie_im'])
dif = np.abs(Wwh - Wie).reshape(-1, 5).max(1) / w_all.reshape(-1, 5)[:, 0]
sig('Sec. 2.3: median of the largest difference of each problem (rel. to w)', '8e-9', np.median(dif))
sig('Sec. 2.3: 99 % of the problems below (rel. to w)', '1.7e-6', np.quantile(dif, 0.99))
holds('Sec. 2.3: 99th percentile is below 1.7e-6', '< 1.7e-6', '%.3e' % np.quantile(dif, 0.99), np.quantile(dif, 0.99) < 1.7e-6)
sig('Sec. 2.3: largest difference of all (rel. to w)', '8.7e-4', dif.max())
equal('Sec. 2.3: problems repeated with a finer discretization', 421, len(np.unique(pid[FS['ie_refined'] != '0'])))
jm = 5 * int(dif.argmax()); zm = complex(float(FS['z_re'][jm]), float(FS['z_im'][jm]))
holds('Sec. 2.3: it belongs to an almost lossless impedance strip', 'impedance strip', '%s %s, phase %.1f deg' % (FS['edge'][jm], FS['geometry'][jm], np.degrees(np.angle(zm))), FS['edge'][jm] == 'impedance' and FS['geometry'][jm] == 'strip' and abs(np.degrees(np.angle(zm))) > 85)
LP = problems('learning_set/problems.csv')
TP = problems('test_set/problems.csv')
XP = problems('earlier_test_set/problems.csv')
for name, P in (('learning', LP), ('test', TP)):
    zz = np.array([p['z'] for p in P]); ee = np.array([p['edge'] for p in P]); ww = np.array([p['width'] for p in P])
    ok = (abs(zz[ee == 'resistive']).min() >= 0.02 and abs(zz[ee == 'resistive']).max() <= 3 and abs(zz[ee == 'impedance']).min() >= 0.03
          and abs(zz[ee == 'impedance']).max() <= 30 and abs(np.degrees(np.angle(zz[ee != 'metal']))).max() <= 90 and ww.min() >= 1 and ww.max() <= 20)
    holds('Sec. 2.3: %s set, |R_e/Z0|, |Z/Z0|, phase and width in range' % name, 'in range', 'w %.3f-%.3f' % (ww.min(), ww.max()), ok)
zz = (num(FS['z_re']) + 1j * num(FS['z_im']))[first]; ee = FS['edge'][first]
holds('Sec. 2.3: first set, |R_e/Z0| in [0.02, 3], |Z/Z0| in [0.03, 30]', 'in range', '%.3f-%.3f, %.3f-%.2f' % (
    abs(zz[ee == 'resistive']).min(), abs(zz[ee == 'resistive']).max(), abs(zz[ee == 'impedance']).min(), abs(zz[ee == 'impedance']).max()),
    abs(zz[ee == 'resistive']).min() >= .02 and abs(zz[ee == 'resistive']).max() <= 3 and abs(zz[ee == 'impedance']).min() >= .03 and abs(zz[ee == 'impedance']).max() <= 30)
SM = read_csv('second_method_check.csv')
equal('Sec. 2.3: problems repeated with the second method', 80, len(set(zip(SM['set'], SM['problem_id']))))
a = num(SM['W_wh_re']) + 1j * num(SM['W_wh_im']); b = num(SM['W_ie_re']) + 1j * num(SM['W_ie_im'])
den = np.repeat(abs(a.reshape(-1, 25)[:, 12]), 25)
sig('Sec. 2.3: largest difference of the 80 problems (rel. to transmitted)', '1.4e-6', (abs(a - b) / den).max())
TF = np.load(os.path.join(DATA, 'test_set', 'far_field.npz'))
psi_t = TF['phi0_deg'][:, :, None] + DELTA
g = (abs(TF['W'] - TF['W_60_nodes']) / abs(TF['W'][:, :, [12]]))[psi_t >= 10].max()
holds('Sec. 2.3: 26 -> 60 Gauss nodes, test set, psi >= 10 deg', '< 1e-10', '%.1e' % g, g < 1e-10)
equal('Table 2: learning set / test set problems', '768/768', '%d/%d' % (len(LP), len(TP)))
MS = np.load(os.path.join(DATA, 'metal_scan', 'metal_scan_summary.npz'))
mw = MS['width']
equal('Table 2: metal, dense scan (widths x geometries x polarizations)', 3364, len(mw) * 4)
holds('Table 2: metal widths from 1 to 40 lambda', '[1, 40]', '[%.3f, %.3f], %d widths' % (mw.min(), mw.max(), len(mw)), mw.min() == 1 and mw.max() == 40 and len(mw) == 841)
TW = read_csv('two_fold/two_fold_cases.csv')
inner = TW['group'] == 'phase_within_70'
equal('Table 2: earlier test set problems', 768, len(XP))
equal('Table 2: earlier test set, angles of incidence', '45/60/90', '/'.join('%d' % v for v in sorted(np.load(os.path.join(DATA, 'earlier_test_set', 'far_field.npz'))['phi0_deg'])))
equal('Table 2: two-fold estimate, problems', 16000, len(np.unique(TW['problem_id'])))
equal('Table 2: two-fold estimate, problems with a phase beyond +-70 deg', 2656, len(np.unique(TW['problem_id'][~inner & (TW['edge'] != 'metal')])))
equal('Sec. 3.3: of these, phase within +-70 deg', 12000, len(np.unique(TW['problem_id'][inner])))
MP = read_csv('plates/metal_plate_runs.csv')
equal('Table 2: metallic plates (runs)', 233, len(MP['set']))
equal('Table 2: largest number of unknowns', 294144, int(num(MP['unknowns']).max()))
RP = read_csv('plates/resistive_plate_runs.csv')
res = (num(RP['r_re']) != 0) | (num(RP['r_im']) != 0)
holds('Table 2: metallic plates include mesh refinement (12, 20, 24, 40, 48, 96 cells/lambda)', 'refinement', '/'.join(str(v) for v in sorted(set(MP['cells_per_wavelength'].astype(int).tolist()))), len(set(MP['cells_per_wavelength'])) >= 4)
equal('Table 2: metallic squares, second code', 30, int((~res & (RP['set'] == 'square')).sum()))
equal('Table 2: resistive plates (second code)', 160, int(res.sum()))
equal('Table 2: four values of R_e', 4, len(set(zip(RP['r_re'][res], RP['r_im'][res]))))

# ------------------------------------------------------------------ Section 3.3: two-fold estimate
print('\n--- Section 3.3: total deviation and the two-fold estimate')
q = num(TW['ratio'])
equal('Sec. 3.3: random cases with w >= 1, 45-90 deg, phase within +-70 deg', 48000, int(inner.sum()))
holds('Sec. 3.3: deviation never larger than 1.8 times eq. (26)', '< 1.8', '%.4f' % q[inner].max(), q[inner].max() < 1.8)
holds('Sec. 3.3: twice eq. (26), eq. (27), is never exceeded', '<= 2', '%.4f' % q[inner].max(), q[inner].max() <= 2)
print('     (phase 70-90 deg: %d cases, largest ratio %.3f, share above 2: %.2f %%)' % ((~inner).sum(), q[~inner].max(), 100 * (q[~inner] > 2).mean()))
Wsw = wh.far_field(dict(edge='resistive', pol='H', geometry='strip', width=3.8, z=0.007 + 0.263j), [90.], [0.])[0, 0]
rounds('Sec. 3.3: surface-wave strip, deviation |F/F_K - 1| (%)', '14', 100 * abs(Wsw / 3.8 - 1))
rounds('Sec. 3.3: eq. (27) for the same strip (%)', '8.4', 100 * ed.two_fold_estimate(3.8, pi / 2))
WT = TF['W']
ET = errors(TP, WT, TF['phi0_deg'])
J30 = np.abs(DELTA) <= 30
rounds('Sec. 3.3: test set, |delta| <= 30, displaced ends, median error (%)', '0.41', 100 * np.median(ET[:, :, J30, 1]))
lin_ok = []
for i, p in enumerate(TP):
    for a, f in enumerate(p['phi0_deg']):
        psi = np.radians(f + DELTA); tau = np.cos(np.radians(f)) - np.cos(psi); tau[12] = 0
        z = None if p['edge'] == 'metal' else p['z']
        d1 = ed.displacement(np.radians(f), p['edge'], p['pol'], z); d2 = ed.displacement(pi - np.radians(f), p['edge'], p['pol'], z)
        B = ed.obliquity(psi, np.radians(f), p['edge'], p['pol'], z); w = p['width']
        right, left = np.exp(.5j * ed.k * w * tau), np.exp(-.5j * ed.k * w * tau)
        base = w * np.sinc(w * tau)
        if p['geometry'] == 'slit':            # x2 = w/2 + d(phi0), x1 = -w/2 - d(pi - phi0)
            F_ok = B * (base + d1 * right + d2 * left)
        else:                                  # strip: x2 = w/2 - d(pi - phi0), x1 = -w/2 + d(phi0)
            F_ok = B * (base - d2 * right - d1 * left)
        lin_ok.append(abs(F_ok - WT[i, a])[J30] / abs(WT[i, a, 12]))
rounds('Sec. 3.3: same, first-order sum of the edge terms, median error (%)', '0.46', 100 * np.median(lin_ok))
SS = np.load(os.path.join(DATA, 'two_fold', 'systematic_scan.npz'))
ph = SS['phase_deg']
rounds('Sec. 3.3: systematic scan, phase within +-70 deg, largest factor', '1.9', SS['ratio'][:, ph <= 70].max())
rounds('Sec. 3.3: systematic scan, phase 80 deg, largest factor', '2.5', SS['ratio'][:, ph == 80].max())

# ------------------------------------------------------------------ Table 3
print('\n--- Section 4.1 and Table 3: transmitted direction, w >= 1 lambda')
fd = num(FS['phi0_deg']); zf = num(FS['z_re']) + 1j * num(FS['z_im'])
dsum = np.empty(len(fd), complex)
for i in range(len(fd)):
    e, p = FS['edge'][i], FS['polarization'][i]
    z = None if e == 'metal' else zf[i]
    f = np.radians(fd[i])
    dsum[i] = ed.displacement(f, e, p, z) + ed.displacement(pi - f, e, p, z)
wd = w_all + np.where(FS['geometry'] == 'slit', dsum, -dsum)
h = 100 * abs(w_all - Wie) / abs(Wie); c = 100 * abs(wd - Wie) / abs(Wie)
s1 = w_all >= 1
equal('Sec. 4.1 / Abstract: problems with w >= 1 lambda', 5033, len(np.unique(pid[s1])))
for label, e_, n_, m0, m1, p0, p1, wo in (('Metal', 'metal', 810, '5.71', '0.42', '40.4', '12.6', 0), ('Resistive sheet', 'resistive', 16240, '3.31', '0.20', '27.4', '8.3', 62),
                                           ('Impedance screen', 'impedance', 8115, '3.95', '0.31', '31.7', '9.7', 62), ('All', None, 25165, '3.56', '0.24', '29.1', '8.9', 124)):
    m = s1 & ((FS['edge'] == e_) if e_ else True)
    equal('Table 3, %s: cases' % label, n_, int(m.sum()))
    rounds('Table 3, %s: median, Kirchhoff' % label, m0, np.median(h[m]))
    rounds('Table 3, %s: median, corrected' % label, m1, np.median(c[m]))
    rounds('Table 3, %s: 95th percentile, Kirchhoff' % label, p0, np.quantile(h[m], .95))
    rounds('Table 3, %s: 95th percentile, corrected' % label, p1, np.quantile(c[m], .95))
    equal('Table 3, %s: worse' % label, wo, int((c[m] > h[m]).sum()))
H_, C_ = h[s1], c[s1]
equal('Sec. 4.1: cases moved below the 5 % level', 7562, int(((H_ > 5) & (C_ <= 5)).sum()))
equal('Sec. 4.1: cases moved above it', 23, int(((H_ <= 5) & (C_ > 5)).sum()))
rounds('Sec. 4.1: share of cases with a larger error (%)', '0.5', 100 * (C_ > H_).mean())
j = np.argmax(C_ - H_); i = np.where(s1)[0][j]
rounds('Sec. 4.1: largest increase, Kirchhoff error (%)', '9.1', H_[j])
rounds('Sec. 4.1: largest increase, corrected error (%)', '19.5', C_[j])
holds('Sec. 4.1: largest increase: H-polarized resistive strip, w = 2.1, R_e/Z0 = 0.02+0.33j', 'strip H 2.1 0.02+0.33j',
      '%s %s %.3f %.3f%+.3fj' % (FS['geometry'][i], FS['polarization'][i], w_all[i], zf[i].real, zf[i].imag),
      FS['geometry'][i] == 'strip' and FS['polarization'][i] == 'H' and FS['edge'][i] == 'resistive' and round(w_all[i], 1) == 2.1 and round(zf[i].real, 2) == 0.02 and round(zf[i].imag, 2) == 0.33)
equal('Sec. 4.1: largest increase at phi0 = (deg)', 45, int(fd[i]))

# ------------------------------------------------------------------ Section 4.2: far field, learning set
print('\n--- Section 4.2 and Figure 4: far field of the learning set at 45, 60 and 90 deg')
LF = np.load(os.path.join(DATA, 'learning_set', 'far_field.npz'))
sel = [list(LF['phi0_deg']).index(x) for x in (90., 60., 45.)]
WL = LF['W'][:, sel]; fL = np.array([90., 60., 45.])
psiL = fL[:, None] + DELTA
EL = np.empty(WL.shape + (3, 2))
for i, p in enumerate(LP):
    for a, f in enumerate(fL):
        for l, form in enumerate(('PO', 'RS', 'FK')):
            for v in (0, 1):
                EL[i, a, :, l, v] = abs(model(f + DELTA, f, p, form, bool(v)) - WL[i, a]) / abs(WL[i, a, 12])
wl = np.array([p['width'] for p in LP])
tauL = np.cos(np.radians(fL))[:, None] - np.cos(np.radians(psiL)); tauL[:, 12] = 0
lob = np.minimum(3, np.floor(abs(wl[:, None, None] * tauL[None])))
up = np.broadcast_to(psiL >= 10, lob.shape)
for name, m, r0, r1 in (('main lobe', lob == 0, '5.07', '1.58'), ('first side lobe', lob == 1, '3.12', '1.24'), ('second side lobe', lob == 2, '1.95', '0.73')):
    rounds('Sec. 4.2: FK median error, %s, Kirchhoff (%%)' % name, r0, 100 * np.median(EL[up & m][:, 2, 0]))
    rounds('Sec. 4.2: FK median error, %s, corrected (%%)' % name, r1, 100 * np.median(EL[up & m][:, 2, 1]))
out = EL[up & (lob > 0)]
med = 100 * np.median(out[:, :, 0], axis=0)
rounds('Sec. 4.2: outside the main lobe, before the correction, smallest (FK)', '1.49', med.min())
rounds('Sec. 4.2: outside the main lobe, before the correction, largest (RS)', '1.84', med.max())
holds('Sec. 4.2: the Fresnel-Kirchhoff form has the smallest one', 'FK', ('PO', 'RS', 'FK')[med.argmin()], med.argmin() == 2)
halved = []
for jd, d in enumerate(DELTA):
    m = np.broadcast_to((psiL >= 10)[None, :, jd], (len(LP), 3))
    x = EL[:, :, jd][m]
    mm = np.median(x, axis=0)
    halved.append(int((2 * mm[:, 1] <= mm[:, 0]).sum()))
halved = np.array(halved)
ok_range = DELTA[halved >= 2]
holds('Sec. 4.2: median halved in >= 2 forms at every delta from -30 to 40 deg', '-30..40', '%d..%d' % (ok_range.min(), ok_range.max()),
      set(range(-30, 41, 5)) <= set(ok_range.tolist()))
m5 = psiL == 5
x = EL[:, m5][:, :, 2]
rounds('Sec. 4.2: psi = 5 deg, FK median error, Kirchhoff (%)', '4.4', 100 * np.median(x[..., 0]))
rounds('Sec. 4.2: psi = 5 deg, FK median error, corrected (%)', '3.8', 100 * np.median(x[..., 1]))
F4 = read_csv('figure4_far_field.csv')
lid = [101, 477]
for k_, name in enumerate(('metal_slit_E', 'resistive_slit_H')):
    p = LP[lid[k_]]
    a60 = list(fL).index(60.)
    e5 = EL[lid[k_], a60, :, 2]
    m = F4['example'] == name
    dd = num(F4['delta_deg'][m]); Wd = num(F4['W_re'][m]) + 1j * num(F4['W_im'][m])
    if k_ == 0:
        equal('Fig. 4(a): metallic slit, E polarization, w = 5.39', '5.39', '%.2f' % p['width'])
        rounds('Sec. 4.2: Fig. 4(a), largest error |delta| <= 30, Kirchhoff (%)', '4.3', 100 * e5[J30, 0].max())
        rounds('Sec. 4.2: Fig. 4(a), largest error |delta| <= 30, corrected (%)', '1.7', 100 * e5[J30, 1].max())
        ed_ = abs(model(60 + dd, 60, p, 'FK', True) - Wd) / abs(Wd[dd == 0])
        rounds('Fig. 4(a): same on the 0.1-deg grid, corrected (%)', '1.7', 100 * ed_[abs(dd) <= 30].max())
    else:
        equal('Fig. 4(b): resistive slit, H, w = 3.65, R_e/Z0 = 0.52+0.96j', '3.65 0.52+0.96j', '%.2f %.2f%+.2fj' % (p['width'], p['z'].real, p['z'].imag))
    with np.errstate(divide='ignore'):          # W = 0 at psi = 0 for the metallic slit
        D = 20 * np.log10(abs(Wd) / abs(Wd[dd == 0]))
    mins = [D[i] for i in range(1, len(D) - 1) if D[i] < D[i - 1] and D[i] < D[i + 1]]
    if k_ == 0:
        allmins = list(mins)
    else:
        allmins += mins
rounds('Sec. 4.2: minima of the exact patterns, highest (dB)', '-28', max(allmins))
rounds('Sec. 4.2: minima of the exact patterns, lowest (dB)', '-35', min(allmins))
g0 = max(abs(num(F4['W_re'][(F4['delta_deg'] == '-60.0') & (F4['example'] == e)])[0]) + abs(num(F4['W_im'][(F4['delta_deg'] == '-60.0') & (F4['example'] == e)])[0]) for e in ('metal_slit_E', 'resistive_slit_H'))
holds('Fig. 4: the exact field vanishes at delta = -60 deg (psi = 0)', '0', '%.1e' % g0, g0 == 0)

# ------------------------------------------------------------------ Section 4.3: reliability map
print('\n--- Section 4.3 and Figure 5: thresholds learned on the learning set, tested on the test set')
fl = LF['phi0_deg']; psil = fl[:, None] + DELTA
EL10 = errors(LP, LF['W'], fl)
FR = json.load(open(os.path.join(DATA, 'thresholds', 'learned_thresholds.json')))


def cp(kf, n):
    return 1. if kf >= n else float(beta.ppf(.95, kf + 1, n - kf))


order = np.argsort(-wl)
T = {}
for s, name in enumerate(('Kirchhoff', 'corrected')):
    t = []
    for i_, d in enumerate(DELTA):
        u = psil[:, i_] >= 10
        if not u.any():
            t.append(np.nan); continue
        kf = np.cumsum((EL10[:, u, i_, s] > .05).any(1)[order]); n = np.arange(1, len(wl) + 1)
        qq = [jj for jj in range(len(wl)) if cp(kf[jj], n[jj]) <= .05]
        t.append(float(wl[order][qq[-1]]) if qq else np.nan)
    T[name] = np.array(t)
    frozen = np.array([np.nan if x is None else x for x in FR[name]])
    same = np.array_equal(np.isnan(T[name]), np.isnan(frozen)) and np.array_equal(T[name][~np.isnan(T[name])], frozen[~np.isnan(frozen)])
    holds('Sec. 4.3: thresholds w*(delta) relearned = frozen file, %s' % name, 'identical', 'identical' if same else 'differ', same)
wt = np.array([p['width'] for p in TP]); mat = np.array([p['edge'] for p in TP])
rng = np.random.default_rng(7)
boot = np.stack([np.bincount(bb, minlength=768) for bb in rng.integers(0, 768, (10000, 768))])
res = {}
for s, name in enumerate(('Kirchhoff', 'corrected')):
    Gd = wt[:, None] >= T[name][None, J30]
    Fd = ((ET[..., s] > .05) & (psi_t >= 10))
    Y = Gd & Fd.any(1)[:, J30]
    y, gg = Y.sum(1), Gd.sum(1)
    res[name] = dict(p=y.sum() / gg.sum(), up=np.quantile(boot @ y / (boot @ gg), .95), cov=Gd.mean(),
                     mat={m_: Y[mat == m_].sum() / Gd[mat == m_].sum() for m_ in ('metal', 'resistive', 'impedance')}, Y=Y, G=Gd)
rounds('Sec. 4.3 / Abstract: coverage, Kirchhoff (%)', '43.9', 100 * res['Kirchhoff']['cov'])
rounds('Sec. 4.3 / Abstract: coverage, displaced edge (%)', '65.1', 100 * res['corrected']['cov'])
rounds('Sec. 4.3: wrong declarations, Kirchhoff (%)', '0.4', 100 * res['Kirchhoff']['p'])
rounds('Sec. 4.3 / Abstract: wrong declarations, displaced edge (%)', '0.9', 100 * res['corrected']['p'])
rounds('Sec. 4.3: one-sided 95 % limit (resampling of problems) (%)', '1.3', 100 * res['corrected']['up'])
rounds('Sec. 4.3: share for metal (%)', '2.1', 100 * res['corrected']['mat']['metal'])
rounds('Sec. 4.3: share for resistive sheets (%)', '0.3', 100 * res['corrected']['mat']['resistive'])
rounds('Sec. 4.3: share for impedance screens (%)', '0.3', 100 * res['corrected']['mat']['impedance'])
ph = np.array([np.degrees(np.angle(p['z'])) if p['edge'] != 'metal' else np.nan for p in TP]); pol = np.array([p['pol'] for p in TP])
sw = ((mat == 'resistive') & (pol == 'H') & (ph > 70)) | ((mat == 'resistive') & (pol == 'E') & (ph < -70)) | ((mat == 'impedance') & (pol == 'H') & (ph > 70)) | ((mat == 'impedance') & (pol == 'E') & (ph < -70))
equal('Sec. 4.3: problems with |phase| > 70 deg and a surface-wave polarization', 58, int(sw.sum()))
rounds('Sec. 4.3: share of wrong declarations in this group (%)', '1.2', 100 * res['corrected']['Y'][sw].sum() / res['corrected']['G'][sw].sum())
big = wt >= 5.5
equal('Sec. 4.3: test problems with w >= 5.5 lambda', 328, int(big.sum()))
for s, name, nprint in ((0, 'Kirchhoff', 21), (1, 'displaced edge', 5)):
    equal('Sec. 4.3: of these, > 5 %% at some angle within 30 deg, %s' % name, nprint, int((ET[big][:, :, J30, s] > .05).any((1, 2)).sum()))
# earlier test (45, 60, 90 deg only)
XF = np.load(os.path.join(DATA, 'earlier_test_set', 'far_field.npz'))
TE = json.load(open(os.path.join(DATA, 'earlier_test_set', 'thresholds_earlier.json')))['thresholds']
thr = {(t['integral'], t['delta_deg']): t['threshold'] for t in TE if t['form'] == 'FK'}
fx = XF['phi0_deg']; psix = fx[:, None] + DELTA; wx = np.array([p['width'] for p in XP])
EX = errors(XP, XF['W'], fx)
Gx = np.zeros((768, 13), bool); Yx = Gx.copy()
for i_, d in enumerate(DELTA[J30]):
    jd = list(DELTA).index(d); u = psix[:, jd] >= 10
    Gx[:, i_] = wx >= thr[('corrected', int(d))]
    Yx[:, i_] = Gx[:, i_] & (EX[:, u, jd, 1] > .05).any(1)
rounds('Sec. 4.3: earlier test, coverage (%)', '65.8', 100 * Gx.mean())
rounds('Sec. 4.3: earlier test, wrong declarations (%)', '3.5', 100 * Yx.sum() / Gx.sum())
F5 = []
for name in ('Kirchhoff', 'corrected'):
    F5.append('%s: %s' % (name, ' '.join('%+d:%.1f' % (d, t) for d, t in zip(DELTA[J30], T[name][J30]))))
print('     Fig. 5 thresholds w*(delta), |delta| <= 30 (lambda, unrounded): ' + ' | '.join(F5))

# ------------------------------------------------------------------ Section 4.4: safe widths and Table 4
print('\n--- Section 4.4, Table 4 and Figure 6: safe widths')


def safe(X):
    """X[width, delta]: largest error over the angles and cases; smallest width above which no error exceeds 5 %."""
    t = []
    for i_ in range(X.shape[1]):
        jj = np.where(X[:, i_] > .05)[0]
        t.append(np.nan if len(jj) and jj[-1] == len(mw) - 1 else float(mw[jj[-1] + 1]) if len(jj) else 1.)
    return np.ceil(np.array(t) * 10 - 1e-9) / 10


hi = MS['max_error_45_90']; lo_ = MS['max_error_30_44']; mid = MS['max_error_midpoints']
cols = [list(DELTA).index(d) for d in (-30, -20, -10, 0, 10, 20, 30)]
metal = {}
for s, name in enumerate(('Kirchhoff', 'corrected')):
    metal[name] = safe(hi[:, :, :, s, 0].max(0))
for s, name, row in ((0, 'Kirchhoff', '12.1 6.2 8.6 8.0 5.6 4.6 5.0'), (1, 'Corrected', '8.5 5.6 3.3 3.0 2.7 3.6 3.2')):
    for d, pv, cc in zip((-30, -20, -10, 0, 10, 20, 30), row.split(), cols):
        rounds('Table 4, metal, %s, delta = %+d' % (name, d), pv, metal[('Kirchhoff', 'corrected')[s]][cc], up=True)
for s, name, row in ((0, 'Kirchhoff', '11.7 5.9 7.9 6.3 2.6 4.1 4.5'), (1, 'corrected', '6.4 4.9 2.5 2.3 2.0 2.8 2.5')):
    for d, pv, cc in zip((-30, -20, -10, 0, 10, 20, 30), row.split(), cols):
        rounds('Table 4, all edges, %s, delta = %+d' % (name, d), pv, T[name][cc], up=True)
rng25 = [list(DELTA).index(d) for d in range(-25, 31, 5)]
rounds('Sec. 4.4: metal, displaced edge safe from -25 to 30 deg for w >=', '5.7', metal['corrected'][rng25].max())
holds('Sec. 4.4: largest metal thresholds at delta = -30 deg', '-30', '%d, %d' % (DELTA[J30][metal['Kirchhoff'][J30].argmax()], DELTA[J30][metal['corrected'][J30].argmax()]),
      DELTA[J30][metal['Kirchhoff'][J30].argmax()] == -30 and DELTA[J30][metal['corrected'][J30].argmax()] == -30)
lowd = [list(DELTA).index(d) for d in range(-60, -34, 5)]
dec = all(np.all(np.diff(metal[n][lowd]) >= 0) and metal[n][lowd[-2]] < metal[n][list(DELTA).index(-30)] for n in metal)
holds('Sec. 4.4: metal thresholds decrease again for delta < -35 deg', 'decrease', ' | '.join(' '.join('%.1f' % v for v in metal[n][lowd]) for n in metal), dec)
ME = MS['max_error_45_90']
holds('Sec. 4.4: Babinet, slit in one polarization = strip in the other (psi >= 10)', 'identical', 'E strip = H slit: %s, E slit = H strip: %s' % (
    np.array_equal(ME[0], ME[3]), np.array_equal(ME[1], ME[2])), np.array_equal(ME[0], ME[3]) and np.array_equal(ME[1], ME[2]))
for s, name, pv in ((0, 'Kirchhoff', '6.0'), (1, 'corrected', '3.2')):
    rounds('Sec. 4.4: metal, phi0 >= 60 deg, |delta| <= 30, %s' % name, pv, safe(hi[:, :, :, s, 2].max(0))[J30].max(), up=True)
viol = 0
for s in (0, 1):
    Ts = metal[('Kirchhoff', 'corrected')[s]]
    M = mid[:, :, :, s].max(0)
    for i_ in np.where(J30)[0]:
        viol += int(((mw >= Ts[i_] - 1e-9) & (M[:, i_] > .05)).sum())
equal('Sec. 4.4: violations at the 45 intermediate angles, |delta| <= 30', 0, viol)
vo = {}
for s in (0, 1):
    Ts = metal[('Kirchhoff', 'corrected')[s]]; M = mid[:, :, :, s].max(0)
    for i_ in np.where(~J30)[0]:
        q = M[:, i_][(mw >= Ts[i_] - 1e-9) & (M[:, i_] > .05)]
        if len(q):
            vo[(s, int(DELTA[i_]))] = 100 * q.max()
holds('Sec. 4.4: violations outside, only Kirchhoff at -55 and -45 deg, below 5.03 %', '< 5.03', ' '.join('%s %d deg: %.3f' % (('Kirchhoff', 'corrected')[a_], b_, v) for (a_, b_), v in sorted(vo.items())), sorted(vo) == [(0, -55), (0, -45)] and max(vo.values()) < 5.03)
UE = read_csv('thresholds/unknown_edge_scan.csv')
equal('Sec. 4.4: sheets and screens of the unknown-edge scan', 540, len(UE['edge']))
holds('Sec. 4.4: unknown edge, errors above 12.1 and 8.5 lambda (%)', '< 4.9', 'Kirchhoff %.2f, corrected %.2f' % (num(UE['max_error_kirchhoff']).max(), num(UE['max_error_corrected']).max()), max(num(UE['max_error_kirchhoff']).max(), num(UE['max_error_corrected']).max()) < 4.9)
WA = read_csv('metal_scan/metal_wide_angle.csv'); wq = num(WA['phi0_deg']) >= 45; wk = num(WA['max_error_kirchhoff'])[wq]; wc = num(WA['max_error_corrected'])[wq]
equal('Sec. 5: metal, psi 10-170 deg, w >= 7, phi0 >= 45 deg, calculated cases', 12052, len(wk))
rounds('Sec. 5: same, largest error with the displaced edge (%)', '5.8', wc.max(), up=True)
rounds('Sec. 5: same, largest error without it (%)', '8.4', wk.max(), up=True)
equal('Sec. 5: same, cases with a larger error of the displaced edge', 3, int((wc > wk).sum()))
holds('Sec. 5: same, largest increase (%)', '< 0.25', '%.3f' % (wc - wk).max(), (wc - wk).max() < 0.25)
w3 = (num(WA['phi0_deg']) == 30) & (num(WA['width']) == 10) & (WA['polarization'] == 'H')
rounds('Sec. 5: metal, phi0 = 30 deg, w = 10, H, |delta| <= 30, displaced (%)', '8.4', num(WA['max_error_30_corrected'])[w3][0])
rounds('Sec. 5: metal, phi0 = 30 deg, w = 10, H, |delta| <= 30, Kirchhoff (%)', '12.4', num(WA['max_error_30_kirchhoff'])[w3][0])
rounds('Sec. 5: metal, phi0 = 30 deg, w = 10, H, psi 10-170 deg, displaced (%)', '26', num(WA['max_error_corrected'])[w3][0])
nar = w_all < 1
dn = np.array([ed.first_order_correction(w_all[i], np.radians(float(FS['phi0_deg'][i])), FS['edge'][i], FS['polarization'][i], None if FS['edge'][i] == 'metal' else complex(float(FS['z_re'][i]), float(FS['z_im'][i])), FS['geometry'][i]) for i in np.where(nar)[0]])
rounds('Sec. 5: 0.5 <= w < 1, median error with the displaced edge (%)', '5.7', 100 * np.median(abs(w_all[nar] * (1 + dn) - Wwh[nar]) / abs(Wwh[nar])))
rounds('Sec. 5: 0.5 <= w < 1, median error of the Kirchhoff integral (%)', '24.5', 100 * np.median(abs(w_all[nar] - Wwh[nar]) / abs(Wwh[nar])))
rounds('Sec. 5: surface-wave strip of Sec. 3.3, error of the displaced integral (%)', '10', 100 * abs(3.8 * (1 + ed.first_order_correction(3.8, pi / 2, 'resistive', 'H', 0.007 + 0.263j, 'strip')) - Wsw) / abs(Wsw))
for s, name, fwd, w30 in ((0, 'Kirchhoff', '12.6', '26.3'), (1, 'displaced', '5.9', '18.1')):
    X = np.maximum(hi[:, :, :, s, 0], lo_[:, :, :, s, 0]).max(0)
    t30 = safe(X)
    rounds('Sec. 5: metal, phi0 >= 30 deg, transmitted direction, %s' % name, fwd, t30[12], up=True)
    rounds('Sec. 5: metal, phi0 >= 30 deg, |delta| <= 30, %s' % name, w30, t30[J30].max(), up=True)
rounds('Sec. 5: metallic slit of 6 lambda is below the Kirchhoff threshold', '8.0', metal['Kirchhoff'][12], up=True)
holds('Sec. 5: 6 lambda is above the displaced thresholds from -25 to 30 deg', '6 >= max', '%.1f' % metal['corrected'][rng25].max(), 6 >= metal['corrected'][rng25].max())
holds('Sec. 5: a metallic slit of 2 lambda needs an exact solution', '2 < min', '%.1f' % np.nanmin(metal['corrected'][J30]), 2 < np.nanmin(metal['corrected'][J30]))
print('     Fig. 6(a) metal thresholds, all deviations: ' + ' | '.join('%s: %s' % (n, ' '.join('%+d:%.1f' % (d, t) for d, t in zip(DELTA, metal[n]) if t == t)) for n in metal))

# ------------------------------------------------------------------ Section 4.5: plates
print('\n--- Section 4.5 and Figure 7: metallic and resistive plates')
k = 2 * pi
runs = {}
for i in range(len(MP['set'])):
    if MP['set'][i] in ('square', 'rectangle_2to1'):
        runs.setdefault((MP['set'][i], float(MP['wx'][i]), float(MP['wy'][i])), {})[int(MP['cells_per_wavelength'][i])] = float(MP['ratio_re'][i]) + 1j * float(MP['ratio_im'][i])
rows = [(s_, x, y_, 2 * g[48] - g[24] - 1) for (s_, x, y_), g in runs.items() if 24 in g and 48 in g]
equal('Sec. 4.5: metallic results used in the fit', 99, len(rows))
fam = {'square': [], 'E_parallel_long': [], 'E_perpendicular_long': []}
for s_, x, y_, e in rows:
    a_ = min(x, y_)
    fam['square' if x == y_ else ('E_parallel_long' if y_ > x else 'E_perpendicular_long')].append((a_, e * k * a_))
win = {}
for f_, L in fam.items():
    A = np.array(sorted(L, key=lambda t: t[0])); win[f_] = A
for f_, pv in (('square', '0.009'), ('E_parallel_long', '-0.501'), ('E_perpendicular_long', '0.507')):
    A = win[f_]; m = (A[:, 0].real >= 2 - 1e-9) & (A[:, 0].real < 3 - 1e-9)
    rounds('Sec. 4.5: mean Im(eps ka), 2 <= a < 3, metal %s' % f_.replace('_', ' '), pv, A[m, 1].imag.mean())
wxv = np.array([r_[1] for r_ in rows]); wyv = np.array([r_[2] for r_ in rows]); yv = np.array([r_[3] for r_ in rows]) * k
osc = np.exp(-1j * k * wyv) / (k * wyv) ** 1.5 * k
Afit = np.array([2 / wxv, 2 / wyv, osc, 1 / (k * wxv * wyv), np.exp(-1j * k * wxv) / (k * wxv) ** 2.5 * k]).T
cf = np.linalg.lstsq(Afit, yv, rcond=None)[0]
rounds('Sec. 4.5: fitted kd, E polarization (aperture sign, Re)', '0.004', -cf[0].real)
rounds('Sec. 4.5: fitted kd, H polarization (aperture sign, Re)', '-0.003', -cf[1].real)
rounds('Sec. 4.5: fitted kd, E polarization (aperture sign, Im)', '0.499', -cf[0].imag)
rounds('Sec. 4.5: fitted kd, H polarization (aperture sign, Im)', '-0.499', -cf[1].imag)
sec = (num(RP['r_re']) == 0) & (num(RP['r_im']) == 0)
a2 = num(RP['a'])[sec]; e2 = (num(RP['eps_ka_extrapolated_re']) + 1j * num(RP['eps_ka_extrapolated_im']))[sec]
A = win['square']; gap = 0
for a0 in (2, 3, 4):
    m1 = (A[:, 0].real >= a0 - 1e-9) & (A[:, 0].real < a0 + 1 - 1e-9); m2 = (a2 >= a0 - 1e-9) & (a2 < a0 + 1 - 1e-9)
    gap = max(gap, abs(A[m1, 1].mean() - e2[m2].mean()))
rounds('Sec. 4.5: two codes, metallic square, means over 1 lambda, 2 <= a < 5', '0.007', gap, up=True)
diffs = {}; preds = {}
for key in sorted(set(zip(RP['set'], RP['r_re'], RP['r_im']))):
    s_, rr, ri = key; r_ = complex(float(rr), float(ri))
    m = (RP['set'] == s_) & (RP['r_re'] == rr) & (RP['r_im'] == ri)
    a_ = num(RP['a'])[m]; o = np.argsort(a_); a_ = a_[o]
    e_ = (num(RP['eps_ka_extrapolated_re']) + 1j * num(RP['eps_ka_extrapolated_im']))[m][o]
    wpar, wperp = {'square': (a_, a_), 'E_parallel_long': (2 * a_, a_), 'E_parallel_short': (a_, 2 * a_)}[s_]
    pr = ed.plate_deviation(wpar, wperp, 'metal' if r_ == 0 else 'resistive', None if r_ == 0 else r_) * k * a_
    last = a_ >= a_.max() - .95
    diffs[(s_, r_)] = abs(e_[last].mean() - pr[last].mean()); preds[(s_, r_)] = (e_[last].mean(), pr[last].mean())
c_, p_ = preds[('square', 0.5 + 0j)]
rounds('Sec. 4.5: resistive square R_e = Z0/2, last wavelength, Re', '0.016', c_.real)
rounds('Sec. 4.5: resistive square R_e = Z0/2, last wavelength, Im', '0.280', c_.imag)
rounds('Sec. 4.5: eq. (28) for the same, Re', '0.008', p_.real)
rounds('Sec. 4.5: eq. (28) for the same, Im', '0.273', p_.imag)
rd = [v for (s_, r_), v in diffs.items() if r_ != 0]
equal('Sec. 4.5: resistive cases', 8, len(rd))
rounds('Sec. 4.5: largest difference between mean and eq. (28)', '0.018', max(rd))
MC = read_csv('plates/resistive_plate_mesh_check.csv')
unc = 0
for i in range(len(MC['set'])):
    m = (RP['set'] == MC['set'][i]) & (RP['r_re'] == MC['r_re'][i]) & (RP['r_im'] == MC['r_im'][i]) & (RP['a'] == MC['a'][i])
    j_ = np.where(m)[0][0]
    unc = max(unc, abs(complex(float(MC['eps_ka_extrapolated_re'][i]), float(MC['eps_ka_extrapolated_im'][i])) - complex(float(RP['eps_ka_extrapolated_re'][j_]), float(RP['eps_ka_extrapolated_im'][j_]))))
holds('Sec. 4.5: change below 0.008 with 80 and 160 cells per wavelength', '< 0.008', '%.4f' % unc, unc < 0.008)
sqr = np.isin(MP['set'], ('square', 'rectangle_2to1'))
equal('Sec. 4.5: metallic plates solved with cells per wavelength', '24/48', '/'.join(sorted(set(MP['cells_per_wavelength'][sqr]), key=int)))
resm = (num(RP['r_re']) != 0) | (num(RP['r_im']) != 0)
equal('Sec. 4.5: resistive plates, coarse mesh (cells per wavelength; fine = 2x)', '40', '/'.join(sorted(set(RP['cells_per_wavelength_coarse'][resm]))))
equal('Sec. 4.5: mesh check, coarse mesh (cells per wavelength; fine = 2x)', '80', '/'.join(sorted(set(MC['cells_per_wavelength_coarse']))))
F2 = np.load(os.path.join(DATA, 'figures', 'figure2_current.npz'))
dB2 = 20 * np.log10(np.abs(F2['Jy']) / float(F2['J_PO'])); n2 = dB2.shape[0]; D2 = float(F2['cell'])
equal('Fig. 2: unknowns', 41184, int(F2['unknowns']))
holds('Fig. 2: stored current gives the stored forward ratio of the 3 lambda square', 'equal', '%.1e' % abs(complex(F2['ratio']) - [complex(float(MP['ratio_re'][i]), float(MP['ratio_im'][i])) for i in range(len(MP['set'])) if MP['set'][i] == 'square' and MP['wx'][i] == '3.0' and MP['cells_per_wavelength'][i] == '48'][0]),
      complex(F2['ratio']) == [complex(float(MP['ratio_re'][i]), float(MP['ratio_im'][i])) for i in range(len(MP['set'])) if MP['set'][i] == 'square' and MP['wx'][i] == '3.0' and MP['cells_per_wavelength'][i] == '48'][0])
rounds('Sec. 2.2: current rises at the edges parallel to E^i by up to (dB)', '15', max(dB2[0].max(), dB2[-1].max()))
equal('Sec. 2.2: distance of the first current row from the perpendicular edges', '1/48', '1/%d' % round(1 / D2))
xc2 = (np.arange(n2) + .5) * D2; im2 = int(np.argmin(abs(xc2 - 1.5)))
rounds('Sec. 2.2: decrease at lambda/48 from the perpendicular edges, middle (dB)', '-9', min(dB2[im2, 0], dB2[im2, -1]))
row = np.r_[dB2[:, 0], dB2[:, -1]]; xr = np.r_[xc2, xc2]
rounds('Sec. 2.2: lowest value at lambda/48 from the perpendicular edges (dB)', '-11', row.min())
holds('Sec. 2.2: this lowest value lies near the corner', 'near corner', 'x = %.3f lambda' % xr[row.argmin()], min(xr[row.argmin()], 3 - xr[row.argmin()]) < 0.1)
print('     Fig. 7 means over one wavelength (a0, computed Re, Im | eq. (28) Re, Im):')
for f_, (wpar_f, wperp_f) in (('square', (1, 1)), ('E_parallel_long', (2, 1)), ('E_perpendicular_long', (1, 2))):
    A = win[f_]
    for a0 in range(2, 8):
        m = (A[:, 0].real >= a0 - 1e-9) & (A[:, 0].real < a0 + 1 - 1e-9)
        if m.sum() == 8:
            pr = np.mean(ed.plate_deviation(wpar_f * A[m, 0].real, wperp_f * A[m, 0].real, 'metal') * k * A[m, 0].real)
            print('       metal %-22s %d  %+.3f %+.3f | %+.3f %+.3f' % (f_, a0, A[m, 1].mean().real, A[m, 1].mean().imag, pr.real, pr.imag))

n_pass = sum(R)
print('\n%d of %d checks PASS, %d FAIL  (%.1f s)' % (n_pass, len(R), len(R) - n_pass, time.time() - t_start))
sys.exit(0 if n_pass == len(R) else 1)
