"""Draw Figs. 1-7 of the article from the stored data (numpy, scipy, matplotlib; about 15 s).

    python figures/make_figures.py [--out figures/output] [--only 1 4 7]

Writes Figure_N.pdf and Figure_N.png.  The layout follows the article in simplified form; Fig. 2(a) is a
matplotlib surface instead of the rendered surface of the article.  Fig. 4 uses the 0.1-deg grid of
data/figure4_far_field.csv, Figs. 5 and 6 recompute the errors and thresholds from data/.
"""
import argparse
import csv
import json
import logging
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Circle
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
DATA = os.path.join(ROOT, 'data')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'code', 'exact'))
import edge_displacement as ed
import wiener_hopf as wh

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
CM = 1 / 2.54
SINGLE, DOUBLE = 8.5 * CM, 15.0 * CM
BLUE, RED, GREY, DARK = '#0072b2', '#d55e00', '#a8a8a8', '#404040'
DASH = (0, (3, 2))
REFERENCE = dict(color=GREY, lw=2.2, ls='-', zorder=1, solid_capstyle='butt')
FIRST = dict(color=BLUE, lw=1.1, ls='-', zorder=3)
SECOND = dict(color=RED, lw=1.1, ls=DASH, zorder=4)
GUIDE = 0.6
DELTA = np.arange(-60, 61, 5)
matplotlib.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
                            'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8,
                            'ytick.labelsize': 8, 'axes.linewidth': .6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True,
                            'ytick.right': True, 'legend.frameon': False, 'pdf.fonttype': 42})


def rows(path):
    with open(os.path.join(DATA, path)) as fh:
        return list(csv.DictReader(fh))


def problems(path):
    out = []
    for r in rows(path):
        p = dict(edge=r['edge'], pol=r['polarization'], geometry=r['geometry'], width=float(r['width']), z=complex(float(r['z_re']), float(r['z_im'])))
        if 'phi0_1_deg' in r:
            p['phi0_deg'] = [float(r['phi0_%d_deg' % j]) for j in (1, 2, 3)]
        out.append(p)
    return out


def fk_errors(P, W, phi0):
    """Errors of the Fresnel-Kirchhoff integral, raw (0) and corrected (1)."""
    E = np.empty(W.shape + (2,))
    for i, p in enumerate(P):
        z = None if p['edge'] == 'metal' else p['z']
        for a in range(W.shape[1]):
            f = phi0[i][a] if np.ndim(phi0) == 2 else phi0[a]
            for v in (0, 1):
                F = ed.far_field(np.radians(f + DELTA), p['width'], np.radians(f), p['edge'], p['pol'], z, p['geometry'], 'FK', bool(v))
                E[i, a, :, v] = abs(F - W[i, a]) / abs(W[i, a, 12])
    return E


# ------------------------------------------------------------------ Figure 1
def figure1():
    Z = np.load(os.path.join(DATA, 'figures', 'figure1_near_field.npz'))
    x, y, U, w, f0 = Z['x'], Z['y'], Z['Hz'], float(Z['width']), np.radians(float(Z['phi0_deg']))
    fig = plt.figure(figsize=(DOUBLE, 7.2 * CM))
    A = fig.add_axes([0.005, 0.02, 0.43, 0.90]); B = fig.add_axes([0.525, 0.13, 0.385, 0.79]); cax = fig.add_axes([0.925, 0.13, 0.012, 0.79])
    A.set_xlim(-4.3, 4.3); A.set_ylim(-4.15, 3.75); A.set_aspect('equal'); A.axis('off')
    arrow = dict(arrowstyle='-|>', mutation_scale=7, lw=0.9, color='k')

    def incident(x0, y0, L=1.9, r0=0.25):
        u = np.array([np.cos(f0), np.sin(f0)])
        s_, e_ = np.array([x0, y0]) + u * (r0 + L), np.array([x0, y0]) + u * r0
        A.add_patch(FancyArrowPatch(s_, e_, **arrow))
        for dd_ in (-0.35, 0.35):
            n_ = np.array([-u[1], u[0]]) * dd_; m_ = s_ - u * 0.35
            A.plot([m_[0] - n_[0], m_[0] + n_[0]], [m_[1] - n_[1], m_[1] + n_[1]], color='k', lw=0.6)
        return s_
    yS, yT, a2 = 1.0, -2.35, 1.3
    for xa, xb in ((-4.0, -a2), (a2, 4.0)):
        A.plot([xa, xb], [yS, yS], color='k', lw=2.6, solid_capstyle='butt')
    s_ = incident(0, yS)
    A.add_patch(Arc((0, yS), 1.6, 1.6, theta1=0, theta2=np.degrees(f0), lw=0.7))
    A.text(0.95 * np.cos(f0 / 2), yS + 0.95 * np.sin(f0 / 2), r'$\varphi_0$', ha='left', va='bottom')
    A.plot([0, 1.05], [yS, yS], color='k', lw=0.5, ls=(0, (2, 1.5)))
    A.add_patch(Circle((s_[0] + 0.55, s_[1] + 0.05), 0.15, fill=False, lw=0.7)); A.plot(s_[0] + 0.55, s_[1] + 0.05, 'k.', ms=2.2)
    A.text(s_[0] + 0.8, s_[1] + 0.05, r'$E^i_z$ or $H^i_z$', fontsize=8, ha='left', va='center')
    for xe, lab, ha in ((-a2, r'$-w/2-d(\pi-\varphi_0)$', 'right'), (a2, r'$w/2+d(\varphi_0)$', 'left')):
        xs_ = xe + (0.42 if xe > 0 else -0.42)
        A.plot(xs_, yS, 'o', ms=4.2, mfc='white', mec=BLUE, mew=1.0, zorder=6)
        A.add_patch(FancyArrowPatch((xe, yS + 0.27), (xs_, yS + 0.27), arrowstyle='-|>', mutation_scale=6, lw=0.7, color=BLUE))
        A.text(xs_ + (0.12 if xe > 0 else 0.62), yS + 0.42, lab, fontsize=8, ha=ha, va='bottom', color=BLUE)
    A.annotate('', xy=(-a2, yS - 0.38), xytext=(a2, yS - 0.38), arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=6))
    A.plot([-a2, -a2], [yS - 0.1, yS - 0.5], color='k', lw=0.4); A.plot([a2, a2], [yS - 0.1, yS - 0.5], color='k', lw=0.4)
    A.text(0, yS - 0.48, r'$w$', ha='center', va='top')
    A.text(-4.25, yS - 0.25, 'slit', ha='left', va='top')
    A.text(-4.25, yS - 0.85, 'displaced edge of the\n' r'Kirchhoff integral, $d\in\mathbb{C}$', fontsize=8, ha='left', va='top', color=BLUE)
    A.plot([-a2, a2], [yT, yT], color='k', lw=2.6, solid_capstyle='butt')
    incident(0, yT, r0=0.42)
    A.add_patch(Arc((0, yT), 1.6, 1.6, theta1=0, theta2=np.degrees(f0), lw=0.7))
    A.text(0.95 * np.cos(f0 / 2), yT + 0.95 * np.sin(f0 / 2), r'$\varphi_0$', ha='left', va='bottom')
    A.text(-4.25, yT - 0.25, 'strip', ha='left', va='top')
    A.add_patch(FancyArrowPatch((0, yT), (2.4, yT), arrowstyle='-|>', mutation_scale=6, lw=0.6, color='0.35', zorder=0))
    A.text(2.45, yT, r'$x$', ha='left', va='center')
    A.add_patch(FancyArrowPatch((0, yT), (0, yT + 1.3), arrowstyle='-|>', mutation_scale=6, lw=0.6, color='0.35', zorder=0))
    A.text(0, yT + 1.35, r'$y$', ha='center', va='bottom')
    A.text(-4.3, 3.75, '(a)', ha='left', va='top')
    im = B.pcolormesh(x, y, np.abs(U), cmap='viridis', vmin=0, vmax=2.2, shading='nearest', rasterized=True)
    B.set_aspect('equal'); B.set_xlim(x.min(), x.max()); B.set_ylim(y.min(), y.max())
    for xa, xb in ((x.min(), -w / 2), (w / 2, x.max())):
        B.plot([xa, xb], [0, 0], color='k', lw=2.4, solid_capstyle='butt')
    r_ = np.linspace(0, 5.5, 2)
    B.plot(-np.cos(f0) * r_, -np.sin(f0) * r_, color='white', lw=0.8, ls=(0, (3, 2)))
    B.add_patch(FancyArrowPatch((np.cos(f0) * 1.55, np.sin(f0) * 1.55), (np.cos(f0) * 0.45, np.sin(f0) * 0.45), arrowstyle='-|>', mutation_scale=7, lw=0.9, color='white'))
    B.text(-2.2, -4.35, r'$\psi=\varphi_0$', fontsize=8, color='white', ha='left', va='bottom')
    B.set_xlabel(r'$x/\lambda$'); B.set_ylabel(r'$y/\lambda$'); B.set_xticks([-3, -1.5, 0, 1.5, 3]); B.set_yticks([-4, -3, -2, -1, 0, 1])
    B.set_title(r'(b) metal slit, $H_z$, $w=3\lambda$, $\varphi_0=60^\circ$', pad=3, loc='left')
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1, 1.5, 2]); cb.set_label(r'$|H_z|/|H^i|$', labelpad=2)
    return fig


# ------------------------------------------------------------------ Figure 2
def figure2():
    Z = np.load(os.path.join(DATA, 'figures', 'figure2_current.npz'))
    Jy, D, a = Z['Jy'], float(Z['cell']), float(Z['side'])
    n = Jy.shape[0]
    xc = (np.arange(n) + .5) * D; yn = np.arange(1, n) * D
    X, Y = np.meshgrid(xc, yn, indexing='ij')
    dB = 20 * np.log10(np.abs(Jy) / float(Z['J_PO']))
    fig = plt.figure(figsize=(DOUBLE, 7.0 * CM))
    ax = fig.add_axes([0.0, 0.02, 0.62, 0.86], projection='3d')
    norm = plt.Normalize(-15, 15)
    ax.plot_surface(X, Y, dB, facecolors=plt.cm.RdBu_r(norm(dB)), rstride=2, cstride=2, linewidth=0, antialiased=False, shade=False)
    ax.plot([0, a, a, 0, 0], [0, 0, a, a, 0], [0, 0, 0, 0, 0], color='#303030', lw=1.0)
    for i in (0, n - 1):
        ax.plot(np.full(n - 1, xc[i]), yn, dB[i], color=BLUE, lw=1.0)
    for j in (0, n - 2):
        ax.plot(xc, np.full(n, yn[j]), dB[:, j], color=RED, lw=1.0)
    ax.view_init(elev=32, azim=-128); ax.set_box_aspect((1, 1, 0.55))
    ax.set_xlabel(r'$x/\lambda$', labelpad=-6); ax.set_ylabel(r'$y/\lambda$', labelpad=-6); ax.set_zlabel('dB', labelpad=-6)
    ax.tick_params(pad=-3)
    fig.text(0.012, 0.965, r'(a) thin metal plate, $3\lambda\times3\lambda$, normal incidence, $\mathbf{E}^i\parallel y$', ha='left', va='top')
    cax = fig.add_axes([0.615, 0.22, 0.012, 0.56])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cax, ticks=[-15, -10, -5, 0, 5, 10, 15])
    cb.set_label(r'$|J_y/J_\mathrm{PO}|$ (dB)', labelpad=1)
    b2 = fig.add_axes([0.765, 0.17, 0.225, 0.66])
    iy = int(np.argmin(np.abs(yn - a / 2))); ix = int(np.argmin(np.abs(xc - a / 2)))
    b2.axhline(0, color='k', lw=GUIDE, ls=(0, (1.5, 1.5)), zorder=1)
    b2.plot(xc, dB[:, iy], **FIRST, label=r'$y=1.5\lambda$')
    b2.plot(yn, dB[ix, :], **SECOND, label=r'$x=1.5\lambda$')
    b2.set_xlim(0, a); b2.set_ylim(-13, 17); b2.set_xticks([0, 1, 2, 3]); b2.set_yticks([-10, 0, 10])
    b2.set_xlabel(r'$x/\lambda$ or $y/\lambda$'); b2.set_ylabel(r'$|J_y/J_\mathrm{PO}|$ (dB)', labelpad=0)
    b2.set_title('(b) centre lines', pad=3, loc='left'); b2.legend(loc='upper center', handlelength=1.8)
    return fig


# ------------------------------------------------------------------ Figure 3
def figure3():
    R = rows('figures/figure3_points.csv')
    edge = np.array([r['edge'] for r in R]); pol = np.array([r['polarization'] for r in R]); fd = np.array([int(r['phi0_deg']) for r in R])
    kd = np.array([complex(float(r['kd_re']), float(r['kd_im'])) for r in R])
    fig, AX = plt.subplots(2, 2, figsize=(SINGLE, 8.6 * CM))
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.10, top=0.87, wspace=0.30, hspace=0.06)
    th = np.linspace(0, 2 * np.pi, 721)
    for j, f0 in enumerate((90, 45)):
        f = np.radians(f0); Rb = 1 / (2 * np.sin(f) ** 2)
        angles = (90,) if f0 == 90 else (45, 135)
        metal = [ed.kd(f, 'metal', p) for p in 'EH']
        for i, e in enumerate(('resistive', 'impedance')):
            x = AX[i, j]
            x.axhline(0, color=DARK, lw=0.4, zorder=1); x.axvline(0, color=DARK, lw=0.4, zorder=1)
            x.plot(Rb * np.cos(th), Rb * np.sin(th), **REFERENCE)
            for p, colour, marker in (('E', BLUE, 'o'), ('H', RED, '^')):
                m = (edge == e) & (pol == p) & np.isin(fd, angles)
                x.plot(kd[m].real, kd[m].imag, marker, ms=1.3, mew=0, color=colour, alpha=0.6, zorder=3, rasterized=True)
            x.plot([v.real for v in metal], [v.imag for v in metal], 'D', color='k', ms=3.6, zorder=6)
            L = 1.18 * Rb; x.set_xlim(-L, L); x.set_ylim(-L, L); x.set_aspect('equal')
            tk = [-0.5, 0, 0.5] if f0 == 90 else [-1, 0, 1]; x.set_xticks(tk); x.set_yticks(tk)
            if i:
                x.set_xlabel(r'Re$\,(kd)$')
            else:
                x.set_xticklabels([]); x.set_title(r'$\varphi_0=%d^\circ$' % f0 + ('' if f0 == 90 else r' and $%d^\circ$' % (180 - f0)), pad=3)
    for i, name in enumerate(('resistive sheet', 'impedance screen')):
        AX[i, 0].set_ylabel(name + '\n' + r'Im$\,(kd)$')
    h_ = [Line2D([], [], **REFERENCE), Line2D([], [], ls='none', marker='D', ms=3.6, color='k'), Line2D([], [], ls='none', marker='o', ms=3, color=BLUE),
          Line2D([], [], ls='none', marker='^', ms=3, color=RED)]
    fig.legend(h_, [r'bound $1/(2\sin^2\varphi_0)$', 'metal', 'E polarization', 'H polarization'], ncol=2, loc='upper center', bbox_to_anchor=(0.57, 1.0),
               columnspacing=0.8, handletextpad=0.4, borderaxespad=0.15)
    return fig


# ------------------------------------------------------------------ Figure 4
def figure4():
    R = rows('figure4_far_field.csv')
    fig = plt.figure(figsize=(DOUBLE, 8.6 * CM))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 1], left=0.09, right=0.99, bottom=0.12, top=0.80, wspace=0.22, hspace=0.08)
    LP = problems('learning_set/problems.csv')
    for j, (name, pid, title) in enumerate((('metal_slit_E', 101, '(a) metal slit, E polarization'), ('resistive_slit_H', 477, '(b) resistive slit, H polarization'))):
        sel = [r for r in R if r['example'] == name]
        dd = np.array([float(r['delta_deg']) for r in sel]); W = np.array([complex(float(r['W_re']), float(r['W_im'])) for r in sel])
        p = LP[pid]; z = None if p['edge'] == 'metal' else p['z']
        psi = np.radians(60 + dd)
        Fk = ed.far_field(psi, p['width'], np.radians(60), p['edge'], p['pol'], z, 'slit', 'FK', False)
        Fd = ed.far_field(psi, p['width'], np.radians(60), p['edge'], p['pol'], z, 'slit', 'FK', True)
        A0 = abs(W[dd == 0][0])

        def db(v):
            return 20 * np.log10(np.maximum(np.abs(v) / A0, 1e-6))
        a1 = fig.add_subplot(gs[0, j]); a2 = fig.add_subplot(gs[1, j], sharex=a1)
        a1.plot(dd, db(W), **REFERENCE, label='exact (Wiener–Hopf)')
        a1.plot(dd, db(Fd), **FIRST, label='corrected FK')
        a1.plot(dd, db(Fk), **SECOND, label='Kirchhoff (FK)')
        a1.set_ylim(-40, 3); a1.set_xlim(-60, 60); plt.setp(a1.get_xticklabels(), visible=False)
        sub = r'$w=%.2f\lambda$, $\varphi_0=60^\circ$' % p['width'] + ('' if z is None else r', $R_e/Z_0=%.2f%+.2fj$' % (z.real, z.imag))
        a1.set_title(title + '\n' + sub, pad=3, loc='left')
        a2.plot(dd, 100 * abs(Fd - W) / A0, color=BLUE, lw=1.1, label='corrected FK − exact')
        a2.plot(dd, 100 * abs(Fk - W) / A0, color=RED, ls=DASH, lw=1.1, label='FK − exact')
        a2.axhline(5, color='k', lw=GUIDE, ls=(0, (2, 2)), zorder=1)
        a2.set_ylim(0, 6.5); a2.set_yticks([0, 2.5, 5]); a2.set_xticks([-60, -30, 0, 30, 60])
        a2.set_xlabel(r'deviation $\delta=\psi-\varphi_0$ (deg)')
        if j == 0:
            a1.set_ylabel(r'$|F/F_\mathrm{ex}(\varphi_0)|$ (dB)'); a2.set_ylabel('error (%)')
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc='upper center', bbox_to_anchor=(0.53, 1.0), columnspacing=1.6, borderaxespad=0.2)
    return fig


# ------------------------------------------------------------------ Figure 5
def figure5():
    TP = problems('test_set/problems.csv')
    z = np.load(os.path.join(DATA, 'test_set', 'far_field.npz'))
    E = fk_errors(TP, z['W'], z['phi0_deg'])
    psi = z['phi0_deg'][:, :, None] + DELTA
    T = json.load(open(os.path.join(DATA, 'thresholds', 'learned_thresholds.json')))
    w = np.array([p['width'] for p in TP]); J = np.abs(DELTA) <= 30
    edges_w = np.geomspace(1, 20, 15); b_ = np.digitize(w, edges_w) - 1
    levels = [0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0001]
    cmap = ListedColormap(['#ffffff', '#e6e6e6', '#c8c8c8', '#a0a0a0', '#707070', '#404040']); norm = BoundaryNorm(levels, cmap.N)
    fig = plt.figure(figsize=(DOUBLE, 7.0 * CM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.045], left=0.075, right=0.915, bottom=0.17, top=0.88, wspace=0.14)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]; cax = fig.add_subplot(gs[0, 2])
    for s, (x, key, title, sty) in enumerate(zip(ax, ('Kirchhoff', 'corrected'), ('(a) Kirchhoff (FK)', '(b) corrected FK'), (SECOND, FIRST))):
        fail = ((E[..., s] > .05) & (psi >= 10)).any(1)
        Pm = np.full((14, 25), np.nan)
        for b in range(14):
            if (b_ == b).any():
                ok = (psi[b_ == b] >= 10).any(1); n = ok.sum(0)     # problems with at least one angle of incidence with psi >= 10 deg
                Pm[b] = np.where(n > 0, (fail[b_ == b] & ok).sum(0) / np.maximum(n, 1), np.nan)
        x.pcolormesh(edges_w, np.r_[DELTA - 2.5, DELTA[-1] + 2.5], Pm.T, cmap=cmap, norm=norm, shading='flat', rasterized=True, zorder=0)
        t = np.array(T[key])
        x.plot(np.repeat(t, 2), np.repeat(np.r_[DELTA - 2.5, DELTA[-1] + 2.5], 2)[1:-1], color=sty['color'], lw=1.1, ls=sty['ls'], zorder=4)
        for d0 in (-30, 30):
            x.axhline(d0, color='k', lw=GUIDE, ls=(0, (2, 2)), zorder=3)
        cov = 100 * (w[:, None] >= t[None, J]).mean()
        x.set_xscale('log'); x.set_xlim(1, 20); x.set_ylim(-62.5, 62.5); x.set_xticks([1, 2, 5, 10, 20]); x.set_xticklabels(['1', '2', '5', '10', '20'])
        x.minorticks_off(); x.set_yticks([-60, -30, 0, 30, 60]); x.set_xlabel(r'width $w/\lambda$')
        x.set_title(title + r', coverage in $\pm30^\circ$: %.1f%%' % cov, pad=3, loc='left')
    ax[0].set_ylabel(r'deviation $\delta$ (deg)'); plt.setp(ax[1].get_yticklabels(), visible=False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=levels[:-1] + [1.0])
    cb.ax.set_yticklabels(['0', '2', '5', '10', '25', '50', '100']); cb.set_label('failure rate (%)', labelpad=2)
    return fig


# ------------------------------------------------------------------ Figure 6
def safe(X, width):
    t = []
    for i in range(X.shape[1]):
        j = np.where(X[:, i] > .05)[0]
        t.append(np.nan if len(j) and j[-1] == len(width) - 1 else float(width[j[-1] + 1]) if len(j) else 1.)
    return np.ceil(np.array(t) * 10 - 1e-9) / 10


def figure6():
    M = np.load(os.path.join(DATA, 'metal_scan', 'metal_scan_summary.npz'))
    T = json.load(open(os.path.join(DATA, 'thresholds', 'learned_thresholds.json')))
    up = lambda v: np.ceil(np.array(v) * 10 - 1e-9) / 10
    metal = [safe(M['max_error_45_90'][:, :, :, s, 0].max(0), M['width']) for s in (0, 1)]
    alle = [up(T['Kirchhoff']), up(T['corrected'])]
    fig = plt.figure(figsize=(DOUBLE, 7.0 * CM))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.99, bottom=0.17, top=0.81, wspace=0.07)
    ax = [fig.add_subplot(gs[0, i]) for i in range(2)]; ax[1].sharey(ax[0])
    for x, (raw, cor), title in zip(ax, (metal, alle), (r'(a) metal, $45^\circ\leq\varphi_0\leq90^\circ$', r'(b) all edges, $45^\circ\leq\varphi_0\leq90^\circ$')):
        x.axvspan(-30, 30, color='#ececec', zorder=0, lw=0)
        x.step(DELTA, raw, where='mid', **SECOND, label='Kirchhoff (FK)'); x.step(DELTA, cor, where='mid', **FIRST, label='corrected FK')
        x.plot(DELTA, raw, 's', color=RED, ms=2.6, mfc='white', mew=0.6, zorder=5); x.plot(DELTA, cor, 'o', color=BLUE, ms=2.6, zorder=6)
        for v, colour in ((np.nanmax(raw[np.abs(DELTA) <= 30]), RED), (np.nanmax(cor[np.abs(DELTA) <= 30]), BLUE)):
            x.hlines([v], -30, 30, color=colour, lw=GUIDE, ls=':', zorder=2); x.text(15, v + 0.3, r'%.1f$\lambda$' % v, ha='center', va='bottom', fontsize=8, color=colour)
        x.set_xlim(-62.5, 62.5); x.set_xticks([-60, -30, 0, 30, 60]); x.set_ylim(0, 15.2); x.set_yticks([0, 5, 10, 15])
        x.set_xlabel(r'deviation $\delta=\psi-\varphi_0$ (deg)'); x.set_title(title, pad=3, loc='left')
    ax[0].set_ylabel(r'threshold width $w^{*}/\lambda$'); plt.setp(ax[1].get_yticklabels(), visible=False)
    h = [Line2D([], [], **SECOND, marker='s', ms=2.6, mfc='white', mew=0.6), Line2D([], [], **FIRST, marker='o', ms=2.6)]
    fig.legend(h, ['Kirchhoff (FK)', 'corrected FK'], ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.0), columnspacing=2.0, borderaxespad=0.2)
    return fig


# ------------------------------------------------------------------ Figure 7
def figure7():
    k = 2 * np.pi
    runs = {}
    for r in rows('plates/metal_plate_runs.csv'):
        if r['set'] in ('square', 'rectangle_2to1'):
            runs.setdefault((r['set'], float(r['wx']), float(r['wy'])), {})[int(r['cells_per_wavelength'])] = complex(float(r['ratio_re']), float(r['ratio_im']))
    fam = {'square': [], 'long': [], 'short': []}
    for (s_, wx, wy), g in runs.items():
        if 24 in g and 48 in g:
            a = min(wx, wy); e = (2 * g[48] - g[24] - 1) * k * a
            fam['square' if wx == wy else ('long' if wy > wx else 'short')].append((a, e))
    fam = {q: np.array(sorted(v, key=lambda t: t[0].real)) for q, v in fam.items()}
    SI = {int(r['width_times_24']): {'E': complex(float(r['eps_E_re']), float(r['eps_E_im'])), 'H': complex(float(r['eps_H_re']), float(r['eps_H_im']))}
          for r in rows('plates/strip_2d_fine.csv')}

    def strips(top, f):
        i = np.arange(48, top + 1)
        return i / 24, np.array([f(q) for q in i]) * k * i / 24
    RP = [r for r in rows('plates/resistive_plate_runs.csv') if r['set'] == 'square' and r['r_re'] == '0.5' and r['r_im'] == '0.0']
    ar = np.array([float(r['a']) for r in RP]); er = np.array([complex(float(r['eps_ka_extrapolated_re']), float(r['eps_ka_extrapolated_im'])) for r in RP])
    o = np.argsort(ar); ar, er = ar[o], er[o]
    x4 = np.arange(2, 4.91, .04)
    F1 = lambda pol, x: wh.far_field(dict(edge='resistive', pol=pol, geometry='strip', width=float(x), z=0.5), [90.], [0.])[0, 0] / x - 1
    y4 = np.array([F1('E', x) + F1('H', x) for x in x4]) * k * x4
    pred = lambda edge, a, wpar, wperp: ed.plate_deviation(wpar, wperp, edge, None if edge == 'metal' else 0.5) * k * a
    P = [('(a) metal square', fam['square'], strips(192, lambda i: SI[i]['E'] + SI[i]['H']), lambda a: pred('metal', a, a, a)),
         (r'(b) metal 2:1, $\mathbf{E}^i\parallel 2a$', fam['long'], strips(120, lambda i: SI[i]['E'] + SI[2 * i]['H']), lambda a: pred('metal', a, 2 * a, a)),
         (r'(c) metal 2:1, $\mathbf{E}^i\perp 2a$', fam['short'], strips(120, lambda i: SI[2 * i]['E'] + SI[i]['H']), lambda a: pred('metal', a, a, 2 * a)),
         ('(d) resistive square', np.c_[ar, er], (x4, y4), lambda a: pred('resistive', a, a, a))]
    fig, ax = plt.subplots(2, 4, figsize=(DOUBLE, 7.6 * CM), sharex='col', sharey='row')
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.125, top=0.83, wspace=0.09, hspace=0.10)
    for j, (title, A3, (ai, ei), f) in enumerate(P):
        a = A3[:, 0].real; e3 = A3[:, 1]
        npw = 10 if j == 3 else 8
        win = [(a[m].mean(), e3[m].mean()) for a0 in range(2, 8) for m in [(a >= a0 - 1e-9) & (a < a0 + 1 - 1e-9)] if m.sum() == npw]
        g = np.linspace(a.min(), a.max(), 60)
        for i, q in enumerate((np.imag, np.real)):
            x = ax[i, j]
            x.plot(g, q(f(g)), color=GREY, lw=2.2, zorder=1, label='displaced edges')
            x.plot(ai, q(ei), **SECOND, label='sum of 2D strips')
            x.plot(a, q(e3), 'o', color=BLUE, ms=2.4, mew=.6, mfc='none', zorder=5, label='3D MoM')
            x.plot([w_[0] for w_ in win], [q(w_[1]) for w_ in win], 'D', color='k', ms=3.2, zorder=6, label=r'mean over $1\lambda$')
            x.set_ylim(*((-1.25, 1.25) if i == 0 else (-1, 1))); x.set_yticks((-1, 0, 1) if i == 0 else (-.5, 0, .5)); x.set_xlim(a.min() - .15, a.max() + .15)
            if i == 0:
                x.set_title(title, pad=3)
            else:
                x.set_xlabel(r'$a/\lambda$'); x.set_xticks((2, 4, 6, 8) if j == 0 else (2, 3, 4, 5))
    ax[0, 0].set_ylabel(r'Im$\,(\varepsilon ka)$'); ax[1, 0].set_ylabel(r'Re$\,(\varepsilon ka)$')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc='upper center', bbox_to_anchor=(.53, 1.), columnspacing=1.2, handlelength=2.2, borderaxespad=.2)
    return fig


# ------------------------------------------------------------------ overview.png (not in the article)
def overview():
    """The question and the answer of the article in one picture."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(18 * CM, 7.6 * CM)); fig.subplots_adjust(left=.075, right=.985, bottom=.16, top=.80, wspace=.24)
    p = problems('learning_set/problems.csv')[477]; sel = [r for r in rows('figure4_far_field.csv') if r['example'] == 'resistive_slit_H']
    dd = np.array([float(r['delta_deg']) for r in sel]); W = np.array([complex(float(r['W_re']), float(r['W_im'])) for r in sel]); A0 = abs(W[dd == 0][0])
    q = (np.radians(60 + dd), p['width'], np.radians(60), p['edge'], p['pol'], p['z'], 'slit', 'FK')
    for v, st, lab in ((ed.far_field(*q, True), FIRST, 'displaced ends'), (ed.far_field(*q, False), SECOND, 'Kirchhoff')):
        a.plot(dd, 100 * abs(v - W) / A0, **{**st, 'lw': 1.6}, label=lab)
    a.axhline(5, color='k', lw=GUIDE, ls=(0, (2, 2))); a.text(-58, 5.12, '5%', fontsize=8)
    a.set_xlim(-60, 60); a.set_ylim(0, 6.5); a.set_xticks(range(-60, 61, 30)); a.set_xlabel(r'deviation $\delta$ from the transmitted direction (deg)'); a.set_ylabel('error of the far field (%)')
    a.set_title(r'One resistive slit, $w=3.65\lambda$, H polarization', fontsize=9)
    R = [r for r in rows('forward_set.csv') if float(r['width']) >= 1]; E = np.empty((len(R), 2))
    for i, r in enumerate(R):
        w = complex(float(r['W_wh_re']), float(r['W_wh_im'])); f = np.radians(float(r['phi0_deg'])); z = None if r['edge'] == 'metal' else complex(float(r['z_re']), float(r['z_im']))
        for v in (0, 1):
            E[i, v] = 100 * abs(np.ravel(ed.far_field(np.array([f]), float(r['width']), f, r['edge'], r['polarization'], z, r['geometry'], 'FK', bool(v)))[0] / w - 1)
    y = 100 * np.arange(1, len(R) + 1) / len(R); m = np.median(E, axis=0)
    b.plot(np.sort(E[:, 1]), y, **{**FIRST, 'lw': 1.6}); b.plot(np.sort(E[:, 0]), y, **{**SECOND, 'lw': 1.6}); b.set_xscale('log'); b.set_xlim(1e-3, 100); b.set_ylim(0, 100)
    b.plot([1e-3, m[0]], [50, 50], color='k', lw=GUIDE, ls=(0, (2, 2)))
    b.text(m[1] * .8, 53, 'median %.2f%%' % m[1], ha='right', color=BLUE); b.text(m[0] * 1.35, 44, 'median %.2f%%' % m[0], color=RED)
    b.set_xlabel('error in the transmitted direction (%)'); b.set_ylabel('share of the cases (%)'); b.set_title('%d slits and strips, five angles of incidence' % (len(R) // 5), fontsize=9)
    h, l = a.get_legend_handles_labels(); fig.legend(h, l, ncol=2, loc='upper center', bbox_to_anchor=(.53, 1.), borderaxespad=.3)
    print('overview: medians %.2f and %.2f %%, %d cases' % (m[0], m[1], len(R)))
    fig.savefig(os.path.join(ROOT, 'overview.png'), dpi=200); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', default=os.path.join(HERE, 'output'))
    p.add_argument('--only', type=int, nargs='*', default=list(range(1, 8)))
    p.add_argument('--overview', action='store_true', help='draw only overview.png')
    r = p.parse_args()
    if r.overview:
        overview(); sys.exit()
    os.makedirs(r.out, exist_ok=True)
    for n in r.only:
        fig = globals()['figure%d' % n]()
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(r.out, 'Figure_%d.%s' % (n, ext)), dpi=300)
        plt.close(fig)
        print('Figure_%d written' % n)
