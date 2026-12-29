"""Generators of the problem sets of the article (Table 2).

The stored lists in data/ are authoritative.  These functions regenerate them from the
seeds; with numpy 2.5.4 and scipy 1.18.1 they give the stored parameters exactly
(other versions may change the scrambled Sobol points).  Widths in wavelengths,
z = R_e/Z0 (resistive) or Z/Z0 (impedance), angles in degrees.

    first_set()      6200 problems, transmitted direction (Section 4.1, Table 3)
    stratified(seed) 768 problems, 64 for each edge, polarization and geometry
                     (learning set: seed 20261228; earlier test set: 20261229)
    test_set()       768 new problems with three random angles in [45, 90] deg (seed 20261230)
    two_fold_set()   16000 problems with four random angles (seed 20261231), equation (27)
"""
from itertools import product
import numpy as np
from scipy.stats import qmc

STRATA = list(product(('metal', 'resistive', 'impedance'), 'EH', ('strip', 'slit')))


def _z(edge, b, h):
    return {'metal': 0j, 'resistive': .02 * 150 ** b, 'impedance': .03 * 1000 ** b}[edge] * np.exp(1j * np.pi * (h - .5))


def first_set(N=1000):
    """First set: 4 x N resistive, 2 x N impedance (E polarization, see DATA_CARD) and 200 metallic strips.
    |R_e/Z0| in [0.02, 3], |Z/Z0| in [0.03, 30], phase in [-90, 90] deg, w in [0.5, 20], log-uniform."""
    P = []
    for edge, geometry, pol in (('resistive', 'strip', 'E'), ('resistive', 'strip', 'H'),
                                ('resistive', 'slit', 'E'), ('resistive', 'slit', 'H')):
        for n, u in enumerate(qmc.Sobol(3, seed=100 + len(P)).random(1024)[:N]):
            P.append(dict(edge=edge, geometry=geometry, pol=pol, width=.5 * 40 ** u[2],
                          z=.02 * 150 ** u[0] * np.exp(1j * np.pi * (u[1] - .5))))
    for geometry, y in (('strip', 0), ('slit', 1)):
        for n, u in enumerate(qmc.Sobol(3, seed=200 + y).random(1024)[:N]):
            P.append(dict(edge='impedance', geometry=geometry, pol='E', width=.5 * 40 ** u[2],
                          z=.03 * 1000 ** u[0] * np.exp(1j * np.pi * (u[1] - .5))))
    for n in range(100):
        for pol in 'EH':
            P.append(dict(edge='metal', geometry='strip', pol=pol, width=.5 * 40 ** ((n + .37) / 100), z=0j))
    return P


def stratified(seed, N=64):
    """Learning set (seed 20261228) and earlier test set (seed 20261229); w in [1, 20].
    'check' marks the 40 problems that were also solved by the second method."""
    child = np.random.SeedSequence(seed).spawn(len(STRATA) + 1)
    pick = np.random.default_rng(child[-1])
    extra = set(pick.choice(len(STRATA), 4, replace=False))
    P = []
    for i, (edge, pol, geometry) in enumerate(STRATA):
        X = qmc.Sobol(3, scramble=True, seed=int(child[i].generate_state(1)[0])).random_base2(6)
        order = np.argsort(X[:, 2])
        a = {int(pick.choice(p)) for p in np.array_split(order, 3)}
        if i in extra:
            a.add(int(pick.choice(sorted(set(range(N)) - a))))
        for j, (b, h, v) in enumerate(X):
            P.append(dict(id=i * N + j, stratum=i, edge=edge, pol=pol, geometry=geometry, width=float(20 ** v),
                          z=_z(edge, b, h), check=j in a))
    return P


def test_set(seed=20261230, N=64):
    """Test set: new materials and widths, three random angles of incidence in [45, 90] deg per problem."""
    child = np.random.SeedSequence(seed).spawn(len(STRATA) + 1)
    r = np.random.default_rng(child[-1])
    P = []
    for i, (edge, pol, geometry) in enumerate(STRATA):
        X = qmc.Sobol(3, scramble=True, seed=int(child[i].generate_state(1)[0])).random_base2(6)
        for j, (b, h, v) in enumerate(X):
            P.append(dict(id=i * N + j, edge=edge, pol=pol, geometry=geometry, width=float(20 ** v), z=_z(edge, b, h),
                          phi0_deg=[float(x) for x in np.sort(r.uniform(45, 90, 3))]))
    return P


def two_fold_set(seed=20261231, parts=8, per_part=2000):
    """Problems of the test of equation (27).  In each part the first 1500 problems have a phase of
    R_e or Z in [-70, 70] deg (group 'phase_within_70'), the last 500 a phase of 70-90 deg ('phase_70_to_90').
    Every twelfth problem has the same edge, polarization and geometry; four random angles in [45, 90] deg."""
    G = [(m, p, g) for m in ('metal', 'resistive', 'impedance') for p in 'EH' for g in ('strip', 'slit')]
    P = []
    for part in range(parts):
        r = np.random.default_rng([seed, part])
        for i in range(per_part):
            edge, pol, geometry = G[i % 12]
            outer = i >= 1500
            v = r.uniform()
            f = (r.uniform(-70, 70) if not outer else r.choice([-1, 1]) * r.uniform(70, 90))
            b = {'metal': 0, 'resistive': .02 * 150 ** v, 'impedance': .03 * 1000 ** v}[edge]
            z = b * np.exp(1j * np.radians(f))
            w = 20 ** r.uniform()
            a = np.sort(r.uniform(45, 90, 4))
            P.append(dict(part=part, index=i, group='phase_70_to_90' if outer else 'phase_within_70', edge=edge, pol=pol,
                          geometry=geometry, width=float(w), z=complex(z), phi0_deg=[float(x) for x in a]))
    return P
