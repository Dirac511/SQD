"""1x2 bilayer La3Ni2O7 p-d model: 24 spatial orbitals (48 spin).

Open-boundary two-site chain along y, two layers.  Each Ni keeps the four
in-plane O of the 1x1 cell (left/right p_x, down/up p_y); the p_y on the
bond between the two Ni is shared.  A 2x2-like PBC cell is not used here.

Orbital indices (0-based):
  0..7     Ni(l, j), l=0 lower / 1 upper, j=0,1;
           orbital 2*n = d_x2-y2, 2*n+1 = d_z2, n = l*2 + j
  8..11    lower p_x: 8 + j*2 + side (side 0 left, 1 right)
  12..14   lower p_y: 12 + bond, bond 0 below j=0, 1 between, 2 above j=1
  15..18   upper p_x: 15 + j*2 + side
  19..21   upper p_y: 19 + bond
  22..23   apical O p_z at site j: 22 + j

The Ni-O phase follows the 1x1 model locally:
  d_x2-y2: left +1, right -1, down -1, up +1
  d_z2   : left -1, right +1, down -1, up +1
The shared p_y between the two sites therefore takes +tpdx from the lower
Ni and -tpdx from the upper Ni, matching the local d-wave pattern.
"""
import math
from itertools import combinations

################################################################
tpdx = 1.58
tpdz = 1.58 / math.sqrt(3)
tpd_z = 1.66
tpp = 0.562
tpp_z = 0.487
A = 6.0
B = 0.15
C = 0.58
up = 4.0
eps_dx2 = 0.0
eps_d = 0.095
eps_p = 2.90
eps_p_z = 3.24

DD_RACAH = (A + 4.0 * B + 3.0 * C, A - 4.0 * B + C, 4.0 * B + C)

N_SITES = 2
N_LAYERS = 2
N_NI = N_SITES * N_LAYERS          # 4
N_ORB = 24
N_MODES = 2 * N_ORB                # 48

NICKEL_PAIRS = tuple((2 * n, 2 * n + 1) for n in range(N_NI))


def ni_index(layer, j):
    return layer * N_SITES + j


def px_index(layer, j, side):
    base = 8 if layer == 0 else 15
    return base + j * 2 + side


def py_index(layer, bond):
    base = 12 if layer == 0 else 19
    return base + bond


def ap_index(j):
    return 22 + j


def mode(orb, spin):
    return 2 * orb + spin


def add_h_function(terms, modes, f):
    from math import comb
    n = len(modes)
    c = [sum((-1) ** (k - j) * comb(k, j) * f[j] for j in range(k + 1))
         for k in range(n + 1)]
    for k in range(n + 1):
        if abs(c[k]) < 1e-12:
            continue
        if k == 0:
            terms[""] = terms.get("", 0.0) + c[0]
            continue
        for subset in combinations(modes, k):
            key = " ".join(f"+_{m} -_{m}" for m in subset)
            terms[key] = terms.get(key, 0.0) + c[k]
    return terms


def cut_interaction_above_d8(terms, modes, G):
    return add_h_function(terms, modes, [0.0, 0.0, 0.0, -G, -2.0 * G])


def build_hamiltonian(u_p=up,
                      tpdx=tpdx, tpdz=tpdz, tpd_z=tpd_z, tpp=tpp, tpp_z=tpp_z,
                      eps_dx2=eps_dx2, eps_d=eps_d, eps_p=eps_p, eps_p_z=eps_p_z,
                      reference_zero=None,
                      d_level: bool = True, d8_only: bool = True,
                      return_terms: bool = False):
    """Build the 1x2 Hamiltonian in hole language (see the module docstring)."""
    terms = {}

    def add(key, val):
        terms[key] = terms.get(key, 0.0) + val

    def hop(o1, o2, t):
        for s in (0, 1):
            add(f"+_{mode(o2, s)} -_{mode(o1, s)}", t)
            add(f"+_{mode(o1, s)} -_{mode(o2, s)}", t)

    def onsite(o, eps):
        for s in (0, 1):
            add(f"+_{mode(o, s)} -_{mode(o, s)}", eps)

    for layer in range(N_LAYERS):
        for j in range(N_SITES):
            n = ni_index(layer, j)
            d_x2, d_z2 = 2 * n, 2 * n + 1
            left = px_index(layer, j, 0)
            right = px_index(layer, j, 1)
            down = py_index(layer, j)
            up_o = py_index(layer, j + 1)

            hop(d_x2, left, tpdx * (+1.0))
            hop(d_x2, right, tpdx * (-1.0))
            hop(d_x2, down, tpdx * (-1.0))
            hop(d_x2, up_o, tpdx * (+1.0))

            hop(d_z2, left, tpdz * (-1.0))
            hop(d_z2, right, tpdz * (+1.0))
            hop(d_z2, down, tpdz * (-1.0))
            hop(d_z2, up_o, tpdz * (+1.0))

    for j in range(N_SITES):
        ap = ap_index(j)
        hop(2 * ni_index(0, j) + 1, ap, tpd_z)
        hop(2 * ni_index(1, j) + 1, ap, -tpd_z)

    # In-plane O p-p: left/right p_x to the down/up p_y corners.
    for layer in range(N_LAYERS):
        for j in range(N_SITES):
            left = px_index(layer, j, 0)
            right = px_index(layer, j, 1)
            down = py_index(layer, j)
            up_o = py_index(layer, j + 1)
            hop(left, down, +tpp)
            hop(left, up_o, -tpp)
            hop(right, down, -tpp)
            hop(right, up_o, +tpp)

    for j in range(N_SITES):
        ap = ap_index(j)
        for layer in range(N_LAYERS):
            sign = 1.0 if layer == 0 else -1.0
            hop(ap, px_index(layer, j, 0), +tpp_z * sign)
            hop(ap, px_index(layer, j, 1), -tpp_z * sign)
            hop(ap, py_index(layer, j), +tpp_z * sign)
            hop(ap, py_index(layer, j + 1), -tpp_z * sign)

    for n in range(N_NI):
        onsite(2 * n, eps_dx2)
        onsite(2 * n + 1, eps_d)
    for layer in range(N_LAYERS):
        for j in range(N_SITES):
            onsite(px_index(layer, j, 0), eps_p)
            onsite(px_index(layer, j, 1), eps_p)
        for bond in range(N_SITES + 1):
            onsite(py_index(layer, bond), eps_p)
    for j in range(N_SITES):
        onsite(ap_index(j), eps_p_z)

    U_ni, U_prime, J_H = DD_RACAH

    for o in range(N_ORB):
        u = U_ni if o < 2 * N_NI else u_p
        add(f"+_{mode(o, 0)} -_{mode(o, 0)} "
            f"+_{mode(o, 1)} -_{mode(o, 1)}", u)

    for n in range(N_NI):
        a, b = 2 * n, 2 * n + 1
        modes = [mode(a, 0), mode(a, 1), mode(b, 0), mode(b, 1)]
        local = {}

        def add_local(key, val, local=local):
            local[key] = local.get(key, 0.0) + val

        for s1 in (0, 1):
            for s2 in (0, 1):
                u = (U_prime - J_H) if s1 == s2 else U_prime
                add_local(f"+_{mode(a, s1)} -_{mode(a, s1)} "
                          f"+_{mode(b, s2)} -_{mode(b, s2)}", u)

        add_local(f"+_{mode(a, 0)} -_{mode(a, 1)} "
                  f"+_{mode(b, 1)} -_{mode(b, 0)}", -J_H)
        add_local(f"+_{mode(a, 1)} -_{mode(a, 0)} "
                  f"+_{mode(b, 0)} -_{mode(b, 1)}", -J_H)
        add_local(f"+_{mode(a, 0)} +_{mode(a, 1)} "
                  f"-_{mode(b, 1)} -_{mode(b, 0)}", J_H)
        add_local(f"+_{mode(b, 0)} +_{mode(b, 1)} "
                  f"-_{mode(a, 1)} -_{mode(a, 0)}", J_H)

        for key, val in local.items():
            add(key, val)

        if d8_only:
            G = U_ni + 2.0 * U_prime - J_H
            cut_interaction_above_d8(terms, modes, G)

        if d_level:
            add_h_function(terms, modes,
                           [abs(h - 2) * 1.5 * A for h in range(5)])

    if reference_zero is not None:
        terms[""] = terms.get("", 0.0) - reference_zero

    if return_terms:
        return terms

    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.operators import FermionicOp

    ferm_op = FermionicOp(terms, num_spin_orbitals=N_MODES).normal_order()
    qubit_op = JordanWignerMapper().map(ferm_op)
    return ferm_op, qubit_op
