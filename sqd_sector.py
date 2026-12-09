"""Exact sector-restricted statevector sampling of the LUCJ circuit.

The circuit conserves ``(N_up, N_dn)``, so its state lives entirely in one
sector of dimension ``C(n_orb, N_up) * C(n_orb, N_dn)``.  ffsim applies the
whole preparation (reference determinant -> UCJ -> orbital rotation) directly
to a vector of that shape, so nothing is truncated and every determinant the
sampler returns is drawn from the circuit distribution.

Contrast with :mod:`sqd_sampling`: the MPS path caps each bond at
``bond_dim``, and once the cap binds the samples come from the truncated
state.  This module has no such knob -- its cost is linear in the sector
dimension, so the binding constraint is memory instead of entanglement
(26.9 GiB at 24 orbitals / 10 holes, 270 GiB at 12 holes).

ffsim's compiled kernels are typed for ``complex128``; a ``complex64`` vector
is rejected, so single precision would need a hand-written Givens kernel.
"""
import numpy as np
from itertools import combinations
from math import comb

BYTES_PER_AMPLITUDE = 16          # complex128, the only dtype ffsim accepts
SAMPLING_BLOCK = 1 << 22          # amplitudes per pass while sampling


def sector_dimension(n_orb, n_up, n_dn):
    """Number of determinants in the ``(n_up, n_dn)`` sector."""
    return comb(n_orb, n_up) * comb(n_orb, n_dn)


def sector_bytes(n_orb, n_up, n_dn, itemsize=BYTES_PER_AMPLITUDE):
    """Memory of the statevector alone, in bytes."""
    return sector_dimension(n_orb, n_up, n_dn) * itemsize


def _orbital_masks(n_orb, n_particles):
    """n_orb-bit masks indexed by ffsim's FCI-string address.

    ffsim orders the determinants of a sector by the combinadic (colexic)
    rank of the occupied orbital list, ``rank = sum(C(orbital, i + 1))`` for
    orbitals sorted ascending.  The returned table inverts that: entry
    ``rank`` is the orbital bitmask ffsim stores there.
    """
    masks = np.zeros(comb(n_orb, n_particles), dtype=np.int64)
    for occupied in combinations(range(n_orb), n_particles):
        rank = sum(comb(orbital, index + 1)
                   for index, orbital in enumerate(occupied))
        mask = 0
        for orbital in occupied:
            mask |= 1 << orbital
        masks[rank] = mask
    return masks


_TABLE_CACHE = {}


def _dilated_table(n_orb, n_particles):
    """Occupancy masks with orbital ``p`` on determinant bit ``2p``.

    Cached: one table costs C(n_orb, n_particles) entries and every batch of
    a run needs the same two, so rebuilding it per batch would repeat the
    combinadic rank loop for nothing.
    """
    key = (n_orb, n_particles)
    if key not in _TABLE_CACHE:
        masks = _orbital_masks(n_orb, n_particles)
        dilated = np.zeros_like(masks)
        for orbital in range(n_orb):
            dilated |= ((masks >> orbital) & 1) << (2 * orbital)
        _TABLE_CACHE[key] = dilated
    return _TABLE_CACHE[key]


def _orbital_rotation_pair(coefficients):
    """ffsim expects one matrix, or an ``(alpha, beta)`` pair."""
    if isinstance(coefficients, (tuple, list)):
        return tuple(coefficients)
    array = np.asarray(coefficients)
    return tuple(array) if array.ndim == 3 else array


def sector_statevector(lucj_op, orbital_coefficients, n_orb, n_up, n_dn):
    """Exact circuit state in the ``(n_up, n_dn)`` sector.

    Mirrors the gate circuit of :func:`sqd_lucj.build_lucj_circuit`: the
    reference determinant, then the LUCJ operator, then the orbital rotation
    from the MO basis to the site basis.  The result is a flat complex128
    vector of length ``sector_dimension``, already normalised.
    """
    import ffsim

    reference = ffsim.slater_determinant(
        n_orb, (list(range(n_up)), list(range(n_dn))))
    # copy=False throughout: the statevector is 26.9 GiB at 24 orbitals / 10
    # holes, and each default copy would double the peak.  ``reference`` is
    # freshly allocated here, so nothing else aliases it.
    state = np.asarray(reference).reshape(-1)
    state = ffsim.apply_unitary(state, lucj_op, n_orb, (n_up, n_dn),
                                copy=False)
    state = ffsim.apply_orbital_rotation(
        state, _orbital_rotation_pair(orbital_coefficients),
        n_orb, (n_up, n_dn), copy=False)
    # Sampling slices the flat index; a 2-D return would slice rows instead.
    return np.asarray(state).reshape(-1)


def draw_determinants(state, shots, seed, n_orb, n_up, n_dn,
                      block=SAMPLING_BLOCK):
    """Draw ``shots`` determinants from ``|state|^2``, as determinant masks.

    The state is read in blocks so the sampler never allocates a second
    full-size array; at 24 orbitals / 10 holes that keeps the peak at the
    29 GB statevector instead of state plus probabilities plus cumulative
    sum.  The masks use the pipeline layout: bit ``2p`` is the alpha hole of
    orbital ``p`` and bit ``2p + 1`` the beta one, so they are interchangeable
    with the MPS path's ``counts_to_determinants`` output.
    """
    generator = np.random.default_rng(seed)
    alpha_masks = _dilated_table(n_orb, n_up)
    beta_masks = _dilated_table(n_orb, n_dn)
    n_beta = comb(n_orb, n_dn)

    def to_masks(index):
        return alpha_masks[index // n_beta] | (beta_masks[index % n_beta] << 1)

    if state.size <= block:
        probabilities = np.abs(state) ** 2
        probabilities /= probabilities.sum()
        np.cumsum(probabilities, out=probabilities)
        probabilities[-1] = 1.0
        index = np.searchsorted(probabilities, generator.random(shots),
                                side="right")
        return to_masks(index)

    # Too big for one pass: allocate the shots per block, then draw inside
    # each block from a local cumulative sum.  The block counts come from a
    # searchsorted rather than multinomial, whose probability vector can drift
    # past 1.0 in floating point and raise.
    masses = np.empty((state.size + block - 1) // block)
    for start in range(0, state.size, block):
        chunk = state[start:start + block]
        masses[start // block] = float((chunk.real ** 2
                                        + chunk.imag ** 2).sum())
    edges = np.cumsum(masses)
    edges /= edges[-1]
    block_of_shot = np.searchsorted(edges, generator.random(shots),
                                    side="left")
    per_block = np.bincount(block_of_shot, minlength=masses.size)
    drawn = []
    for number, count in enumerate(per_block):
        if count == 0:
            continue
        start = number * block
        chunk = state[start:start + block]
        local = np.abs(chunk) ** 2
        local /= local.sum()
        np.cumsum(local, out=local)
        local[-1] = 1.0
        offset = np.searchsorted(local, generator.random(count), side="right")
        drawn.append(to_masks(offset + start))
    if not drawn:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(drawn)
