"""Stage 5: ext-SQD subspace expansion (Barison et al., arXiv:2411.00468).

One pass: diagonalize the SQD space, drop configurations with |c_k| below
``coefficient_tolerance``, add the same-sector singles/doubles of the
survivors, and diagonalize again. The discarded tail carries little weight,
and the excitations replace it with determinants that matter.

Excitations use each configuration's own occupied and empty orbitals; the HF
reference of Eq. 6 in the paper loses accuracy on these recovered spaces.
"""
from itertools import combinations

import numpy as np

from model import spin_orbital_bit
from sqd_logging import log_value
from sqd_sampling import lowest_eigenpair, project_hamiltonian


def _occupied_and_virtual(determinant, n_orb, spin):
    """Occupied and empty orbitals of one spin in a determinant."""
    occupied, virtual = [], []
    for orbital in range(n_orb):
        if determinant & spin_orbital_bit(orbital, spin):
            occupied.append(orbital)
        else:
            virtual.append(orbital)
    return occupied, virtual


def _flip_occupation(determinant, modes):
    """Flip the occupation of the given (orbital, spin) modes."""
    for orbital, spin in modes:
        determinant ^= spin_orbital_bit(orbital, spin)
    return determinant


def _can_move(occupied, virtual, count):
    """True when ``count`` electrons can move from occupied to virtual."""
    return count <= len(occupied) and count <= len(virtual)


def _excited_from(determinant, occupied_a, virtual_a, occupied_b, virtual_b,
                  n_alpha, n_beta):
    """Yield the determinants with ``n_alpha``/``n_beta`` electrons moved."""
    for vacated_a in combinations(occupied_a, n_alpha):
        for vacated_b in combinations(occupied_b, n_beta):
            removed = ([(orbital, 0) for orbital in vacated_a]
                       + [(orbital, 1) for orbital in vacated_b])
            for filled_a in combinations(virtual_a, n_alpha):
                for filled_b in combinations(virtual_b, n_beta):
                    added = ([(orbital, 0) for orbital in filled_a]
                             + [(orbital, 1) for orbital in filled_b])
                    yield _flip_occupation(determinant, removed + added)


def excited_determinants(determinants, n_orb, max_order=2):
    """Same-sector excitations of each determinant, up to ``max_order``.

    ``max_order`` is split between the spins: order 1 gives (1,0) and (0,1),
    order 2 gives (2,0), (1,1) and (0,2). Electrons move from the
    configuration's own occupied orbitals to its empty ones, so (N_up, N_dn)
    is preserved. The count grows quickly with ``max_order``, so keep it
    small.
    """
    new_determinants = set()
    for determinant in np.asarray(determinants, dtype=np.int64):
        determinant = int(determinant)
        occupied_a, virtual_a = _occupied_and_virtual(determinant, n_orb, 0)
        occupied_b, virtual_b = _occupied_and_virtual(determinant, n_orb, 1)

        for order in range(1, max_order + 1):
            for n_alpha in range(order + 1):
                n_beta = order - n_alpha
                if not (_can_move(occupied_a, virtual_a, n_alpha)
                        and _can_move(occupied_b, virtual_b, n_beta)):
                    continue
                new_determinants.update(
                    _excited_from(determinant, occupied_a, virtual_a,
                                  occupied_b, virtual_b, n_alpha, n_beta))
    return new_determinants


def _seed_mask(amplitudes, coefficient_tolerance):
    """Configurations whose amplitude reaches the cut threshold.

    When the threshold exceeds every amplitude the largest one is kept, so
    the expansion never starts from an empty set.
    """
    selected = np.abs(amplitudes) >= coefficient_tolerance
    if not selected.any():
        selected = np.zeros_like(amplitudes, dtype=bool)
        selected[np.argmax(np.abs(amplitudes))] = True
    return selected


def expand_determinant_pool(model, determinants, *, coefficient_tolerance=1e-3,
                            max_excitation_order=2, verbose=True):
    """ext-SQD: one amplitude-pruned excitation expansion.

    Returns the extended space, its ground-state energy, the history of the
    two solves, and the eigenvector of the final space (for the
    configuration analysis).
    """
    if coefficient_tolerance <= 0:
        raise ValueError("coefficient_tolerance must be positive")
    pool = np.unique(np.asarray(determinants, dtype=np.int64))
    if len(pool) == 0:
        raise ValueError("ext-SQD received no initial determinants")

    energy, eigenvector = lowest_eigenpair(project_hamiltonian(model, pool))
    history = [{"iteration": 0, "dim": int(len(pool)),
                "energy": float(energy)}]
    if verbose:
        log_value("sampled space", f"dim={len(pool):,}, E={energy:.8f} eV")

    selected = _seed_mask(eigenvector, coefficient_tolerance)
    seeds = pool[selected]
    if verbose:
        weight = np.abs(eigenvector[selected]) ** 2
        log_value("seeds",
                  f"{len(seeds)} of {len(pool)} "
                  f"(|c| >= {coefficient_tolerance:g}), "
                  f"{100 * weight.sum():.1f}% of the weight")

    excited = excited_determinants(seeds, model.n_orb, max_excitation_order)
    expanded = np.union1d(
        seeds, np.fromiter(excited, dtype=np.int64, count=len(excited)))
    if verbose:
        log_value("expansion", f"{len(seeds):,} seeds, {len(excited):,} "
                               f"excitation candidates, {len(expanded):,} "
                               "unique determinants")
    if np.array_equal(expanded, pool):
        return pool, float(energy), history, eigenvector

    energy, eigenvector = lowest_eigenpair(project_hamiltonian(model, expanded))
    history.append({"iteration": 1, "dim": int(len(expanded)),
                    "energy": float(energy)})
    if verbose:
        log_value("extended space", f"dim={len(expanded):,}, E={energy:.8f} eV")
    return expanded, float(energy), history, eigenvector
