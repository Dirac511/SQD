"""Configuration recovery: turn sampled bitstrings into a determinant space.

Following the self-consistent recovery of Robledo-Moreno et al.
(arXiv:2405.05068), each bad shot is repaired probabilistically: the electrons
missing from or excess in a spin move to or from the orbitals that disagree
most with the current occupation estimate. The estimate is recomputed from the
diagonalized subspace and the repair repeated.

A determinant is an int bitmask: bit ``2i`` alpha orbital ``i``, bit ``2i+1``
beta orbital ``i`` (see ``model.spin_orbital_bit``).
"""
import numpy as np

from model import popcount, sector_mask


def _as_masks(determinants):
    """Determinant bitmasks as int64 (bit 47 is the highest the model uses)."""
    return np.asarray(determinants, dtype=np.int64)


def _spin_masks(n_orb, spin):
    """Bitmask of every orbital of one spin, in orbital order."""
    positions = 2 * np.arange(n_orb, dtype=np.int64) + spin
    return np.left_shift(1, positions)


def configurations_in_sector(determinants, n_orb, n_up, n_dn):
    """Boolean array: which samples already have (n_up, n_dn)."""
    masks = _as_masks(determinants)
    return ((popcount(masks & sector_mask(n_orb, 0)) == n_up)
            & (popcount(masks & sector_mask(n_orb, 1)) == n_dn))


def occupation_from_state(basis, eigenvector, n_orb):
    """1-RDM diagonal: the probability that each spin-orbital is occupied.

    Mode ``2p`` is alpha orbital ``p`` and ``2p+1`` beta, matching the
    determinant bitmask, so entry ``m`` is ``sum_x |c_x|^2 * x_m`` over the
    basis. These occupations bias the next repair round.
    """
    basis = _as_masks(basis)
    weights = np.abs(np.asarray(eigenvector)) ** 2
    occupation = np.empty(2 * n_orb)
    for mode in range(2 * n_orb):
        occupation[mode] = weights[((basis >> mode) & 1).astype(bool)].sum()
    return occupation


def defect_counts(determinants, n_orb, n_up, n_dn):
    """Number of determinants per spin defect ``(N_up - n_up, N_dn - n_dn)``."""
    masks = _as_masks(determinants)
    occupied_up = popcount(masks & sector_mask(n_orb, 0))
    occupied_dn = popcount(masks & sector_mask(n_orb, 1))
    counts = {}
    for up, dn in zip(occupied_up, occupied_dn):
        defect = (int(up) - n_up, int(dn) - n_dn)
        counts[defect] = counts.get(defect, 0) + 1
    return counts


# --------------------------------------------------------------------------
# Probabilistic repair
# --------------------------------------------------------------------------

def _draw_sites(candidates, weights, count, rng):
    """Draw ``count`` distinct candidates, weighted by ``weights``.

    Weights are clipped at zero: ``1 - n_p`` can overshoot by a rounding
    error when an occupation is numerically above 1. A vanishing total, or
    fewer non-zero weights than draws, falls back to a uniform draw, so a
    repair is always possible.
    """
    weights = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if weights.sum() <= 0 or np.count_nonzero(weights) < count:
        weights = np.ones(len(candidates))
    probabilities = weights / weights.sum()
    chosen = rng.choice(len(candidates), size=count, replace=False,
                        p=probabilities)
    return [candidates[index] for index in chosen]


def _repair_spin(determinant, n_orb, spin, target, occupation, rng):
    """Add or remove holes of one spin until it holds ``target`` of them.

    Too few holes: fill empty orbitals with weight ``n_p``, because a missing
    hole most likely belongs to an orbital the state occupies. Too many:
    empty occupied orbitals with weight ``1 - n_p``, because a spurious hole
    most likely sits on an orbital the state leaves empty. The draw is
    without replacement, so the spin count is exact afterwards.
    """
    masks = _spin_masks(n_orb, spin)
    occupied = [orbital for orbital in range(n_orb)
                if determinant & int(masks[orbital])]
    delta = len(occupied) - target
    if delta == 0:
        return determinant

    if delta < 0:                       # too few holes: add to empty orbitals
        candidates = [orbital for orbital in range(n_orb)
                      if not determinant & int(masks[orbital])]
        weights = [occupation[2 * orbital + spin] for orbital in candidates]
    else:                               # too many holes: remove occupied ones
        candidates = occupied
        weights = [1.0 - occupation[2 * orbital + spin]
                   for orbital in candidates]

    for orbital in _draw_sites(candidates, weights, abs(delta), rng):
        determinant ^= int(masks[orbital])
    return determinant


def repaired_configurations(determinants, n_orb, n_up, n_dn, occupation, rng):
    """One probabilistic repair of each bad shot.

    Each shot is repaired once; the results are deduplicated, so every entry
    lies inside (n_up, n_dn). Alpha and beta are handled independently, so a
    double defect is corrected in both spins in the same pass. Repetitions of
    one bad shot are repaired separately and collapse in the set, but their
    extra draws still widen the candidate pool.
    """
    repaired = set()
    for determinant in np.asarray(determinants, dtype=np.int64):
        determinant = int(determinant)
        for target, spin in ((n_up, 0), (n_dn, 1)):
            determinant = _repair_spin(determinant, n_orb, spin, target,
                                       occupation, rng)
        repaired.add(determinant)
    return np.array(sorted(repaired), dtype=np.int64)
