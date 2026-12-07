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

from model import popcount, sector_mask, spin_orbital_bit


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
    """Diagonal of the 1-RDM: n_p = sum_x |c_x|^2 x_p.

    The occupation estimate of the current ground state, which biases the
    next repair round.
    """
    masks = _as_masks(basis)
    weights = np.abs(np.asarray(eigenvector)) ** 2
    occupation = np.zeros(2 * n_orb)
    for orbital in range(n_orb):
        for spin in (0, 1):
            bit = spin_orbital_bit(orbital, spin)
            occupation[2 * orbital + spin] = weights[(masks & bit) != 0].sum()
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

def _draw_sites(eligible, weights, count, rng):
    """Draw ``count`` distinct orbitals, weighted by ``weights``.

    Weights are clipped at zero: ``1 - n_p`` can overshoot by a rounding
    error when an occupation is numerically above 1. A vanishing total, or
    fewer non-zero weights than draws, falls back to a uniform draw, so a
    repair is always possible.
    """
    weights = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if weights.sum() <= 0 or np.count_nonzero(weights) < count:
        weights = np.ones(len(eligible))
    picked = rng.choice(len(eligible), size=count, replace=False,
                        p=weights / weights.sum())
    return [eligible[index] for index in picked]


def repaired_configurations(determinants, n_orb, n_up, n_dn, occupation, rng):
    """One probabilistic repair of each bad shot.

    A spin holding too many electrons removes ``delta`` of its occupied
    orbitals, one holding too few fills ``-delta`` of its empty ones, both
    drawn without replacement with weight ``|x - n|``. Alpha and beta are
    repaired independently, so every repair lies inside the target sector.
    """
    spins = [(n_up, 0, _spin_masks(n_orb, 0)),
             (n_dn, 1, _spin_masks(n_orb, 1))]
    repaired = set()
    for determinant in np.asarray(determinants, dtype=np.int64):
        determinant = int(determinant)
        moves = []
        for target, spin, masks in spins:
            sites = [orbital for orbital in range(n_orb)
                     if determinant & int(masks[orbital])]
            delta = len(sites) - target
            if delta == 0:
                continue
            if delta < 0:
                sites = [orbital for orbital in range(n_orb)
                         if not determinant & int(masks[orbital])]
                weights = [occupation[2 * orbital + spin]
                           for orbital in sites]
            else:
                weights = [1.0 - occupation[2 * orbital + spin]
                           for orbital in sites]
            moves.append((masks, sites, weights, abs(delta)))
        for masks, sites, weights, count in moves:
            for orbital in _draw_sites(sites, weights, count, rng):
                determinant ^= int(masks[orbital])
        repaired.add(determinant)
    return np.array(sorted(repaired), dtype=np.int64)
