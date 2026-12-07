"""Configuration recovery: repair samples that leave the target sector.

A truncated MPS does not conserve particle number exactly, so many sampled
determinants carry the wrong (N_up, N_dn).  Instead of discarding them, each
sample is repaired by moving particles from the least probable occupied
spin-orbitals to the most probable empty ones, which keeps the repaired
configuration inside the region the sampler actually explored.

The repair acts on determinant bitmasks (bit ``2i`` is alpha orbital ``i``,
bit ``2i + 1`` is beta orbital ``i``) and never changes the number of
configurations: one input sample gives exactly one output configuration.
"""
import numpy as np

from model import popcount, sector_mask, spin_orbital_bit


def _as_masks(determinants):
    """Determinant bitmasks as int64 (bit 47 is the highest the model uses)."""
    return np.asarray(determinants, dtype=np.int64)


def configurations_in_sector(determinants, n_orb, n_up, n_dn):
    """Boolean array: which samples already have (n_up, n_dn)."""
    masks = _as_masks(determinants)
    return ((popcount(masks & sector_mask(n_orb, 0)) == n_up)
            & (popcount(masks & sector_mask(n_orb, 1)) == n_dn))


def mean_occupation(determinants, n_orb):
    """Mean occupation of every spin-orbital over one sample set.

    Index ``2i`` is alpha orbital ``i`` and ``2i + 1`` is beta orbital ``i``,
    matching the determinant bitmask layout.
    """
    bit_index = np.arange(2 * n_orb)
    bits = (_as_masks(determinants)[:, None] >> bit_index) & 1
    return bits.mean(axis=0)


def recover_configurations(determinants, n_orb, n_up, n_dn, occupation):
    """Repair samples whose particle numbers are wrong, don't drop them.

    Excess particles are removed from the least probable occupied
    spin-orbitals and missing particles are added to the most probable empty
    ones, so a repaired configuration stays as close as possible to the
    sampled region.

    Returns one configuration per input sample, all with (n_up, n_dn).
    """
    repaired = _as_masks(determinants).copy()
    for spin, target in ((0, n_up), (1, n_dn)):
        mask = sector_mask(n_orb, spin)
        # occupation[spin::2][i] is the mean occupation of orbital i.
        by_probability = np.argsort(occupation[spin::2])

        excess = popcount(repaired & mask).astype(np.int64) - target
        for orbital in by_probability:              # drop the least probable
            bit = spin_orbital_bit(orbital, spin)
            flip = (excess > 0) & ((repaired & bit) != 0)
            repaired[flip] ^= bit
            excess[flip] -= 1

        deficit = target - popcount(repaired & mask).astype(np.int64)
        for orbital in by_probability[::-1]:        # fill the most probable
            bit = spin_orbital_bit(orbital, spin)
            flip = (deficit > 0) & ((repaired & bit) == 0)
            repaired[flip] ^= bit
            deficit[flip] -= 1

    if not configurations_in_sector(repaired, n_orb, n_up, n_dn).all():
        raise RuntimeError(
            f"configuration recovery failed for (N_up,N_dn)=({n_up},{n_dn})")
    return repaired
