"""Stage 5: ext-SQD subspace expansion."""
from itertools import combinations

import numpy as np

from model import spin_orbital_bit
from sqd_logging import log_value
from sqd_sampling import lowest_eigenpair, project_hamiltonian


def _orbitals_by_occupation(determinant, n_orb, spin):
    """Return (occupied, virtual) orbitals of one spin in a determinant."""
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


def excited_determinants(determinants, n_orb, max_order=2):
    """Same-sector excitations up to max_order (1=single, 2=double, ...).

    Only holes are moved, so (N_up, N_dn) is preserved. The candidate count
    grows quickly with max_order, so keep it small unless needed.
    """
    new_determinants = set()
    for determinant in np.asarray(determinants, dtype=np.int64):
        determinant = int(determinant)
        occupied_a, virtual_a = _orbitals_by_occupation(determinant, n_orb,
                                                        spin=0)
        occupied_b, virtual_b = _orbitals_by_occupation(determinant, n_orb,
                                                        spin=1)

        for order in range(1, max_order + 1):
            for n_alpha in range(order + 1):
                n_beta = order - n_alpha
                if (n_alpha > len(occupied_a) or n_beta > len(occupied_b)
                        or n_alpha > len(virtual_a)
                        or n_beta > len(virtual_b)):
                    continue
                for holes_a in combinations(occupied_a, n_alpha):
                    for holes_b in combinations(occupied_b, n_beta):
                        removed = ([(i, 0) for i in holes_a]
                                   + [(i, 1) for i in holes_b])
                        for parts_a in combinations(virtual_a, n_alpha):
                            for parts_b in combinations(virtual_b, n_beta):
                                added = ([(a, 0) for a in parts_a]
                                         + [(a, 1) for a in parts_b])
                                new_determinants.add(
                                    _flip_occupation(determinant,
                                                     removed + added))
    return new_determinants


def expand_determinant_pool(model, determinants, *, max_rounds=5,
                            n_seed_determinants=128, max_excitation_order=2,
                            energy_tolerance=1e-5, verbose=True):
    """ext-SQD: CI-guided excitation subspace expansion.

    Each round:
      1. diagonalize the current determinant pool;
      2. take the n_seed_determinants determinants with largest CI weight;
      3. add their same-sector excitations up to max_excitation_order;
      4. stop when the energy change is below energy_tolerance or no new
         determinant is generated.

    Called by run_sqd(..., ext_sqd=True); otherwise standard fixed-sampling
    SQD is used.
    """
    pool = np.unique(np.asarray(determinants, dtype=np.int64))
    if len(pool) == 0:
        raise ValueError("ext-SQD received no initial determinants")

    round_history = []
    previous_energy = None
    for round_index in range(max_rounds):
        hamiltonian = project_hamiltonian(model, pool)
        energy, eigenvector = lowest_eigenpair(hamiltonian)
        round_history.append({"iteration": round_index,
                              "dim": int(len(pool)),
                              "energy": float(energy)})
        if verbose:
            log_value(f"round {round_index + 1}",
                      f"dim={len(pool):>6}, E={energy:.8f} eV")

        converged = (previous_energy is not None
                     and abs(energy - previous_energy) < energy_tolerance)
        if converged:
            break
        previous_energy = energy

        # Expand from the determinants that carry the most CI weight.
        ci_weights = np.abs(eigenvector) ** 2
        seed_determinants = pool[np.argsort(-ci_weights)[:n_seed_determinants]]
        new_determinants = excited_determinants(seed_determinants,
                                                model.n_orb,
                                                max_excitation_order)
        new_determinants.difference_update(pool.tolist())
        if not new_determinants:
            break
        pool = np.union1d(
            pool,
            np.fromiter(new_determinants, dtype=np.int64,
                        count=len(new_determinants)))

    # The loop may end right after adding determinants; solve the final pool.
    hamiltonian = project_hamiltonian(model, pool)
    energy, _ = lowest_eigenpair(hamiltonian)
    if (not round_history or round_history[-1]["dim"] != len(pool)
            or abs(round_history[-1]["energy"] - energy) > 1e-12):
        round_history.append({"iteration": len(round_history),
                              "dim": int(len(pool)),
                              "energy": float(energy)})
        if verbose:
            log_value("final", f"dim={len(pool):>6}, E={energy:.8f} eV")
    return pool, float(energy), round_history
