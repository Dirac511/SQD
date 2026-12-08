"""Aer MPS sampling and Hamiltonian projection.

A determinant is an integer bitmask: bit ``2i`` is alpha orbital ``i`` and bit
``2i + 1`` is beta orbital ``i``.  Sector handling lives in ``sqd_recovery``.
"""
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from model import apply_operator_string, sector_mask
from sqd_logging import log_value

DENSE_DIAGONALIZATION_LIMIT = 2000
KRYLOV_SUBSPACE = 60


def _circuit_gate_counts(circuit):
    """Count 1-, 2-, and 3+-qubit gates, ignoring measurements and barriers."""
    single = two = multi = 0
    for instruction in circuit.data:
        if instruction.operation.name in ("measure", "barrier"):
            continue
        qubit_count = instruction.operation.num_qubits
        if qubit_count == 1:
            single += 1
        elif qubit_count == 2:
            two += 1
        else:
            multi += 1
    return single, two, multi


def _log_circuit(label, circuit):
    """Log qubit count, depth, and gate counts."""
    single, two, multi = _circuit_gate_counts(circuit)
    gate_summary = f"1q {single}, 2q {two}"
    if multi:
        gate_summary += f", 3q+ {multi}"
    log_value(label, f"{circuit.num_qubits} qubit, depth {circuit.depth()}, "
                     f"{single + two + multi} gates ({gate_summary})")


def _log_gate_types(circuit):
    """Log gate counts by type, most frequent first."""
    ordered = sorted(circuit.count_ops().items(), key=lambda item: -item[1])
    summary = ", ".join(f"{name} {count}" for name, count in ordered
                        if name not in ("measure", "barrier"))
    if summary:
        log_value("gate types", summary)


def prepare_circuit(circuit, verbose=True):
    """Transpile to ``{u, cx}`` once and log the gate statistics."""
    from qiskit import transpile

    start = time.time()
    # Do not transpile against the simulator object: its target has no
    # synthesis rule for the ffsim gates (and MPS reports a 63-qubit map).
    prepared = transpile(circuit, basis_gates=["u", "cx"],
                         optimization_level=1)
    if verbose:
        _log_circuit("circuit", prepared)
        _log_gate_types(prepared)
        log_value("transpile", f"{time.time() - start:.1f} s")
    return prepared


def sample_counts(circuit, shots, seed, bond_dim=64, verbose=True, threads=0):
    """Aer MPS measurement counts for one batch of a prepared circuit.

    ``threads`` caps the Aer thread count (0 keeps the default).  The MPS
    build is single-threaded, so scaling across cores comes from one process
    per batch, not from more threads.
    """
    from qiskit_aer import AerSimulator

    simulator_options = {
        "method": "matrix_product_state",
        "matrix_product_state_max_bond_dimension": bond_dim,
    }
    if threads:
        # Aer reads 0 as "auto" only when the key is omitted entirely.
        simulator_options["max_parallel_threads"] = threads
    simulator = AerSimulator(**simulator_options)
    start = time.time()
    counts = simulator.run(circuit, shots=shots,
                           seed_simulator=seed).result().get_counts()
    if verbose:
        log_value("Aer MPS", f"chi <= {bond_dim}, "
                             f"{len(counts)} distinct bitstrings")
        log_value("sampling time", f"{time.time() - start:.1f} s")
    return counts


def mps_bond_profile(circuit, bond_dim):
    """Bond dimensions of the MPS built at ``bond_dim``; no sampling.

    The circuit is copied and stripped of measurements, then simulated once
    with ``save_matrix_product_state``. A bond equal to ``bond_dim`` means
    the cap was hit, so the MPS is truncated there and the sample would not
    be faithful; callers treat that as an error.
    """
    from qiskit_aer import AerSimulator

    probe = circuit.copy()
    probe.remove_final_measurements(inplace=True)
    probe.save_matrix_product_state()
    data = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=bond_dim,
    ).run(probe, shots=1).result().data()["matrix_product_state"]
    return [len(np.atleast_1d(spectrum)) for spectrum in data[1]]


def counts_to_determinants(counts):
    """Expand Qiskit counts into one determinant mask per sample.

    The circuit is built with interleaved qubits (alpha ``p`` on ``2p``, beta
    ``p`` on ``2p+1``), so the bitstring integer already is the determinant
    mask: bit ``2p`` is the alpha hole of orbital ``p`` and ``2p+1`` the beta
    one. Qiskit prints the highest qubit leftmost, which is also bit order.
    """
    determinants, repetitions = [], []
    for bitstring, count in counts.items():
        determinants.append(int(bitstring, 2))
        repetitions.append(count)
    return np.repeat(np.array(determinants, dtype=np.int64),
                     np.array(repetitions, dtype=np.int64))


def sample_batch(circuit, shots, seed, bond_dim=64, verbose=True, threads=0):
    """One complete batch: MPS sampling -> determinant masks."""
    counts = sample_counts(circuit, shots, seed, bond_dim, verbose, threads)
    return counts_to_determinants(counts)


def flip_spin_bits(determinants, n_orb):
    """Swap the alpha and beta bits of each determinant mask."""
    masks = np.asarray(determinants, dtype=np.int64)
    alpha = masks & sector_mask(n_orb, 0)
    beta = masks & sector_mask(n_orb, 1)
    return (alpha << 1) | (beta >> 1)


def _basis_positions(basis, targets):
    """Row index of each target in the sorted ``basis``, plus a hit mask.

    ``searchsorted`` returns the insertion point, so a target past the end
    would index out of range; clipping keeps the lookup safe and the equality
    test then reports that target as a miss.
    """
    positions = np.searchsorted(basis, targets)
    np.clip(positions, 0, len(basis) - 1, out=positions)
    return positions, basis[positions] == targets


def _project_term(basis, operators, coefficient):
    """Matrix entries of one operator term, in basis-index coordinates.

    A term maps each basis determinant to at most one target determinant;
    components killed by the fermionic sign (creation on an occupied mode,
    annihilation on an empty one) are dropped. Returns ``(rows, columns,
    values)``, or ``None`` when the term contributes nothing to this basis.
    """
    targets, signs, illegal = apply_operator_string(basis, operators)
    valid = np.nonzero(~illegal)[0]
    if valid.size == 0:
        return None
    positions, in_basis = _basis_positions(basis, targets[valid])
    if not in_basis.any():
        return None
    return (positions[in_basis], valid[in_basis],
            signs[valid][in_basis] * coefficient)


def project_hamiltonian(model, determinants):
    """Project H onto the given determinants (duplicates are removed).

    Only terms whose target determinant is also in the space contribute, so
    this is the Galerkin projection of H, not H itself: the space is closed
    under the terms the model contains, but not under H in general. The
    matrix is exactly symmetric because every hopping/exchange term comes
    with its reverse.
    """
    basis = np.unique(np.asarray(determinants, dtype=np.int64))   # sorted
    blocks = [_project_term(basis, operators, coefficient)
              for operators, coefficient in model.terms]
    blocks = [block for block in blocks if block is not None]
    if not blocks:
        return coo_matrix((len(basis), len(basis))).tocsr()
    rows, columns, values = zip(*blocks)
    return coo_matrix(
        (np.concatenate(values),
         (np.concatenate(rows), np.concatenate(columns))),
        shape=(len(basis), len(basis)),
    ).tocsr()


def lowest_eigenpair(hamiltonian):
    """Lowest eigenvalue and eigenvector of a subspace Hamiltonian.

    Dense diagonalization up to ``DENSE_DIAGONALIZATION_LIMIT``, Lanczos above
    it (``ncv`` must stay below the dimension for ARPACK).
    """
    dimension = hamiltonian.shape[0]
    if dimension == 0:
        raise ValueError("Empty subspace: no determinants to project")
    if dimension <= DENSE_DIAGONALIZATION_LIMIT:
        eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.toarray())
        return float(eigenvalues[0]), eigenvectors[:, 0]

    ncv = min(dimension - 1, KRYLOV_SUBSPACE)
    eigenvalues, eigenvectors = eigsh(hamiltonian, k=1, which="SA", ncv=ncv)
    return float(eigenvalues[0]), eigenvectors[:, 0]
