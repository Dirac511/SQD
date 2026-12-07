"""Stage 4: Aer MPS sampling and SQD projection.

A determinant is an integer bitmask: bit ``2i`` is alpha orbital ``i`` and bit
``2i + 1`` is beta orbital ``i``.  Particle-sector handling (configuration
recovery) lives in ``sqd_recovery``.
"""
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from model import apply_operator_string, sector_mask, spin_orbital_bit
from sqd_logging import log_value

DENSE_DIAGONALIZATION_LIMIT = 2000
KRYLOV_SUBSPACE = 60


def _determinant_from_bits(alpha_bits, beta_bits):
    """Combine alpha/beta occupation bits (leftmost = orbital 0)."""
    determinant = 0
    for orbital, (alpha_bit, beta_bit) in enumerate(zip(alpha_bits,
                                                        beta_bits)):
        if alpha_bit == "1":
            determinant |= spin_orbital_bit(orbital, 0)
        if beta_bit == "1":
            determinant |= spin_orbital_bit(orbital, 1)
    return determinant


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

    # max_parallel_threads=0 would mean "auto" to Aer only when omitted.
    options = {"max_parallel_threads": threads} if threads else {}
    simulator = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=bond_dim,
        **options)
    start = time.time()
    counts = simulator.run(circuit, shots=shots,
                           seed_simulator=seed).result().get_counts()
    if verbose:
        log_value("Aer MPS", f"chi <= {bond_dim}, "
                             f"{len(counts)} distinct bitstrings")
        log_value("sampling time", f"{time.time() - start:.1f} s")
    return counts


def counts_to_determinants(counts, n_orb):
    """Expand Qiskit counts into one determinant mask per sample.

    ffsim JW convention: qubits 0..n_orb-1 are alpha, the rest are beta.
    Qiskit prints bitstrings with the rightmost character equal to qubit 0,
    so ``bitstring[::-1]`` puts qubit 0 (alpha orbital 0) on the left.
    """
    determinants, repetitions = [], []
    for bitstring, count in counts.items():
        bits = bitstring[::-1]                 # leftmost character = qubit 0
        determinants.append(_determinant_from_bits(bits[:n_orb], bits[n_orb:]))
        repetitions.append(count)
    return np.repeat(np.array(determinants, dtype=np.int64),
                     np.array(repetitions, dtype=np.int64))


def sample_batch(circuit, n_orb, shots, seed, bond_dim=64, verbose=True,
                 threads=0):
    """One complete batch: MPS sampling -> determinant masks."""
    counts = sample_counts(circuit, shots, seed, bond_dim, verbose, threads)
    return counts_to_determinants(counts, n_orb)


def flip_spin_bits(determinants, n_orb):
    """Swap the alpha and beta bits of each determinant mask."""
    masks = np.asarray(determinants, dtype=np.int64)
    alpha = masks & sector_mask(n_orb, 0)
    beta = masks & sector_mask(n_orb, 1)
    return (alpha << 1) | (beta >> 1)


def project_hamiltonian(model, determinants):
    """Project H onto the given determinants (duplicates are removed)."""
    basis = np.unique(np.asarray(determinants, dtype=np.int64))   # sorted
    dimension = len(basis)

    rows, columns, values = [], [], []
    for operators, coefficient in model.terms:
        # Apply the term to every determinant in the basis.
        targets, signs, illegal = apply_operator_string(basis, operators)
        valid = ~illegal
        if not valid.any():
            continue
        column_index = np.nonzero(valid)[0]
        new_determinants = targets[column_index]

        # Keep only terms whose resulting determinant is also in the basis.
        basis_positions = np.searchsorted(basis, new_determinants)
        np.clip(basis_positions, 0, dimension - 1, out=basis_positions)
        in_basis = basis[basis_positions] == new_determinants
        if not in_basis.any():
            continue

        rows.append(basis_positions[in_basis])
        columns.append(column_index[in_basis])
        values.append(signs[column_index][in_basis] * coefficient)

    if not values:
        return coo_matrix((dimension, dimension)).tocsr()
    matrix = coo_matrix(
        (np.concatenate(values),
         (np.concatenate(rows), np.concatenate(columns))),
        shape=(dimension, dimension),
    )
    return matrix.tocsr()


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


def diagonalize_batches(model, batch_determinants, verbose=True):
    """Diagonalize each independently sampled batch.

    ``batch_determinants`` is a list with one determinant array per batch;
    batches are never split or merged here.
    """
    n_batches = len(batch_determinants)
    if n_batches == 0:
        raise ValueError(
            "No sampled determinants available for SQD projection")

    energies = np.zeros(n_batches)
    dimensions = np.zeros(n_batches, dtype=int)
    for index, sample in enumerate(batch_determinants):
        if len(sample) == 0:
            raise ValueError(f"Batch {index + 1} contains no determinants")
        hamiltonian = project_hamiltonian(model, sample)
        energies[index], _ = lowest_eigenpair(hamiltonian)
        dimensions[index] = hamiltonian.shape[0]
        if verbose:
            log_value(f"batch {index + 1}/{n_batches}",
                      f"dim={dimensions[index]:>5}, "
                      f"E={energies[index]:.8f} eV")
    return energies, dimensions
