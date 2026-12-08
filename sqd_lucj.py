"""Stage 2b: CCSD amplitudes -> LUCJ operator -> measured JW circuit.

``lucj_parameters_from_ccsd`` builds ffsim LUCJ parameters from the
``sqd_ccsd`` amplitudes, and ``build_lucj_circuit`` expands the operator into
a circuit of single-qubit rotations, ``cx`` and measurements.
"""
import numpy as np

MAX_DECOMPOSE_PASSES = 30
MAX_FFSIM_PASSES = 10
ELEMENTARY_GATES = frozenset({"u", "p", "cx"})


def lucj_interaction_pairs(n_orb, spin_balanced):
    """Local LUCJ interaction pairs.

    Same-spin pairs connect nearest-neighbour orbitals; opposite-spin pairs
    are sparse (every fourth orbital) to keep the circuit shallow.
    """
    alpha_alpha = [(p, p + 1) for p in range(n_orb - 1)]
    alpha_beta = [(p, p) for p in range(n_orb) if p % 4 == 0]
    if spin_balanced:
        return (alpha_alpha, alpha_beta)
    beta_beta = [(p, p + 1) for p in range(n_orb - 1)]
    return (alpha_alpha, alpha_beta, beta_beta)


def lucj_parameter_count(lucj_op, n_orb, n_reps):
    """Number of variational parameters in a LUCJ operator."""
    import ffsim

    spin_balanced = isinstance(lucj_op, ffsim.UCJOpSpinBalanced)
    interaction_pairs = lucj_interaction_pairs(n_orb, spin_balanced)
    return lucj_op.__class__.n_params(
        n_orb, n_reps, interaction_pairs=interaction_pairs,
        with_final_orbital_rotation=True)


def _antisymmetrized(amplitudes):
    """Make same-spin t2 antisymmetric in occupied and virtual indices."""
    return 0.5 * (amplitudes - amplitudes.transpose(1, 0, 2, 3)
                  - amplitudes.transpose(0, 1, 3, 2)
                  + amplitudes.transpose(1, 0, 3, 2))


def lucj_parameters_from_ccsd(hf, ccsd, n_orb, n_reps):
    """CCSD t1/t2 -> initial (unoptimized) LUCJ parameters.

    Balanced LUCJ is used for array amplitudes, the unrestricted operator for
    the ``(t2aa, t2ab, t2bb)`` tuple written by UHF/UCCSD (and ROHF/CCSD).
    """
    import ffsim

    n_up, n_dn = tuple(hf.mol.nelec)
    amplitude_blocks = ccsd.t2
    is_amplitude_tuple = (isinstance(amplitude_blocks, (tuple, list))
                          and len(amplitude_blocks) == 3)
    if is_amplitude_tuple:
        t2aa, t2ab, t2bb = (np.asarray(block) for block in amplitude_blocks)
        return ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
            (_antisymmetrized(t2aa), t2ab, _antisymmetrized(t2bb)),
            t1=ccsd.t1, n_reps=n_reps,
            interaction_pairs=lucj_interaction_pairs(n_orb, False))

    if n_up == n_dn:
        return ffsim.UCJOpSpinBalanced.from_t_amplitudes(
            np.asarray(amplitude_blocks), t1=np.asarray(ccsd.t1),
            n_reps=n_reps,
            interaction_pairs=lucj_interaction_pairs(n_orb, True))

    raise ValueError(
        "Open-shell CCSD requires a (t2aa, t2ab, t2bb) tuple")


def _orbital_rotation_matrix(coefficients):
    """Rotation(s) from the MO basis to the site basis.

    A single matrix is applied to both spins. A broken-symmetry UHF reference
    hands over an ``(alpha, beta)`` pair, which is returned unchanged: ffsim's
    ``OrbitalRotationJW`` applies each matrix to its own spin sector.
    """
    if isinstance(coefficients, (tuple, list)):
        return tuple(np.asarray(matrix) for matrix in coefficients)
    return np.asarray(coefficients)


_FFSIM_ROTATION_FIX = {"installed": False}


def _orbital_rotation_jw_safe(qubits, orbital_rotation, **options):
    """Givens rotations -> JW gates with an angle that is always defined.

    Drop-in for ffsim's ``_orbital_rotation_jw`` (<= 0.0.59), whose
    ``2 * acos(c)`` raises a math domain error when ``c`` rounds past 1.
    ffsim switched to ``atan2(|s|, c)``; this is that implementation.
    """
    import cmath
    import math

    from ffsim import linalg
    from qiskit.circuit import CircuitInstruction
    from qiskit.circuit.library import PhaseGate, XXPlusYYGate

    accepted = ("tol", "max_givens", "max_layers")
    extra = {key: value for key, value in options.items() if key in accepted}
    try:
        givens_rotations, phase_shifts = linalg.givens_decomposition(
            orbital_rotation, **extra)
    except TypeError:                      # older signature: mat only
        givens_rotations, phase_shifts = linalg.givens_decomposition(
            orbital_rotation)

    for c, s, i, j in givens_rotations:
        radius, angle = cmath.polar(s)
        theta = math.atan2(radius, c)
        if theta:
            yield CircuitInstruction(
                XXPlusYYGate(2 * theta, angle - 0.5 * math.pi),
                (qubits[i], qubits[j]))
    for index, phase_shift in enumerate(phase_shifts):
        phase = cmath.phase(phase_shift)
        if phase:
            yield CircuitInstruction(PhaseGate(phase), (qubits[index],))


def _install_orbital_rotation_fix():
    """Route every ffsim ``*_jw`` orbital rotation through the safe version."""
    from ffsim.qiskit.gates import orbital_rotation

    if _FFSIM_ROTATION_FIX["installed"]:
        return
    orbital_rotation._orbital_rotation_jw = _orbital_rotation_jw_safe
    _FFSIM_ROTATION_FIX["installed"] = True


def _flatten_jw_gate(gate):
    """Expand an ffsim JW gate into standard Qiskit gates.

    ffsim wraps its operators in ``..._jw`` gates that Qiskit decomposes in
    several levels (the UCJ gate contains an orbital rotation, which contains
    Givens rotations). The loop stops when no ``*_jw`` remains, or when a
    pass changes nothing -- otherwise a gate Qiskit cannot expand would spin
    until the pass budget runs out.
    """
    from qiskit import QuantumCircuit

    sub = QuantumCircuit(gate.num_qubits)
    sub.append(gate, range(gate.num_qubits))
    for _ in range(MAX_FFSIM_PASSES):
        if not any(str(name).endswith("_jw") for name in sub.count_ops()):
            break
        decomposed = sub.decompose()
        if len(decomposed.data) == len(sub.data):
            break
        sub = decomposed
    if "xx_plus_yy" in sub.count_ops():
        sub = sub.decompose(gates_to_decompose=["xx_plus_yy"])
    return sub


def _prepare_reference_circuit(n_orb, n_up, n_dn):
    """X gates that place the HF determinant in the MO basis.

    Qubits are interleaved: alpha orbital ``p`` sits on qubit ``2p`` and beta
    on ``2p+1``, which is also the determinant bit layout.
    """
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2 * n_orb)
    for orbital in range(n_up):
        circuit.x(2 * orbital)
    for orbital in range(n_dn):
        circuit.x(2 * orbital + 1)
    return circuit


def _decompose_to_elementary(circuit):
    """Expand composite gates until only ``u``/``p`` and ``cx`` remain.

    Keeps Qiskit's two-qubit unitary synthesis (a math-domain failure source
    on some versions) out of the transpile step.
    """
    previous = None
    for _ in range(MAX_DECOMPOSE_PASSES):
        names = {str(name) for name in circuit.count_ops()}
        if names <= ELEMENTARY_GATES:
            return circuit
        decomposed = circuit.decompose()
        signature = (len(decomposed.data),
                     frozenset(str(name) for name in decomposed.count_ops()))
        circuit = decomposed
        if signature == previous:
            break
        previous = signature
    return circuit


def build_lucj_circuit(lucj_op, orbital_coefficients, n_orb, n_up, n_dn):
    """HF + LUCJ + orbital rotation -> measured circuit in the site basis.

    The circuit starts in the MO basis (X gates prepare HF), applies the LUCJ
    layers, then rotates to the site basis of the Hamiltonian. Qubits are
    interleaved (alpha ``p`` on ``2p``, beta ``p`` on ``2p+1``) so the MPS
    chain stays local and the sampled integer is the determinant mask.
    Everything is decomposed to ``u``/``p``/``cx`` before the transpiler runs.
    """
    import ffsim

    _install_orbital_rotation_fix()
    layout = ([2 * orbital for orbital in range(n_orb)]
              + [2 * orbital + 1 for orbital in range(n_orb)])
    circuit = _prepare_reference_circuit(n_orb, n_up, n_dn)
    coefficients = _orbital_rotation_matrix(orbital_coefficients)
    jw_class = (ffsim.qiskit.UCJOpSpinBalancedJW
                if isinstance(lucj_op, ffsim.UCJOpSpinBalanced)
                else ffsim.qiskit.UCJOpSpinUnbalancedJW)
    for gate in (jw_class(lucj_op),
                 ffsim.qiskit.OrbitalRotationJW(n_orb, coefficients)):
        circuit.compose(_flatten_jw_gate(gate), qubits=layout,
                        inplace=True)
    circuit = _decompose_to_elementary(circuit)
    circuit.measure_all()
    return circuit
