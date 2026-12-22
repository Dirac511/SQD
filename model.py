"""Model loading and fermionic operator application for the cluster runs.

The term list comes from a Hamiltonian module; determinants are bitmasks.
Exact diagonalization lives in ``exact_solve``.
"""
import importlib.util
import sys

import numpy as np

HAM_FILE = "Hamitonian.py"
COEF_EPS = 1e-12


def popcount(x):
    """Number of set bits (64-bit SWAR); ints and numpy arrays.

    Must stay 64-bit: the 1x2 cluster uses bits above 31, and a 32-bit mask
    would corrupt the signs as well.
    """
    values = np.asarray(x, dtype=np.uint64)
    values = values - ((values >> np.uint64(1))
                       & np.uint64(0x5555555555555555))
    values = ((values & np.uint64(0x3333333333333333))
              + ((values >> np.uint64(2)) & np.uint64(0x3333333333333333)))
    values = ((values + (values >> np.uint64(4)))
              & np.uint64(0x0F0F0F0F0F0F0F0F))
    with np.errstate(over="ignore"):       # the wrap-around keeps the top byte
        return ((values * np.uint64(0x0101010101010101))
                >> np.uint64(56))


def spin_orbital_bit(orbital, spin):
    """Bit of one spin-orbital in a determinant bitmask.

    Spin 0 is alpha, spin 1 is beta, so orbital ``i`` uses bits ``2i`` and
    ``2i + 1``.
    """
    return 1 << (2 * orbital + spin)


def sector_mask(n_orb, spin):
    """Bitmask of every orbital of one spin."""
    return sum(spin_orbital_bit(orbital, spin) for orbital in range(n_orb))


def parity_sign(states, mode):
    """Fermionic sign (-1)^{number of occupied modes below ``mode``}."""
    lower_bits = states & ((1 << mode) - 1)
    return np.where(popcount(lower_bits) & 1, -1, 1).astype(np.int8)


def parse_operator_string(text):
    """Parse ``"+_3 -_7"`` into ``[("+", 3), ("-", 7)]``."""
    return [(token.split("_")[0], int(token.split("_")[1]))
            for token in text.split()]


class Model:
    """A constructed Hamiltonian: orbital metadata plus a term list."""

    def __init__(self, module, terms, pressure=None, one_body=None):
        self.n_orb = module.N_ORB
        self.n_modes = 2 * self.n_orb
        self.pressure = (getattr(module, "PRESSURE", None)
                         if pressure is None else pressure)
        self.one_body = (getattr(module, "ONE_BODY", None)
                         if one_body is None else one_body)
        self.terms = [(parse_operator_string(k), v) for k, v in terms.items()]
        self.up_modes = list(range(0, self.n_modes, 2))
        self.dn_modes = list(range(1, self.n_modes, 2))
        # Spatial-orbital pairs carrying the Kanamori d-d interaction.
        self.nickel_pairs = tuple(getattr(
            module, "NICKEL_PAIRS", ((0, 1), (2, 3))))


def load_module(path=HAM_FILE):
    """Load a Hamiltonian module by path (it must define N_ORB)."""
    spec = importlib.util.spec_from_file_location("ham", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ham"] = module
    spec.loader.exec_module(module)
    return module


def load_model(path=HAM_FILE, reference_zero=None, **overrides):
    """Build the model; overrides go to ``build_hamiltonian``.

    ``reference_zero`` must be a number: ``"auto"`` needs exact
    diagonalization, which is not available here.
    """
    if reference_zero == "auto":
        raise ValueError(
            "reference_zero='auto' needs exact diagonalization; "
            "the cluster pipeline does not support it")
    module = load_module(path)
    pressure = overrides.get("pressure")
    one_body = overrides.get("one_body")
    terms = dict(module.build_hamiltonian(return_terms=True, **overrides))
    if reference_zero is not None:
        terms[""] = terms.get("", 0.0) - reference_zero
    terms = {k: v for k, v in terms.items() if abs(v) > COEF_EPS}
    return Model(module, terms, pressure=pressure, one_body=one_body)


def apply_operator_string(states, operators):
    """Apply one operator string to a batch of determinant bitmasks.

    The string is written in the Hamiltonian's order (``"+_3 -_7"``), so it
    acts on the ket from the right: the last listed operator is applied
    first. Each step's sign is the parity of the modes below the acted mode,
    evaluated before the operation (the Jordan-Wigner convention of the
    model).

    Returns ``(new_states, signs, illegal)``; ``illegal`` marks components
    where creation hits an occupied mode or annihilation hits an empty one.
    Those components are still advanced so the masks stay consistent, and
    the caller drops them.
    """
    new_states = states.copy()
    signs = np.ones(len(states), dtype=np.int8)
    illegal = np.zeros(len(states), dtype=bool)

    # Rightmost operator first, as it acts directly on the ket.
    for symbol, mode in reversed(operators):
        bit = 1 << mode
        occupied = (new_states & bit) != 0
        sign = parity_sign(new_states, mode)

        if symbol == "+":
            illegal |= occupied
            new_states = new_states | bit
        else:
            illegal |= ~occupied
            new_states = new_states & ~bit

        signs *= sign

    return new_states, signs, illegal
