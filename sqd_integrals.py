"""Convert the hole-language operator terms into one-/two-body tensors."""
import numpy as np


def term_key(operators):
    """Canonical string for an operator term, e.g. ``+_0 -_1``."""
    return " ".join(f"{symbol}_{mode}" for symbol, mode in operators)


def one_body_integrals(terms, n_orb):
    """Extract the spin-independent one-body matrix h[p, q].

    The model writes each spatial matrix element twice (spin up and down)
    with the same coefficient. pyscf/ffsim share one tensor for both spins,
    so only the even-mode terms are accumulated.
    """
    matrix = np.zeros((n_orb, n_orb))
    for operators, coefficient in terms:
        if len(operators) != 2:
            continue
        (symbol_1, mode_1), (symbol_2, mode_2) = operators
        if symbol_1 != "+" or symbol_2 != "-":
            raise ValueError(
                f"Expected a two-operator term in '+ -' form: "
                f"{term_key(operators)}")
        # Even modes are alpha; their beta copies are skipped on purpose.
        if mode_1 % 2 == 0 and mode_2 % 2 == 0:
            matrix[mode_1 // 2, mode_2 // 2] += coefficient
    return matrix


def _first_coefficient(coefficients, *equivalent_terms):
    """First coefficient found among equivalent term spellings, else 0."""
    for term in equivalent_terms:
        if term in coefficients:
            return coefficients[term]
    return 0.0


def two_body_integrals(terms, n_orb, nickel_pairs=((0, 1), (2, 3))):
    """Reconstruct the chemist-notation two-body tensor eri[p,q,r,s].

    The model's two-body part has two classes: U n_up n_dn on each orbital,
    and the Kanamori (U', J) terms on each Ni e_g pair. The six d^2 states
    fix:
        (aa|bb) = U'        (different orbitals, opposite spin)
        (ab|ab) = (ab|ba) = J (pair hopping and spin flip)

    The U'-J (same-spin density) and J (pair hopping) terms are read from
    the term dictionary, then U' = (U'-J) + J is used.
    """
    if any(first >= n_orb or second >= n_orb
           for first, second in nickel_pairs):
        raise ValueError(f"nickel_pairs={nickel_pairs} exceeds n_orb={n_orb}")

    coefficients = {}
    for operators, coefficient in terms:
        key = term_key(operators)
        coefficients[key] = coefficients.get(key, 0.0) + coefficient

    eri = np.zeros((n_orb, n_orb, n_orb, n_orb))
    for orbital in range(n_orb):
        eri[orbital, orbital, orbital, orbital] = _first_coefficient(
            coefficients,
            f"+_{2 * orbital} -_{2 * orbital} "
            f"+_{2 * orbital + 1} -_{2 * orbital + 1}")

    for first, second in nickel_pairs:
        same_spin = _first_coefficient(
            coefficients,
            f"+_{2 * first} -_{2 * first} +_{2 * second} -_{2 * second}",
            f"+_{2 * second} -_{2 * second} +_{2 * first} -_{2 * first}")
        pair_hopping = _first_coefficient(
            coefficients,
            f"+_{2 * first} +_{2 * first + 1} "
            f"-_{2 * second + 1} -_{2 * second}",
            f"+_{2 * second} +_{2 * second + 1} "
            f"-_{2 * first + 1} -_{2 * first}")
        spin_flip = _first_coefficient(
            coefficients,
            f"+_{2 * first} -_{2 * first + 1} "
            f"+_{2 * second + 1} -_{2 * second}",
            f"+_{2 * second} -_{2 * second + 1} "
            f"+_{2 * first + 1} -_{2 * first}")

        u_prime = same_spin + pair_hopping
        eri[first, first, second, second] = u_prime
        eri[second, second, first, first] = u_prime
        eri[first, second, first, second] = pair_hopping
        eri[second, first, second, first] = pair_hopping
        eri[first, second, second, first] = -spin_flip
        eri[second, first, first, second] = -spin_flip
    return eri


def constant_term(terms):
    """Sum of the scalar (zero-operator) terms of the Hamiltonian."""
    return sum(coefficient for operators, coefficient in terms
               if not operators)
