"""Stage 2a: HF/CCSD reference for the two-body part of the model.

``solve_reference`` converges a mean field and the coupled-cluster amplitudes
built from ``one_body_integrals``/``two_body_integrals``.  Every retry ladder
lives inside that single call; when nothing converges it raises, so no HF or
MP2 result can silently become the reference.  Turning the amplitudes into a
LUCJ circuit is stage 2b, in ``sqd_lucj``.
"""
import itertools

import numpy as np

from sqd_integrals import one_body_integrals, two_body_integrals
from sqd_logging import log_value

# Retry ladders, tried in this order; the first converged run is used.  When
# every entry fails the solver raises: no HF or MP2 result is ever used as a
# fallback reference.
HF_INIT_GUESSES = ("minao", "hcore", "atom")
HF_LEVEL_SHIFTS = (0.0, 0.5, 1.0, 2.0)
HF_DAMPINGS = (0.0, 0.2, 0.5)
CCSD_LEVEL_SHIFTS = (0.0, 0.5, 1.0)
CCSD_DAMPINGS = (0.0, 0.2)
UCCSD_LEVEL_SHIFTS = (1.0, 2.0, 5.0, 10.0, 20.0)
UCCSD_DAMPINGS = (0.0, 0.2, 0.5)

# The 1x2 cluster needs ~150 CC iterations (300+ in a slow run), hence the
# generous cycle budget and DIIS space; the relaxed tolerance is a logged
# last resort.
MAX_CC_CYCLES = 600
CC_DIIS_SPACE = 16
CC_CONV_TOL = 1e-6
CC_RELAXED_TOL = 1e-5


def _solver_attempts(level_shifts, dampings):
    """``(level_shift, damping)`` pairs, in the order they are attempted.

    Damping varies slowest: every level shift is tried before more damping
    is added, and the first converged attempt wins.
    """
    return [(shift, damping)
            for damping, shift in itertools.product(dampings, level_shifts)]


def _amplitudes_are_finite(amplitudes):
    """True if a CCSD amplitude array (or tuple of arrays) is all finite."""
    if amplitudes is None:
        return False
    if isinstance(amplitudes, (tuple, list)):
        return all(_amplitudes_are_finite(block) for block in amplitudes)
    return bool(np.isfinite(np.asarray(amplitudes)).all())


def _log_cc_energy(label, energy, level_shift, damping, verbose, cycles):
    """Log a converged CCSD energy, noting the setting that achieved it."""
    if not verbose:
        return
    note = ""
    if level_shift or damping:
        note = f", level shift {level_shift:g} eV, damping {damping:g}"
    note += f", {int(cycles)} cycles"
    log_value(f"{label} energy", f"{energy:.6f} eV (constant excluded{note})")


def _molecule(n_up, n_dn):
    """Empty pyscf molecule carrying only the particle sector and integrals."""
    from pyscf import gto

    molecule = gto.M(verbose=0)
    molecule.nelec = (n_up, n_dn)
    molecule.spin = n_up - n_dn
    molecule.incore_anyway = True
    return molecule


def _mean_field(molecule, one_body_matrix, two_body_tensor, n_orb, method):
    """Fresh pyscf mean-field object with the model integrals injected."""
    hf = method(molecule)
    hf.get_hcore = lambda *args: one_body_matrix
    hf.get_ovlp = lambda *args: np.eye(n_orb)
    hf._eri = two_body_tensor
    return hf


def _converge_mean_field(label, molecule, one_body_matrix, two_body_tensor,
                         n_orb, method, verbose=True):
    """Run SCF over the retry ladder; return a converged object or raise."""
    last_error = None
    attempts = 0
    for guess, level_shift, damping in itertools.product(
            HF_INIT_GUESSES, HF_LEVEL_SHIFTS, HF_DAMPINGS):
        attempts += 1
        hf = _mean_field(molecule, one_body_matrix, two_body_tensor, n_orb,
                         method)
        hf.max_cycle = 500
        hf.conv_tol = 1e-9
        hf.level_shift = level_shift
        hf.damping = damping
        try:
            hf.init_guess = guess
            hf.kernel()
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if hf.converged:
                if verbose and attempts > 1:
                    log_value(label, f"converged with guess={guess}, "
                                     f"shift={level_shift:g}, "
                                     f"damp={damping:g}")
                return hf
            last_error = f"did not converge in {hf.cycles} cycles"
        if verbose:
            log_value(label, f"guess={guess}, shift={level_shift:g}, "
                             f"damp={damping:g}: {last_error}")
    raise RuntimeError(f"{label} did not converge after {attempts} attempts "
                       f"(last: {last_error})")


def _mp2_initial_guess(hf, n_up, n_dn, n_orb):
    """MP2 t1/t2 as a CCSD starting point for a closed-shell reference."""
    if n_up != n_dn:
        return None, None
    try:
        from pyscf.mp import mp2

        mp = mp2.MP2(hf)
        mp.verbose = 0
        mp.run()
        t2 = np.asarray(mp.t2)
        if not _amplitudes_are_finite(t2):
            return None, None
        return np.zeros((n_up, n_orb - n_up)), t2
    except Exception:
        return None, None


def _configure_cc(cc_object, level_shift, damping, conv_tol):
    """Apply the solver settings shared by both CC drivers."""
    cc_object.verbose = 0
    cc_object.max_cycle = MAX_CC_CYCLES
    cc_object.conv_tol = conv_tol
    cc_object.conv_tol_normt = conv_tol
    cc_object.diis_space = CC_DIIS_SPACE
    cc_object.level_shift = level_shift
    cc_object.damp = damping


def _ccsd_attempt(hf, level_shift, damping=0.0, t1=None, t2=None,
                  conv_tol=CC_CONV_TOL):
    """Run one CCSD attempt; the caller checks convergence."""
    from pyscf import cc

    ccsd = cc.CCSD(hf)
    _configure_cc(ccsd, level_shift, damping, conv_tol)
    try:
        ccsd.kernel(t1=t1, t2=t2)
    except Exception as exc:
        raise RuntimeError(f"failed ({type(exc).__name__})") from exc
    return ccsd


def _uccsd_attempt(uhf, level_shift, damping=0.0, conv_tol=CC_CONV_TOL):
    """Run one UCCSD attempt; the caller checks convergence."""
    from pyscf.cc import uccsd

    ucc = uccsd.UCCSD(uhf)
    _configure_cc(ucc, level_shift, damping, conv_tol)
    try:
        ucc.kernel()
    except Exception as exc:
        raise RuntimeError(f"failed ({type(exc).__name__})") from exc
    return ucc


def _converge_restricted_ccsd(hf, n_up, n_dn, n_orb, verbose=True):
    """CCSD for a restricted reference; raise if no setting converges."""
    t1_guess, t2_guess = _mp2_initial_guess(hf, n_up, n_dn, n_orb)
    settings = _solver_attempts(CCSD_LEVEL_SHIFTS, CCSD_DAMPINGS)
    last_error = None
    for level_shift, damping in settings:
        try:
            ccsd = _ccsd_attempt(hf, level_shift, damping, t1_guess, t2_guess)
        except RuntimeError as error:
            last_error = error
        else:
            finite = (_amplitudes_are_finite(ccsd.t1)
                      and _amplitudes_are_finite(ccsd.t2))
            if ccsd.converged and finite:
                _log_cc_energy("CCSD", ccsd.e_tot, level_shift, damping,
                               verbose, ccsd.cycles)
                return ccsd
            last_error = RuntimeError(
                "non-finite amplitudes" if not finite else "did not converge")
            if finite:
                # Warm-start the next attempt from the last finite iterate.
                t1_guess, t2_guess = ccsd.t1, ccsd.t2
        if verbose:
            log_value("CCSD", f"shift {level_shift:g} eV, damp {damping:g}: "
                              f"{last_error}")
    raise RuntimeError(f"CCSD did not converge after {len(settings)} attempts "
                       f"(last: {last_error})")


def _converge_uccsd(uhf, verbose=True):
    """UCCSD for an unrestricted reference; raise if no setting converges.

    A final relaxed-tolerance attempt is the same UCCSD with a weaker stopping
    criterion, not a different reference, and is logged as such.
    """
    settings = _solver_attempts(UCCSD_LEVEL_SHIFTS, UCCSD_DAMPINGS)
    last_error = None
    for level_shift, damping in settings:
        try:
            ucc = _uccsd_attempt(uhf, level_shift, damping)
        except RuntimeError as error:
            last_error = error
        else:
            finite = (_amplitudes_are_finite(ucc.t1)
                      and _amplitudes_are_finite(ucc.t2))
            if ucc.converged and finite:
                _log_cc_energy("UCCSD", ucc.e_tot, level_shift, damping,
                               verbose, ucc.cycles)
                return ucc
            last_error = RuntimeError(
                "non-finite amplitudes" if not finite else "did not converge")
        if verbose:
            log_value("UCCSD", f"shift {level_shift:g} eV, damp {damping:g}: "
                               f"{last_error}")

    if verbose:
        log_value("UCCSD", f"{len(settings)} attempts missed the cycle budget "
                           f"({last_error}); retrying at conv_tol "
                           f"{CC_RELAXED_TOL:g}")
    level_shift = UCCSD_LEVEL_SHIFTS[0]
    try:
        ucc = _uccsd_attempt(uhf, level_shift, 0.0, CC_RELAXED_TOL)
    except RuntimeError as error:
        last_error = error
        ucc = None
    if (ucc is not None and ucc.converged
            and _amplitudes_are_finite(ucc.t1)
            and _amplitudes_are_finite(ucc.t2)):
        _log_cc_energy("UCCSD", ucc.e_tot, level_shift, 0.0, verbose,
                       ucc.cycles)
        if verbose:
            log_value("note", f"UCCSD converged at the relaxed tolerance "
                              f"{CC_RELAXED_TOL:g}")
        return ucc
    raise RuntimeError(
        f"UCCSD did not converge after {len(settings)} attempts and a "
        f"relaxed retry (last: {last_error}). No fallback reference is used.")


def reference_method(n_up, n_dn, seed_pattern=None):
    """Name of the mean-field/CC method ``solve_reference`` uses for a sector."""
    if seed_pattern is not None:
        return "seeded UHF + UCCSD"
    return "ROHF + CCSD" if n_up != n_dn else "UHF + UCCSD"


def solve_reference(model, n_up, n_dn, verbose=True, seed_pattern=None):
    """Converged mean field and CC amplitudes for the two-body part.

    With ``seed_pattern`` the mean field is UHF started from that determinant
    pattern (broken symmetry), which also lets the LUCJ circuit use one
    orbital rotation per spin. Otherwise: closed shell -> UHF + UCCSD, open
    shell -> ROHF + CCSD. All raise when nothing converges; no HF or MP2
    result is ever used as the reference.
    """
    from pyscf import scf

    one_body_matrix = one_body_integrals(model.terms, model.n_orb)
    two_body_tensor = two_body_integrals(model.terms, model.n_orb,
                                         model.nickel_pairs)
    molecule = _molecule(n_up, n_dn)

    if seed_pattern is not None:
        up_sites, down_sites = seed_pattern
        if verbose:
            log_value("reference", f"seeded UHF: {len(up_sites)} alpha / "
                                   f"{len(down_sites)} beta holes")
        density = np.zeros((2, model.n_orb, model.n_orb))
        density[0, list(up_sites), list(up_sites)] = 1.0
        density[1, list(down_sites), list(down_sites)] = 1.0
        hf = _mean_field(molecule, one_body_matrix, two_body_tensor,
                         model.n_orb, scf.UHF)
        hf.max_cycle = 500
        hf.conv_tol = 1e-9
        hf.kernel(dm0=density)
        if not hf.converged:
            raise RuntimeError("seeded UHF did not converge")
        if verbose:
            log_value("UHF energy",
                      f"{hf.e_tot:.6f} eV (constant excluded)")
        return hf, _converge_uccsd(hf, verbose)

    if n_up != n_dn:
        if verbose:
            log_value("reference", "open-shell sector: ROHF + CCSD (UHF "
                                   "orbitals are spin-polarized and cannot "
                                   "share one LUCJ orbital rotation)")
        try:
            hf = _converge_mean_field("HF", molecule, one_body_matrix,
                                      two_body_tensor, model.n_orb, scf.ROHF,
                                      verbose)
            if verbose:
                log_value("HF energy",
                          f"{hf.e_tot:.6f} eV (constant excluded)")
            return hf, _converge_restricted_ccsd(hf, n_up, n_dn, model.n_orb,
                                                 verbose)
        except RuntimeError as error:
            raise RuntimeError(
                f"restricted HF/CCSD failed in the open-shell sector "
                f"({error}); UHF + UCCSD cannot replace it because its "
                "spin-polarized orbitals cannot share one orbital "
                "rotation") from error

    uhf = _converge_mean_field("UHF", molecule, one_body_matrix,
                               two_body_tensor, model.n_orb, scf.UHF, verbose)
    if verbose:
        log_value("UHF energy", f"{uhf.e_tot:.6f} eV (constant excluded)")
    return uhf, _converge_uccsd(uhf, verbose)
